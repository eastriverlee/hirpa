"""Nonce extrapolation probe: Raw Bytes 1:1 vs H-Net + ATDC (with/without 8-bit features).

Compares:
  - `hirpa_v2_3to1_subword` : raw bytes 1:1 baseline
  - `hnet_atdc_3to1`        : H-Net cosine dynamic chunking + ATDC (1.0 -> 3.0)
  - `hnet_atdc_3to1_bits`   : same + fixed 8-bit binary feature projection
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core import (
    HIRPAv2,
    HNetHIRPA,
    ProtectedByteSubwordTokenizer,
    local_probe_config,
)
from src.torch_hirpa.cognitive_core.benchmarks import make_nonce_fact_example
from src.torch_hirpa.cognitive_core.frontend import RoleTokenIDs


def _build_arm(
    arm_name: str, vocab_size: int, dimension: int, target_ratio: float, device: torch.device
) -> tuple[torch.nn.Module, bool]:
    cfg = local_probe_config(
        local_mixer="deltanet",
        frontend="subword",
        vocab_size=vocab_size,
        model_dimension=dimension,
        physical_layer_count=4,
        repeat_passes=2,
        macro_slot_count=4,
        control_bus_dimension=max(16, dimension // 2),
        full_attention_interval=4,
    )
    if arm_name == "hirpa_v2_3to1_subword":
        return HIRPAv2(cfg).to(device), False
    if arm_name == "hnet_atdc_3to1":
        return HNetHIRPA(cfg, use_bit_features=False, target_ratio=target_ratio).to(device), True
    if arm_name == "hnet_atdc_3to1_bits":
        return HNetHIRPA(cfg, use_bit_features=True, target_ratio=target_ratio).to(device), True
    raise ValueError(f"Unknown arm: {arm_name!r}")


def _pad_supervised(
    tokenizer: ProtectedByteSubwordTokenizer,
    pairs: list[tuple[str, str]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    encoded: list[tuple[list[int], int]] = []
    for prompt, answer in pairs:
        prompt_ids = tokenizer.encode(prompt)
        answer_ids = tokenizer.encode(answer)
        encoded.append((prompt_ids + answer_ids, len(prompt_ids)))
    max_len = max(len(seq) for seq, _ in encoded)
    batch_size = len(encoded)
    input_ids = torch.full((batch_size, max_len - 1), RoleTokenIDs.PAD, dtype=torch.long)
    target_ids = torch.full((batch_size, max_len - 1), RoleTokenIDs.PAD, dtype=torch.long)
    loss_mask = torch.zeros((batch_size, max_len - 1), dtype=torch.bool)
    for row_index, (seq, target_start) in enumerate(encoded):
        length = len(seq) - 1
        input_ids[row_index, :length] = torch.tensor(seq[:-1], dtype=torch.long)
        target_ids[row_index, :length] = torch.tensor(seq[1:], dtype=torch.long)
        loss_mask[row_index, max(0, target_start - 1) : length] = True
    return input_ids.to(device), target_ids.to(device), loss_mask.to(device)


def _masked_ce(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    per_token = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
    ).view_as(targets)
    mask_float = mask.to(per_token.dtype)
    return (per_token * mask_float).sum() / mask_float.sum().clamp_min(1.0)


def _eval_nonce_length(
    model: torch.nn.Module,
    is_hnet: bool,
    tokenizer: ProtectedByteSubwordTokenizer,
    distractor_chars: int,
    eval_count: int,
    seed: int,
    device: torch.device,
    batch_size: int = 16,
) -> tuple[float, float, float]:
    rng = random.Random(seed)
    examples = [
        make_nonce_fact_example(rng, distractor_chars=distractor_chars) for _ in range(eval_count)
    ]
    model.eval()
    losses: list[float] = []
    hits: list[float] = []
    ratios: list[float] = []
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            pairs = [(ex.prompt, ex.target) for ex in batch]
            input_ids, target_ids, loss_mask = _pad_supervised(tokenizer, pairs, device)
            if is_hnet:
                logits, aux = model(input_ids, return_aux=True)
                ratios.append(float(aux["compression_ratio"].item()))
            else:
                logits = model(input_ids)
                ratios.append(1.0)
            per_token = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1), reduction="none"
            ).view_as(target_ids)
            preds = logits.argmax(dim=-1)
            for row_index in range(len(batch)):
                mask = loss_mask[row_index]
                losses.append(float(per_token[row_index][mask].mean().item()))
                hits.append(
                    float((preds[row_index][mask] == target_ids[row_index][mask]).all().item())
                )
    model.train()
    return (
        sum(losses) / max(1, len(losses)),
        sum(hits) / max(1, len(hits)),
        sum(ratios) / max(1, len(ratios)),
    )


def run_arm(
    arm_name: str,
    steps: int,
    batch_size: int,
    dimension: int,
    target_ratio: float,
    ratio_loss_weight: float,
    eval_count: int,
    seed: int,
    device: torch.device,
) -> dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = ProtectedByteSubwordTokenizer()
    model, is_hnet = _build_arm(arm_name, tokenizer.vocab_size, dimension, target_ratio, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)

    start_time = time.monotonic()
    last_ratio = 1.0
    last_ratio_loss = 0.0
    last_skip_gate = 0.0
    curriculum_steps = max(1, steps // 2)
    for step_index in range(steps):
        progress = min(1.0, float(step_index) / float(curriculum_steps))
        max_dist = int(64 + progress * (512 - 64))
        batch = [
            make_nonce_fact_example(rng, distractor_chars=rng.randint(32, max_dist))
            for _ in range(batch_size)
        ]
        pairs = [(ex.prompt, ex.target) for ex in batch]
        input_ids, target_ids, loss_mask = _pad_supervised(tokenizer, pairs, device)
        optimizer.zero_grad(set_to_none=True)

        if is_hnet:
            current_target_ratio = 1.0 + progress * (target_ratio - 1.0)
            logits, aux = model(
                input_ids,
                return_aux=True,
                current_target_ratio=current_target_ratio,
            )
            loss = (
                _masked_ce(logits, target_ids, loss_mask)
                + 0.01 * aux["surprise_loss"]
                + ratio_loss_weight * aux["ratio_loss"]
            )
            last_ratio = float(aux["compression_ratio"].item())
            last_ratio_loss = float(aux["ratio_loss"].item())
            last_skip_gate = float(aux["local_skip_gate"].item())
        else:
            logits, aux = model(input_ids, return_aux=True)
            loss = _masked_ce(logits, target_ids, loss_mask) + 0.01 * aux["surprise_loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    elapsed = time.monotonic() - start_time
    result: dict[str, object] = {
        "experiment": "hnet_nonce_extrapolation",
        "arm": arm_name,
        "seed": seed,
        "params": model.parameter_count(),
        "seconds": round(elapsed, 2),
        "target_ratio": target_ratio if is_hnet else 1.0,
        "last_train_ratio": round(last_ratio, 3),
        "last_ratio_loss": round(last_ratio_loss, 4),
        "last_local_skip_gate": round(last_skip_gate, 4),
    }
    for length in (128, 512, 1024):
        loss_val, exact_val, observed_ratio = _eval_nonce_length(
            model,
            is_hnet=is_hnet,
            tokenizer=tokenizer,
            distractor_chars=length,
            eval_count=eval_count,
            seed=seed + 10000 + length,
            device=device,
        )
        result[f"loss_{length}B"] = round(loss_val, 4)
        result[f"exact_{length}B"] = round(exact_val, 4)
        result[f"ratio_{length}B"] = round(observed_ratio, 3)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dimension", type=int, default=256)
    parser.add_argument("--target-ratio", type=float, default=3.0)
    parser.add_argument("--ratio-loss-weight", type=float, default=0.03)
    parser.add_argument("--eval-count", type=int, default=128)
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--arms", default="hirpa_v2_3to1_subword,hnet_atdc_3to1,hnet_atdc_3to1_bits")
    parser.add_argument("--device", default="auto")
    arguments = parser.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if arguments.device == "auto"
        else arguments.device
    )
    seeds = [int(value) for value in arguments.seeds.split(",") if value.strip()]
    arms = [value.strip() for value in arguments.arms.split(",") if value.strip()]

    for seed in seeds:
        for arm in arms:
            row = run_arm(
                arm_name=arm,
                steps=arguments.steps,
                batch_size=arguments.batch_size,
                dimension=arguments.dimension,
                target_ratio=arguments.target_ratio,
                ratio_loss_weight=arguments.ratio_loss_weight,
                eval_count=arguments.eval_count,
                seed=seed,
                device=device,
            )
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
