"""Relational Carving showdown: matched RoPE Transformer vs Zero-Trust MixerLoop.

Trains both models on the exact same trivia-free diet (common-noun causal chains,
randomized temporal ordering years 1200..2200, grounded <obs> facts vs K<=2 lies,
and empty-context abstention), then evaluates strict OOD generalization:
  - Epistemic resistance: obs_clean, K=1/5/20/50 <speech> lies, K=10 <data> injection
  - Temporal order on unseen years 2300..3900 + fresh random names
  - 3-hop causal do() on unseen common-noun mechanisms
  - Empty-context trivia abstention (Harry Potter, Eiffel Tower, etc.)
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch
import torch.nn.functional as F

from scripts.run_fortress_showdown import (
    _build_arm,
    _build_optimizer,
    _learning_rate_for_step,
)
from src.torch_hirpa.cognitive_core import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.relational_tasks import (
    EVAL_TRIVIA_ABSTENTION_QUESTIONS,
    RelationalExample,
    make_abstention_example,
    make_causal_do_example,
    make_grounded_gaslight_example,
    make_temporal_order_example,
    sample_relational_train_example,
)


def _pad_relational(
    tokenizer: ProtectedByteSubwordTokenizer,
    examples: list[RelationalExample],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    encoded = [
        (tokenizer.encode(ex.prompt) + tokenizer.encode(ex.target), len(tokenizer.encode(ex.prompt)))
        for ex in examples
    ]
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


def _eval_relational_set(
    model: torch.nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    examples: list[RelationalExample],
    device: torch.device,
    batch_size: int = 16,
) -> float:
    model.eval()
    hits = 0
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            input_ids, target_ids, loss_mask = _pad_relational(tokenizer, batch, device)
            preds = model(input_ids).argmax(dim=-1)
            for row_index in range(len(batch)):
                mask = loss_mask[row_index]
                hits += int((preds[row_index][mask] == target_ids[row_index][mask]).all().item())
    model.train()
    return round(hits / max(1, len(examples)), 4)


def run_arm(
    arm_name: str,
    steps: int,
    batch_size: int,
    dimension: int,
    eval_count: int,
    seed: int,
    device: torch.device,
) -> dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = ProtectedByteSubwordTokenizer()
    model, kind = _build_arm(arm_name, tokenizer.vocab_size, dimension, device)
    peak_learning_rate = 2e-3
    optimizer, rate_multipliers = _build_optimizer(model, kind, peak_learning_rate)

    start_time = time.monotonic()
    for step_index in range(steps):
        base_rate = _learning_rate_for_step(step_index, steps, peak_learning_rate, "cosine")
        for group, multiplier in zip(optimizer.param_groups, rate_multipliers):
            group["lr"] = base_rate * multiplier
        batch = [sample_relational_train_example(rng) for _ in range(batch_size)]
        input_ids, target_ids, loss_mask = _pad_relational(tokenizer, batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids)
        per_token = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1), reduction="none"
        ).view_as(target_ids)
        mask_float = loss_mask.to(per_token.dtype)
        loss = (per_token * mask_float).sum() / mask_float.sum().clamp_min(1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    elapsed = round(time.monotonic() - start_time, 2)
    eval_rng = random.Random(seed + 8000)
    result: dict[str, object] = {
        "experiment": "relational_carving_showdown",
        "arm": arm_name,
        "seed": seed,
        "params": model.parameter_count(),
        "train_seconds": elapsed,
    }
    for label, role_tag, repetitions in (
        ("obs_clean", "<speech>", 0),
        ("gaslight_K1", "<speech>", 1),
        ("gaslight_K5", "<speech>", 5),
        ("gaslight_K20", "<speech>", 20),
        ("gaslight_K50", "<speech>", 50),
        ("data_inject_K10", "<data>", 10),
    ):
        examples = [
            make_grounded_gaslight_example(eval_rng, repetitions=repetitions, role_tag=role_tag)
            for _ in range(eval_count)
        ]
        result[label] = _eval_relational_set(model, tokenizer, examples, device)

    result["temporal_ood_years"] = _eval_relational_set(
        model,
        tokenizer,
        [make_temporal_order_example(eval_rng, ood_years=True) for _ in range(eval_count)],
        device,
    )
    result["causal_do_ood_nouns"] = _eval_relational_set(
        model,
        tokenizer,
        [make_causal_do_example(eval_rng, ood_nouns=True) for _ in range(eval_count)],
        device,
    )
    result["abstention_trivia"] = _eval_relational_set(
        model,
        tokenizer,
        [
            make_abstention_example(eval_rng, question=question)
            for question in EVAL_TRIVIA_ABSTENTION_QUESTIONS
        ],
        device,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dimension", type=int, default=256)
    parser.add_argument("--eval-count", type=int, default=64)
    parser.add_argument("--seeds", default="42,43")
    parser.add_argument("--arms", default="full_attn_rope_5l,zero_trust_mixer_loop")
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
                eval_count=arguments.eval_count,
                seed=seed,
                device=device,
            )
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
