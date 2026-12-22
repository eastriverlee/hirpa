"""Unconfounded 7-arm ablation + full 3-stage non-transformer pipeline.

All arms share the same task suite; patch arms share the exact Byte-Patch
frontend so mixer & memory differences are isolated fairly:
  1. hirpa_v2_pure_dn_patch  — 0 FullAttn (pure DeltaNet + Macro-Slots + Dual-Door + FEP)
  2. hirpa_v2_3to1_patch     — 3:1 DN:NoPE-FA + Macro-Slots + Dual-Door + FEP + Byte-Patch
  3. hirpa_v2_3to1_subword   — isolates Byte-Patch vs Subword
  4. b_dn_hc1_patch          — isolates Macro-Slots / Dual-Door / FEP (on Byte-Patch)
  5. b_dn_hc1_subword        — isolates Macro-Slots / Dual-Door / FEP (on raw bytes)
  6. b_swa_hc1_patch         — fair Transformer ruler (same Byte-Patch frontend, HC=1)
  7. b_swa_hc1_ruler         — Transformer ruler on raw bytes (HC=1)

With `--pipeline`, runs Stage 1 (CE+FEP) -> Stage 2 (Option IV Proposer<->Solver)
-> Stage 3 (EGGROLL-lite rank-1 ES) on `hirpa_v2_3to1_patch` (or `--pipeline-arm`).
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core import (
    AdaptiveProposerState,
    EggrollConfig,
    HIRPAv2,
    HybridCognitiveCore,
    ProtectedByteSubwordTokenizer,
    eggroll_es_step,
    local_probe_config,
    self_play_step,
)
from src.torch_hirpa.cognitive_core.benchmarks import (
    TaskExample,
    build_falsification_dataset,
    encode_supervised_example,
)
from src.torch_hirpa.cognitive_core.frontend import RoleTokenIDs

DEFAULT_ARMS: tuple[str, ...] = (
    "hirpa_v2_pure_dn_patch",
    "hirpa_v2_3to1_patch",
    "hirpa_v2_3to1_subword",
    "b_dn_hc1_patch",
    "b_dn_hc1_subword",
    "b_swa_hc1_patch",
    "b_swa_hc1_ruler",
)


def _pad_batch(
    encoded: list[tuple[list[int], int]], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(seq) for seq, _ in encoded)
    batch_size = len(encoded)
    input_ids = torch.full((batch_size, max_len - 1), RoleTokenIDs.PAD, dtype=torch.long)
    target_ids = torch.full((batch_size, max_len - 1), RoleTokenIDs.PAD, dtype=torch.long)
    loss_mask = torch.zeros((batch_size, max_len - 1), dtype=torch.bool)
    for row_index, (sequence, target_start) in enumerate(encoded):
        seq_len = len(sequence) - 1
        input_ids[row_index, :seq_len] = torch.tensor(sequence[:-1], dtype=torch.long)
        target_ids[row_index, :seq_len] = torch.tensor(sequence[1:], dtype=torch.long)
        loss_mask[row_index, max(0, target_start - 1) : seq_len] = True
    return input_ids.to(device), target_ids.to(device), loss_mask.to(device)


def _masked_ce(
    logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    per_token = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        reduction="none",
    ).view_as(targets)
    mask_float = mask.to(per_token.dtype)
    return (per_token * mask_float).sum() / mask_float.sum().clamp_min(1.0)


def _build_arm_model(
    arm_name: str, vocab_size: int, dimension: int, device: torch.device
):
    if arm_name == "hirpa_v2_pure_dn_patch":
        cfg = local_probe_config(
            local_mixer="deltanet", frontend="byte_patch", vocab_size=vocab_size,
            model_dimension=dimension, physical_layer_count=4, repeat_passes=2,
            macro_slot_count=4, control_bus_dimension=max(16, dimension // 2),
            full_attention_interval=0,
        )
        return HIRPAv2(cfg).to(device), True
    if arm_name == "hirpa_v2_3to1_patch":
        cfg = local_probe_config(
            local_mixer="deltanet", frontend="byte_patch", vocab_size=vocab_size,
            model_dimension=dimension, physical_layer_count=4, repeat_passes=2,
            macro_slot_count=4, control_bus_dimension=max(16, dimension // 2),
            full_attention_interval=4,
        )
        return HIRPAv2(cfg).to(device), True
    if arm_name == "hirpa_v2_3to1_subword":
        cfg = local_probe_config(
            local_mixer="deltanet", frontend="subword", vocab_size=vocab_size,
            model_dimension=dimension, physical_layer_count=4, repeat_passes=2,
            macro_slot_count=4, control_bus_dimension=max(16, dimension // 2),
            full_attention_interval=4,
        )
        return HIRPAv2(cfg).to(device), True
    if arm_name == "b_dn_hc1_patch":
        cfg = local_probe_config(
            local_mixer="deltanet", frontend="byte_patch", vocab_size=vocab_size,
            model_dimension=dimension, physical_layer_count=4, repeat_passes=2,
            hyper_connection_lanes=1, full_attention_interval=4,
        )
        return HybridCognitiveCore(cfg).to(device), False
    if arm_name == "b_dn_hc1_subword":
        cfg = local_probe_config(
            local_mixer="deltanet", frontend="subword", vocab_size=vocab_size,
            model_dimension=dimension, physical_layer_count=4, repeat_passes=2,
            hyper_connection_lanes=1, full_attention_interval=4,
        )
        return HybridCognitiveCore(cfg).to(device), False
    if arm_name == "b_swa_hc1_patch":
        cfg = local_probe_config(
            local_mixer="swa", frontend="byte_patch", vocab_size=vocab_size,
            model_dimension=dimension, physical_layer_count=4, repeat_passes=2,
            hyper_connection_lanes=1, full_attention_interval=4,
        )
        return HybridCognitiveCore(cfg).to(device), False
    if arm_name == "b_swa_hc1_ruler":
        cfg = local_probe_config(
            local_mixer="swa", frontend="subword", vocab_size=vocab_size,
            model_dimension=dimension, physical_layer_count=4, repeat_passes=2,
            hyper_connection_lanes=1, full_attention_interval=4,
        )
        return HybridCognitiveCore(cfg).to(device), False
    raise ValueError(f"Unknown arm: {arm_name}")


def _eval_model(
    model: torch.nn.Module,
    eval_examples: list[TaskExample],
    tokenizer: ProtectedByteSubwordTokenizer,
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    per_task_loss: dict[str, list[float]] = {}
    per_task_exact: dict[str, list[float]] = {}
    model.eval()
    with torch.no_grad():
        for start in range(0, len(eval_examples), batch_size):
            batch_examples = eval_examples[start : start + batch_size]
            encoded = [encode_supervised_example(tokenizer, ex) for ex in batch_examples]
            input_ids, target_ids, loss_mask = _pad_batch(encoded, device)
            logits = model(input_ids)
            per_token = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                target_ids.reshape(-1),
                reduction="none",
            ).view_as(target_ids)
            preds = logits.argmax(dim=-1)
            for row_index, example in enumerate(batch_examples):
                row_mask = loss_mask[row_index]
                row_loss = float(per_token[row_index][row_mask].mean().item())
                row_exact = float(
                    (preds[row_index][row_mask] == target_ids[row_index][row_mask]).all().item()
                )
                per_task_loss.setdefault(example.task, []).append(row_loss)
                per_task_exact.setdefault(example.task, []).append(row_exact)
    model.train()
    all_losses = [value for vals in per_task_loss.values() for value in vals]
    all_exact = [value for vals in per_task_exact.values() for value in vals]
    summary: dict[str, float] = {
        "eval_loss": round(sum(all_losses) / max(1, len(all_losses)), 4),
        "eval_exact": round(sum(all_exact) / max(1, len(all_exact)), 4),
    }
    for task_name in sorted(per_task_exact):
        summary[f"exact_{task_name}"] = round(
            sum(per_task_exact[task_name]) / max(1, len(per_task_exact[task_name])), 4
        )
    return summary


def run_single_arm(
    arm_name: str,
    train_examples: list[TaskExample],
    eval_examples: list[TaskExample],
    tokenizer: ProtectedByteSubwordTokenizer,
    steps: int,
    batch_size: int,
    dimension: int,
    device: torch.device,
    seed: int,
    surprise_weight: float = 0.01,
) -> dict[str, float | int | str]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model, has_fep = _build_arm_model(arm_name, tokenizer.vocab_size, dimension, device)
    param_count = model.parameter_count()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)

    start_time = time.monotonic()
    last_loss = 0.0
    for _step in range(steps):
        batch_examples = [rng.choice(train_examples) for _ in range(batch_size)]
        encoded = [encode_supervised_example(tokenizer, ex) for ex in batch_examples]
        input_ids, target_ids, loss_mask = _pad_batch(encoded, device)
        optimizer.zero_grad(set_to_none=True)
        if has_fep:
            logits, aux = model(input_ids, return_aux=True)
            loss = _masked_ce(logits, target_ids, loss_mask) + surprise_weight * aux["surprise_loss"]
        else:
            logits = model(input_ids)
            loss = _masked_ce(logits, target_ids, loss_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last_loss = float(loss.item())
    elapsed = time.monotonic() - start_time
    eval_metrics = _eval_model(model, eval_examples, tokenizer, device, batch_size)
    return {
        "arm": arm_name,
        "params": param_count,
        "train_last_loss": round(last_loss, 4),
        "seconds": round(elapsed, 2),
        **eval_metrics,
    }


def run_three_stage_pipeline(
    arm_name: str,
    tokenizer: ProtectedByteSubwordTokenizer,
    stage1_steps: int,
    stage2_steps: int,
    stage3_steps: int,
    batch_size: int,
    dimension: int,
    distractor_chars: int,
    device: torch.device,
    seed: int,
) -> dict[str, object]:
    """Execute Stage 1 (CE+FEP) -> Stage 2 (Option IV) -> Stage 3 (EGGROLL-lite)."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model, has_fep = _build_arm_model(arm_name, tokenizer.vocab_size, dimension, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)

    train_examples = build_falsification_dataset(
        count_per_task=48, seed=seed, distractor_chars=distractor_chars
    )
    eval_examples = build_falsification_dataset(
        count_per_task=16, seed=seed + 999, distractor_chars=distractor_chars
    )

    for _ in range(stage1_steps):
        batch = [rng.choice(train_examples) for _ in range(batch_size)]
        encoded = [encode_supervised_example(tokenizer, ex) for ex in batch]
        input_ids, target_ids, loss_mask = _pad_batch(encoded, device)
        optimizer.zero_grad(set_to_none=True)
        if has_fep:
            logits, aux = model(input_ids, return_aux=True)
            loss = _masked_ce(logits, target_ids, loss_mask) + 0.01 * aux["surprise_loss"]
        else:
            loss = _masked_ce(model(input_ids), target_ids, loss_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    stage1_eval = _eval_model(model, eval_examples, tokenizer, device, batch_size)

    proposer = AdaptiveProposerState(distractor_chars=distractor_chars)
    last_sp = None
    for _ in range(stage2_steps):
        last_sp = self_play_step(
            model, optimizer, tokenizer, proposer,
            batch_size=batch_size, rng=rng, device=device, surprise_weight=0.01,
        )
    stage2_eval = _eval_model(model, eval_examples, tokenizer, device, batch_size)

    fitness_subset = eval_examples[: min(len(eval_examples), 16)]

    def _fitness(candidate: torch.nn.Module) -> float:
        stats = _eval_model(candidate, fitness_subset, tokenizer, device, batch_size)
        return (
            -stats["eval_loss"]
            + 0.5 * stats.get("exact_nonce_retention", 0.0)
            + 0.5 * stats.get("exact_counterfactual_override", 0.0)
            + 0.3 * stats.get("exact_epistemic_abstain", 0.0)
        )

    es_metrics = []
    for es_index in range(stage3_steps):
        es_metrics.append(
            eggroll_es_step(
                model,
                _fitness,
                EggrollConfig(
                    rank=1, population_pairs=3, sigma=0.004,
                    learning_rate=0.005, seed=seed + es_index,
                ),
            )
        )
    stage3_eval = _eval_model(model, eval_examples, tokenizer, device, batch_size)
    return {
        "pipeline_arm": arm_name,
        "params": model.parameter_count(),
        "stage1_ce_fep": stage1_eval,
        "stage2_option4": {
            **stage2_eval,
            "final_distractor_chars": proposer.distractor_chars,
            "last_self_play_loss": round(last_sp.loss, 4) if last_sp else None,
        },
        "stage3_eggroll_lite": {
            **stage3_eval,
            "last_base_fitness": round(es_metrics[-1].base_fitness, 4) if es_metrics else None,
            "perturbed_tensors": es_metrics[-1].perturbed_tensor_count if es_metrics else 0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--dimension", type=int, default=64)
    parser.add_argument("--distractor-chars", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--pipeline", action="store_true")
    parser.add_argument("--pipeline-arm", default="hirpa_v2_3to1_patch")
    parser.add_argument("--stage1-steps", type=int, default=12)
    parser.add_argument("--stage2-steps", type=int, default=12)
    parser.add_argument("--stage3-steps", type=int, default=2)
    arguments = parser.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if arguments.device == "auto"
        else arguments.device
    )
    tokenizer = ProtectedByteSubwordTokenizer()

    if arguments.pipeline:
        report = run_three_stage_pipeline(
            arm_name=arguments.pipeline_arm,
            tokenizer=tokenizer,
            stage1_steps=arguments.stage1_steps,
            stage2_steps=arguments.stage2_steps,
            stage3_steps=arguments.stage3_steps,
            batch_size=arguments.batch_size,
            dimension=arguments.dimension,
            distractor_chars=arguments.distractor_chars,
            device=device,
            seed=arguments.seed,
        )
        print(json.dumps(report, indent=2), flush=True)
        return

    train_examples = build_falsification_dataset(
        count_per_task=48, seed=arguments.seed, distractor_chars=arguments.distractor_chars
    )
    eval_examples = build_falsification_dataset(
        count_per_task=16, seed=arguments.seed + 999, distractor_chars=arguments.distractor_chars
    )
    arms = [name.strip() for name in arguments.arms.split(",") if name.strip()]
    for arm in arms:
        row = run_single_arm(
            arm_name=arm,
            train_examples=train_examples,
            eval_examples=eval_examples,
            tokenizer=tokenizer,
            steps=arguments.steps,
            batch_size=arguments.batch_size,
            dimension=arguments.dimension,
            device=device,
            seed=arguments.seed,
        )
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
