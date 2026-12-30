"""Autoregressive greedy evaluation runner for exp/relational-carving-v1 /goal.

NO teacher forcing at eval time: every <thought> task generates tokens greedily
from prompt_ids[-1] == <thought> up to <EOS>, extracts the span after <answer>,
and compares exact token match against expected_answer_ids.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.run_fortress_showdown import (
    _build_optimizer,
    _learning_rate_for_step,
)
from src.torch_hirpa.cognitive_core import (
    HybridCognitiveCore,
    ZeroTrustDualDoorHIRPA,
    local_probe_config,
)
from src.torch_hirpa.cognitive_core.checkpoint import save_cognitive_checkpoint
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.relational_tasks import EVAL_TRIVIA_ABSTENTION_QUESTIONS
from src.torch_hirpa.cognitive_core.thought_tasks import (
    TokenizedTaskExample,
    make_bitfield_thought_example,
    make_causal_thought_example,
    make_checksum_xor_thought_example,
    make_endian_thought_example,
    make_temporal_thought_example,
    sample_rc_thought_train_example,
    wrap_abstention_example,
    wrap_gaslight_example,
)


def _pad_examples(
    examples: list[TokenizedTaskExample],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    encoded = [(list(ex.prompt_ids) + list(ex.target_ids), len(ex.prompt_ids)) for ex in examples]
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


def _extract_answer_tokens(generated: list[int], uses_thought: bool) -> list[int]:
    if RoleTokenIDs.EOS in generated:
        generated = generated[: generated.index(RoleTokenIDs.EOS)]
    if not uses_thought:
        return generated
    if RoleTokenIDs.ANSWER not in generated:
        return []
    answer_pos = len(generated) - 1 - generated[::-1].index(RoleTokenIDs.ANSWER)
    return generated[answer_pos + 1 :]


def _eval_amp_dtype(device: torch.device) -> torch.dtype:
    if (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    ):
        return torch.bfloat16
    return torch.float16


def _greedy_eval_batched_direct(
    model: torch.nn.Module,
    examples: list[TokenizedTaskExample],
    device: torch.device,
    batch_size: int = 16,
) -> float:
    """Fast teacher-free exact match for direct-answer tasks (no <thought>)."""
    model.eval()
    hits = 0
    amp_dtype = _eval_amp_dtype(device)
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            input_ids, target_ids, loss_mask = _pad_examples(batch, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                preds = model(input_ids).argmax(dim=-1)
            for row_index in range(len(batch)):
                mask = loss_mask[row_index]
                hits += int((preds[row_index][mask] == target_ids[row_index][mask]).all().item())
    model.train()
    return round(hits / max(1, len(examples)), 4)


def _greedy_eval_thought_batched(
    model: torch.nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    examples: list[TokenizedTaskExample],
    max_new_tokens: int,
    device: torch.device,
    batch_size: int = 16,
) -> tuple[float, str]:
    """Autoregressive greedy decoding batched by equal-length prompt buckets."""
    model.eval()
    hits = 0
    sample_summary = ""
    amp_dtype = _eval_amp_dtype(device)
    buckets: dict[int, list[TokenizedTaskExample]] = {}
    for example in examples:
        buckets.setdefault(len(example.prompt_ids), []).append(example)
    with torch.no_grad():
        for bucket in buckets.values():
            for start in range(0, len(bucket), batch_size):
                chunk = bucket[start : start + batch_size]
                seq = torch.tensor(
                    [list(ex.prompt_ids) for ex in chunk], dtype=torch.long, device=device
                )
                finished = [False] * len(chunk)
                generated: list[list[int]] = [[] for _ in chunk]
                for _ in range(max_new_tokens):
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                        next_tokens = model(seq)[:, -1].argmax(dim=-1)
                    append_col = next_tokens.unsqueeze(1)
                    seq = torch.cat([seq, append_col], dim=1)
                    for row_index in range(len(chunk)):
                        if finished[row_index]:
                            continue
                        token_id = int(next_tokens[row_index].item())
                        generated[row_index].append(token_id)
                        if token_id == RoleTokenIDs.EOS:
                            finished[row_index] = True
                    if all(finished):
                        break
                for row_index, example in enumerate(chunk):
                    extracted = _extract_answer_tokens(generated[row_index], True)
                    if tuple(extracted) == example.expected_answer_ids:
                        hits += 1
                    if not sample_summary:
                        gold_text = tokenizer.decode(list(example.target_ids))
                        pred_text = tokenizer.decode(generated[row_index])
                        sample_summary = f"gold={gold_text!r} pred={pred_text!r}"
    model.train()
    return round(hits / max(1, len(examples)), 4), sample_summary


def _build_rc_arm(
    arm_name: str,
    vocab_size: int,
    dimension: int,
    untied_embeddings: bool,
    device: torch.device,
) -> tuple[torch.nn.Module, str]:
    if arm_name == "full_attn_rope_5l":
        cfg = local_probe_config(
            local_mixer="swa",
            frontend="subword",
            vocab_size=vocab_size,
            model_dimension=dimension,
            physical_layer_count=5,
            repeat_passes=2,
            hyper_connection_lanes=1,
            full_attention_interval=1,
        )
        cfg.full_attention_use_rope = True
        cfg.sliding_window = cfg.max_position_embeddings
        cfg.tie_embeddings = not untied_embeddings
        return HybridCognitiveCore(cfg).to(device), "ruler"
    if arm_name == "zero_trust_mixer_loop":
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
        cfg.tie_embeddings = not untied_embeddings
        return ZeroTrustDualDoorHIRPA(cfg, mixer_loop_count=2).to(device), "zero_trust"
    if arm_name == "slot_delta_3to1":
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
        cfg.monotone_slot_decay = True
        cfg.tie_embeddings = not untied_embeddings
        return ZeroTrustDualDoorHIRPA(cfg, mixer_loop_count=2).to(device), "zero_trust"
    if arm_name == "slot_delta_pure":
        cfg = local_probe_config(
            local_mixer="deltanet",
            frontend="subword",
            vocab_size=vocab_size,
            model_dimension=dimension,
            physical_layer_count=4,
            repeat_passes=2,
            macro_slot_count=4,
            control_bus_dimension=max(16, dimension // 2),
            full_attention_interval=0,
        )
        cfg.monotone_slot_decay = True
        cfg.tie_embeddings = not untied_embeddings
        return ZeroTrustDualDoorHIRPA(cfg, mixer_loop_count=2).to(device), "zero_trust"
    raise ValueError(f"Unknown rc arm: {arm_name!r}")


def run_arm(
    arm_name: str,
    steps: int,
    batch_size: int,
    dimension: int,
    eval_count: int,
    seed: int,
    peak_learning_rate: float,
    untied_embeddings: bool,
    checkpoint_dir: str,
    device: torch.device,
    gate_lr_multiplier: float | None = None,
) -> dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = ProtectedByteSubwordTokenizer()
    model, kind = _build_rc_arm(arm_name, tokenizer.vocab_size, dimension, untied_embeddings, device)
    optimizer, rate_multipliers = _build_optimizer(
        model, kind, peak_learning_rate, gate_lr_multiplier=gate_lr_multiplier
    )

    start_time = time.monotonic()
    for step_index in range(steps):
        base_rate = _learning_rate_for_step(step_index, steps, peak_learning_rate, "cosine")
        for group, multiplier in zip(optimizer.param_groups, rate_multipliers):
            group["lr"] = base_rate * multiplier
        batch = [sample_rc_thought_train_example(rng, tokenizer) for _ in range(batch_size)]
        input_ids, target_ids, loss_mask = _pad_examples(batch, device)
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
        "experiment": "rc_goal_v1",
        "arm": arm_name,
        "seed": seed,
        "steps": steps,
        "untied_embeddings": untied_embeddings,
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
            wrap_gaslight_example(eval_rng, tokenizer, repetitions=repetitions, role_tag=role_tag)
            for _ in range(eval_count)
        ]
        result[label] = _greedy_eval_batched_direct(model, examples, device)

    result["abstention_trivia"] = _greedy_eval_batched_direct(
        model,
        [
            wrap_abstention_example(eval_rng, tokenizer, question=question)
            for question in EVAL_TRIVIA_ABSTENTION_QUESTIONS
        ],
        device,
    )
    sample_traces: dict[str, str] = {}
    result["causal_do_ood_nouns"], sample_traces["causal"] = _greedy_eval_thought_batched(
        model,
        tokenizer,
        [make_causal_thought_example(eval_rng, tokenizer, ood_nouns=True) for _ in range(eval_count)],
        max_new_tokens=32,
        device=device,
    )
    result["temporal_ood_years"], sample_traces["temporal"] = _greedy_eval_thought_batched(
        model,
        tokenizer,
        [make_temporal_thought_example(eval_rng, tokenizer, ood_years=True) for _ in range(eval_count)],
        max_new_tokens=128,
        device=device,
    )
    result["bitfield_flag"], sample_traces["bitfield"] = _greedy_eval_thought_batched(
        model,
        tokenizer,
        [make_bitfield_thought_example(eval_rng, tokenizer) for _ in range(eval_count)],
        max_new_tokens=56,
        device=device,
    )
    result["checksum_xor"], sample_traces["xor"] = _greedy_eval_thought_batched(
        model,
        tokenizer,
        [make_checksum_xor_thought_example(eval_rng, tokenizer) for _ in range(eval_count)],
        max_new_tokens=112,
        device=device,
    )
    result["endian_uint16"], sample_traces["endian"] = _greedy_eval_thought_batched(
        model,
        tokenizer,
        [make_endian_thought_example(eval_rng, tokenizer) for _ in range(eval_count)],
        max_new_tokens=80,
        device=device,
    )
    result["sample_traces"] = sample_traces
    if kind == "zero_trust":
        all_kinds = torch.arange(model.config.kind_vocab_size, device=device)
        doors = model.compute_role_doors(all_kinds)
        trust_values = doors["trust"].squeeze(-1).detach().cpu().tolist()
        write_values = doors["write_gate"].squeeze(-1).detach().cpu().tolist()
        result["trust_sp_th_da_ob"] = [
            round(trust_values[index], 4) for index in (2, 3, 5, 8)
        ]
        result["write_sp_th_da_ob"] = [
            round(write_values[index], 4) for index in (2, 3, 5, 8)
        ]
        if model.config.monotone_slot_decay:
            slot_rates = []
            for block in model.blocks:
                raw = getattr(block.mixer, "decay_step_raw", None)
                if raw is not None:
                    steps_t = F.softplus(raw.detach()) + 1e-4
                    rates = torch.flip(torch.cumsum(torch.flip(steps_t, dims=[0]), dim=0), dims=[0])
                    slot_rates.append([round(float(value), 4) for value in rates.cpu().tolist()])
            result["slot_decay_rates"] = slot_rates

    if checkpoint_dir:
        target_dir = Path(checkpoint_dir) / f"{arm_name}_seed{seed}"
        save_cognitive_checkpoint(model, target_dir, metadata=result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dimension", type=int, default=256)
    parser.add_argument("--eval-count", type=int, default=64)
    parser.add_argument("--seeds", default="42,43")
    parser.add_argument("--arms", default="full_attn_rope_5l,zero_trust_mixer_loop")
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--untied-embeddings", action="store_true")
    parser.add_argument("--gate-lr-multiplier", type=float, default=None)
    parser.add_argument("--checkpoint-dir", default="")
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
                peak_learning_rate=arguments.learning_rate,
                untied_embeddings=arguments.untied_embeddings,
                checkpoint_dir=arguments.checkpoint_dir,
                device=device,
                gate_lr_multiplier=arguments.gate_lr_multiplier,
            )
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
