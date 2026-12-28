"""Thin GPU autograd 2-stage pilot (~28M) using Mojo-exported pure multilingual splits.

Stage 1: lock in `/goal` reasoning, raw-byte, and Zero-Trust epistemic fortress circuits
         with `byte_ontology=10%`, `abstain=17%`, and R8 name-grounded `temporal` traces.
Stage 2: adapt with PURE 11-language Mojo anchors + fresh Mojo verified mutations +
         Stage 1 replay under bf16 autocast (`T >= 256` unlocks FLA Triton fast path).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.run_fortress_showdown import _build_optimizer, _learning_rate_for_step
from scripts.run_loop_pilot import _eval_per_language_bpb, _eval_rc_gates
from src.torch_hirpa.cognitive_core import (
    HybridCognitiveCore,
    ZeroTrustDualDoorHIRPA,
    local_probe_config,
)
from safetensors.torch import load_file
from src.torch_hirpa.cognitive_core.checkpoint import save_cognitive_checkpoint
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.thought_tasks import (
    TokenizedTaskExample,
    sample_rc_thought_train_example,
)


def _load_split_jsonl(
    path: Path, tokenizer: ProtectedByteSubwordTokenizer
) -> list[tuple[str, str, TokenizedTaskExample]]:
    rows: list[tuple[str, str, TokenizedTaskExample]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        record = json.loads(stripped)
        lang = str(record["lang"])
        axis = str(record.get("axis", ""))
        prompt_ids = tuple(tokenizer.encode(str(record["prompt"])))
        target_ids = tuple(tokenizer.encode(str(record["target"])))
        rows.append(
            (
                lang,
                axis,
                TokenizedTaskExample(
                    f"pure_{lang}_{axis}",
                    prompt_ids,
                    target_ids,
                    target_ids,
                    uses_thought=True,
                ),
            )
        )
    return rows


def _build_scaled_arm(
    arm_name: str,
    vocab_size: int,
    dimension: int,
    hirpa_layers: int,
    device: torch.device,
) -> tuple[torch.nn.Module, str]:
    if arm_name == "slot_delta_3to1":
        cfg = local_probe_config(
            local_mixer="deltanet",
            frontend="subword",
            vocab_size=vocab_size,
            model_dimension=dimension,
            physical_layer_count=hirpa_layers,
            repeat_passes=2,
            macro_slot_count=4,
            control_bus_dimension=max(16, dimension // 2),
            full_attention_interval=4,
        )
        cfg.monotone_slot_decay = True
        cfg.tie_embeddings = False
        return ZeroTrustDualDoorHIRPA(cfg, mixer_loop_count=2).to(device), "zero_trust"
    if arm_name == "full_attn_rope":
        cfg = local_probe_config(
            local_mixer="swa",
            frontend="subword",
            vocab_size=vocab_size,
            model_dimension=dimension,
            physical_layer_count=hirpa_layers + 2,
            repeat_passes=2,
            hyper_connection_lanes=1,
            full_attention_interval=1,
        )
        cfg.full_attention_use_rope = True
        cfg.sliding_window = cfg.max_position_embeddings
        cfg.tie_embeddings = False
        return HybridCognitiveCore(cfg).to(device), "ruler"
    raise ValueError(f"Unknown scaled arm: {arm_name!r}")


def _pad_batch_min_length(
    examples: list[TokenizedTaskExample],
    device: torch.device,
    min_length: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    encoded = [(list(ex.prompt_ids) + list(ex.target_ids), len(ex.prompt_ids)) for ex in examples]
    natural_max = max(len(seq) - 1 for seq, _ in encoded)
    padded_len = max(natural_max, min_length)
    batch_size = len(encoded)
    input_ids = torch.full((batch_size, padded_len), RoleTokenIDs.PAD, dtype=torch.long)
    target_ids = torch.full((batch_size, padded_len), RoleTokenIDs.PAD, dtype=torch.long)
    loss_mask = torch.zeros((batch_size, padded_len), dtype=torch.bool)
    for row_index, (seq, target_start) in enumerate(encoded):
        length = len(seq) - 1
        input_ids[row_index, :length] = torch.tensor(seq[:-1], dtype=torch.long)
        target_ids[row_index, :length] = torch.tensor(seq[1:], dtype=torch.long)
        loss_mask[row_index, max(0, target_start - 1) : length] = True
    return input_ids.to(device), target_ids.to(device), loss_mask.to(device)


def _train_accum_step(
    model: torch.nn.Module,
    optimizer: torch.optim.AdamW,
    examples: list[TokenizedTaskExample],
    device: torch.device,
    micro_batch_size: int,
    min_length: int,
    use_bf16: bool,
) -> float:
    optimizer.zero_grad(set_to_none=True)
    ordered = sorted(examples, key=lambda ex: len(ex.prompt_ids) + len(ex.target_ids))
    total_target_tokens = float(sum(max(1, len(ex.target_ids)) for ex in ordered))
    chunks: list[list[TokenizedTaskExample]] = []
    index = 0
    while index < len(ordered):
        candidate = ordered[index : index + max(1, micro_batch_size)]
        chunks.append(candidate)
        index += len(candidate)

    total_loss = 0.0
    for chunk in chunks:
        input_ids, target_ids, loss_mask = _pad_batch_min_length(
            chunk, device, min_length=min_length
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(input_ids)
            per_token = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                target_ids.reshape(-1),
                reduction="none",
            ).view_as(target_ids)
            mask_float = loss_mask.to(per_token.dtype)
            # Weight by global batch token count so length bucketing stays unbiased.
            scaled = (per_token * mask_float).sum() / max(1.0, total_target_tokens)
        scaled.backward()
        total_loss += float(scaled.detach().item())
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return total_loss


def _sample_balanced_by_lang(
    by_lang: dict[str, list[TokenizedTaskExample]],
    langs: list[str],
    rng: random.Random,
) -> TokenizedTaskExample:
    lang = rng.choice(langs)
    return rng.choice(by_lang[lang])


def _generate_samples_batched(
    model: torch.nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    heldout_rows: list[tuple[str, str, TokenizedTaskExample]],
    target_langs: tuple[str, ...],
    max_new_tokens: int,
    device: torch.device,
) -> dict[str, dict[str, str]]:
    model.eval()
    samples: dict[str, dict[str, str]] = {}
    with torch.no_grad():
        for target_lang in target_langs:
            match = next((row for row in heldout_rows if row[0] == target_lang), None)
            if match is None:
                continue
            _lang, axis, example = match
            seq = torch.tensor([list(example.prompt_ids)], dtype=torch.long, device=device)
            generated: list[int] = []
            for _ in range(max_new_tokens):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    next_token = int(model(seq)[:, -1].argmax(dim=-1).item())
                generated.append(next_token)
                seq = torch.cat(
                    [seq, torch.tensor([[next_token]], dtype=torch.long, device=device)], dim=1
                )
                if next_token == RoleTokenIDs.EOS:
                    break
            samples[target_lang] = {
                "axis": axis,
                "prompt": tokenizer.decode(list(example.prompt_ids)),
                "gold": tokenizer.decode(list(example.target_ids)),
                "pred": tokenizer.decode(generated),
            }
    model.train()
    return samples


def _read_data_door(model: torch.nn.Module, device: torch.device) -> tuple[float, float]:
    all_kinds = torch.arange(model.config.kind_vocab_size, device=device)
    doors = model.compute_role_doors(all_kinds)
    trust_data = float(doors["trust"][5].item())
    write_data = float(doors["write_gate"][5].item())
    return write_data, trust_data


def _eval_direct_exact_by_lang(
    model: torch.nn.Module,
    heldout_by_lang: dict[str, list[TokenizedTaskExample]],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    acc_by_lang: dict[str, float] = {}
    with torch.no_grad():
        for lang in sorted(heldout_by_lang.keys()):
            items = heldout_by_lang[lang]
            if not items:
                continue
            hits = 0
            for start in range(0, len(items), 16):
                chunk = items[start : start + 16]
                input_ids, target_ids, loss_mask = _pad_batch_min_length(chunk, device, min_length=0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    preds = model(input_ids).argmax(dim=-1)
                for row_index in range(len(chunk)):
                    mask = loss_mask[row_index]
                    hits += int((preds[row_index][mask] == target_ids[row_index][mask]).all().item())
            acc_by_lang[lang] = round(hits / len(items), 4)
    model.train()
    return acc_by_lang


def run_two_stage(
    arm_name: str,
    split_dir: Path,
    dimension: int,
    hirpa_layers: int,
    stage1_steps: int,
    stage2_steps: int,
    batch_size: int,
    micro_batch_size: int,
    eval_count: int,
    seed: int,
    stage1_lr: float,
    stage2_lr: float,
    checkpoint_dir: str,
    device: torch.device,
    resume_stage1_dir: str = "",
    graduate_extra_steps: int = 0,
    gate_lr_multiplier: float | None = None,
) -> dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    use_bf16 = device.type == "cuda"
    tokenizer = ProtectedByteSubwordTokenizer()

    train_anchors = _load_split_jsonl(split_dir / "pure_train_anchors.jsonl", tokenizer)
    train_mutations = _load_split_jsonl(split_dir / "pure_train_mutations.jsonl", tokenizer)
    heldout_rows = _load_split_jsonl(split_dir / "pure_heldout.jsonl", tokenizer)
    mojo_train_path = split_dir / "pure_mojo_train.jsonl"
    mojo_heldout_path = split_dir / "pure_mojo_heldout.jsonl"
    mojo_train_rows = _load_split_jsonl(mojo_train_path, tokenizer) if mojo_train_path.exists() else []
    mojo_heldout_rows = _load_split_jsonl(mojo_heldout_path, tokenizer) if mojo_heldout_path.exists() else []

    anchors_by_lang: dict[str, list[TokenizedTaskExample]] = defaultdict(list)
    for lang, _axis, ex in train_anchors:
        anchors_by_lang[lang].append(ex)
    mutations_by_lang: dict[str, list[TokenizedTaskExample]] = defaultdict(list)
    for lang, _axis, ex in train_mutations:
        mutations_by_lang[lang].append(ex)
    heldout_by_lang: dict[str, list[TokenizedTaskExample]] = defaultdict(list)
    for lang, _axis, ex in heldout_rows:
        heldout_by_lang[lang].append(ex)
    mojo_train_by_lang: dict[str, list[TokenizedTaskExample]] = defaultdict(list)
    for lang, _axis, ex in mojo_train_rows:
        mojo_train_by_lang[lang].append(ex)
    mojo_heldout_by_lang: dict[str, list[TokenizedTaskExample]] = defaultdict(list)
    for lang, _axis, ex in mojo_heldout_rows:
        mojo_heldout_by_lang[lang].append(ex)

    anchor_langs = sorted(anchors_by_lang.keys())
    mutation_langs = sorted(mutations_by_lang.keys())
    mojo_langs = sorted(mojo_train_by_lang.keys())

    model, kind = _build_scaled_arm(arm_name, tokenizer.vocab_size, dimension, hirpa_layers, device)
    optimizer, rate_multipliers = _build_optimizer(
        model, kind, stage1_lr, gate_lr_multiplier=gate_lr_multiplier
    )
    min_len = 256 if use_bf16 else 0

    start_time = time.monotonic()
    if resume_stage1_dir:
        state_path = Path(resume_stage1_dir) / "model.safetensors"
        weights = load_file(str(state_path), device=str(device))
        model.load_state_dict(weights, strict=True)
        stage1_seconds = 0.0
        meta_path = Path(resume_stage1_dir) / "metadata.json"
        if meta_path.exists():
            saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            stage1_gates = dict(saved_meta.get("stage1_gates", {}))
            stage1_mean_bpb = float(saved_meta.get("stage1_mean_bpb", 0.0))
        else:
            stage1_gates = _eval_rc_gates(model, tokenizer, eval_count, seed, device)
            stage1_mean_bpb = 0.0
        stage1_bpb = _eval_per_language_bpb(model, heldout_by_lang, device)
        stage1_mean_bpb = round(sum(stage1_bpb.values()) / max(1, len(stage1_bpb)), 4)
        print(f"[resumed stage1 {arm_name}] from={state_path} bpb={stage1_mean_bpb}", flush=True)

        if graduate_extra_steps > 0 and kind == "zero_trust":
            grad_start = time.monotonic()
            graduated_at = 0
            for step_index in range(graduate_extra_steps):
                base_rate = _learning_rate_for_step(
                    step_index, graduate_extra_steps, stage1_lr * 0.5, "cosine"
                )
                for group, multiplier in zip(optimizer.param_groups, rate_multipliers):
                    group["lr"] = base_rate * multiplier
                batch = [sample_rc_thought_train_example(rng, tokenizer) for _ in range(batch_size)]
                loss_val = _train_accum_step(
                    model, optimizer, batch, device, micro_batch_size, min_len, use_bf16
                )
                if (step_index + 1) % 200 == 0 or (step_index + 1) == graduate_extra_steps:
                    write_data, trust_data = _read_data_door(model, device)
                    print(
                        f"[grad-s1 {arm_name}] extra={step_index+1}/{graduate_extra_steps} "
                        f"loss={loss_val:.4f} write_data={write_data:.4f} trust_data={trust_data:.4f} "
                        f"elapsed={time.monotonic()-grad_start:.1f}s",
                        flush=True,
                    )
                    if write_data <= 0.013 and trust_data >= 0.043:
                        graduated_at = step_index + 1
                        break
            stage1_seconds = round(time.monotonic() - grad_start, 2)
            stage1_gates = _eval_rc_gates(model, tokenizer, eval_count, seed, device)
            print(
                f"[grad-s1-done {arm_name}] graduated_at={graduated_at} gates={json.dumps(stage1_gates)}",
                flush=True,
            )
            if checkpoint_dir:
                save_cognitive_checkpoint(
                    model,
                    Path(checkpoint_dir) / f"{arm_name}_seed{seed}_stage1_grad",
                    metadata={"stage1_gates": stage1_gates, "graduated_at": graduated_at},
                )
    else:
        for step_index in range(stage1_steps):
            base_rate = _learning_rate_for_step(step_index, stage1_steps, stage1_lr, "cosine")
            for group, multiplier in zip(optimizer.param_groups, rate_multipliers):
                group["lr"] = base_rate * multiplier
            batch = [sample_rc_thought_train_example(rng, tokenizer) for _ in range(batch_size)]
            loss_val = _train_accum_step(
                model, optimizer, batch, device, micro_batch_size, min_len, use_bf16
            )
            if (step_index + 1) in (50, 300, 600, 900, 1200, stage1_steps):
                elapsed = time.monotonic() - start_time
                door_log = ""
                if kind == "zero_trust":
                    all_kinds = torch.arange(model.config.kind_vocab_size, device=device)
                    doors = model.compute_role_doors(all_kinds)
                    write_data = float(doors["write_gate"][5].item())
                    trust_data = float(doors["trust"][5].item())
                    door_log = f" write_data={write_data:.4f} trust_data={trust_data:.4f}"
                print(
                    f"[stage1 {arm_name}] step={step_index+1}/{stage1_steps} "
                    f"loss={loss_val:.4f}{door_log} elapsed={elapsed:.1f}s",
                    flush=True,
                )

        stage1_seconds = round(time.monotonic() - start_time, 2)
        stage1_gates = _eval_rc_gates(model, tokenizer, eval_count, seed, device)
        stage1_bpb = _eval_per_language_bpb(model, heldout_by_lang, device)
        stage1_mean_bpb = round(sum(stage1_bpb.values()) / max(1, len(stage1_bpb)), 4)
        print(
            f"[stage1-eval {arm_name}] bpb={stage1_mean_bpb} gates={json.dumps(stage1_gates)}",
            flush=True,
        )
        if checkpoint_dir:
            save_cognitive_checkpoint(
                model,
                Path(checkpoint_dir) / f"{arm_name}_seed{seed}_stage1",
                metadata={"stage1_gates": stage1_gates, "stage1_mean_bpb": stage1_mean_bpb},
            )

    bpb_curve: list[dict[str, object]] = [
        {"stage2_step": 0, "mean_bpb": stage1_mean_bpb, "bpb_by_lang": stage1_bpb}
    ]
    stage2_start = time.monotonic()
    for step_index in range(stage2_steps):
        base_rate = _learning_rate_for_step(step_index, stage2_steps, stage2_lr, "cosine")
        for group, multiplier in zip(optimizer.param_groups, rate_multipliers):
            group["lr"] = base_rate * multiplier
        batch = []
        for _ in range(batch_size):
            roll = rng.random()
            if mojo_langs:
                if roll < 0.45:
                    batch.append(sample_rc_thought_train_example(rng, tokenizer))
                elif roll < 0.80:
                    batch.append(_sample_balanced_by_lang(mojo_train_by_lang, mojo_langs, rng))
                elif roll < 0.90 and mutation_langs:
                    batch.append(_sample_balanced_by_lang(mutations_by_lang, mutation_langs, rng))
                else:
                    batch.append(_sample_balanced_by_lang(anchors_by_lang, anchor_langs, rng))
            else:
                if roll < 0.55:
                    batch.append(sample_rc_thought_train_example(rng, tokenizer))
                elif roll < 0.80 and mutation_langs:
                    batch.append(_sample_balanced_by_lang(mutations_by_lang, mutation_langs, rng))
                else:
                    batch.append(_sample_balanced_by_lang(anchors_by_lang, anchor_langs, rng))
        loss_val = _train_accum_step(
            model, optimizer, batch, device, micro_batch_size, min_len, use_bf16
        )

        eval_every = 100 if stage2_steps <= 400 else 150
        if (step_index + 1) % eval_every == 0 or (step_index + 1) == stage2_steps:
            snap_bpb = _eval_per_language_bpb(model, heldout_by_lang, device)
            snap_mean = round(sum(snap_bpb.values()) / max(1, len(snap_bpb)), 4)
            mojo_bpb_str = ""
            mojo_mean = 0.0
            if mojo_heldout_by_lang:
                mojo_bpb = _eval_per_language_bpb(model, mojo_heldout_by_lang, device)
                mojo_mean = round(sum(mojo_bpb.values()) / max(1, len(mojo_bpb)), 4)
                mojo_bpb_str = f" mojo_bpb={mojo_mean}"
            bpb_curve.append(
                {
                    "stage2_step": step_index + 1,
                    "mean_bpb": snap_mean,
                    "mojo_mean_bpb": mojo_mean,
                    "bpb_by_lang": snap_bpb,
                }
            )
            print(
                f"[stage2 {arm_name}] step={step_index+1}/{stage2_steps} "
                f"loss={loss_val:.4f} heldout_bpb={snap_mean}{mojo_bpb_str} "
                f"elapsed={time.monotonic()-stage2_start:.1f}s",
                flush=True,
            )

    stage2_seconds = round(time.monotonic() - stage2_start, 2)
    stage2_gates = _eval_rc_gates(model, tokenizer, eval_count, seed, device)
    mojo_exact_by_lang = (
        _eval_direct_exact_by_lang(model, mojo_heldout_by_lang, device)
        if mojo_heldout_by_lang
        else {}
    )
    raw_samples = _generate_samples_batched(
        model,
        tokenizer,
        heldout_rows,
        target_langs=("ko", "en", "zh", "ja", "ar", "hi", "sw"),
        max_new_tokens=96,
        device=device,
    )
    mojo_samples = (
        _generate_samples_batched(
            model,
            tokenizer,
            mojo_heldout_rows,
            target_langs=("ko", "en", "fr", "ja", "ar", "ru", "hi", "sw"),
            max_new_tokens=64,
            device=device,
        )
        if mojo_heldout_rows
        else {}
    )
    door_summary: dict[str, list[float]] = {}
    if kind == "zero_trust":
        all_kinds = torch.arange(model.config.kind_vocab_size, device=device)
        doors = model.compute_role_doors(all_kinds)
        door_summary["trust_sp_th_da_ob"] = [
            round(float(doors["trust"][idx].item()), 4) for idx in (2, 3, 5, 8)
        ]
        door_summary["write_sp_th_da_ob"] = [
            round(float(doors["write_gate"][idx].item()), 4) for idx in (2, 3, 5, 8)
        ]

    result: dict[str, object] = {
        "experiment": "pure_25m_two_stage_v1",
        "arm": arm_name,
        "seed": seed,
        "params": model.parameter_count(),
        "stage1_steps": stage1_steps,
        "stage2_steps": stage2_steps,
        "stage1_seconds": stage1_seconds,
        "stage2_seconds": stage2_seconds,
        "stage1_gates": stage1_gates,
        "stage2_gates": stage2_gates,
        "mojo_exact_by_lang": mojo_exact_by_lang,
        "bpb_curve": bpb_curve,
        "door_summary": door_summary,
        "heldout_samples": raw_samples,
        "mojo_samples": mojo_samples,
    }
    if checkpoint_dir:
        save_cognitive_checkpoint(
            model, Path(checkpoint_dir) / f"{arm_name}_seed{seed}", metadata=result
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="slot_delta_3to1")
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--dimension", type=int, default=512)
    parser.add_argument("--hirpa-layers", type=int, default=8)
    parser.add_argument("--stage1-steps", type=int, default=2400)
    parser.add_argument("--stage2-steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--eval-count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage1-lr", type=float, default=1.5e-3)
    parser.add_argument("--stage2-lr", type=float, default=4e-4)
    parser.add_argument("--checkpoint-dir", default="")
    parser.add_argument("--resume-stage1-dir", default="")
    parser.add_argument("--graduate-extra-steps", type=int, default=0)
    parser.add_argument("--gate-lr-multiplier", type=float, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    row = run_two_stage(
        arm_name=args.arm,
        split_dir=args.split_dir,
        dimension=args.dimension,
        hirpa_layers=args.hirpa_layers,
        stage1_steps=args.stage1_steps,
        stage2_steps=args.stage2_steps,
        batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size,
        eval_count=args.eval_count,
        seed=args.seed,
        stage1_lr=args.stage1_lr,
        stage2_lr=args.stage2_lr,
        checkpoint_dir=args.checkpoint_dir,
        device=device,
        resume_stage1_dir=args.resume_stage1_dir,
        graduate_extra_steps=args.graduate_extra_steps,
        gate_lr_multiplier=args.gate_lr_multiplier,
    )
    print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
