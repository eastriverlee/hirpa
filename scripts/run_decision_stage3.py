"""Stage 3 pure-Mojo Jev-style decision training with contrast-group batches.

Loads a Stage 2 checkpoint and mixes:
  - 50% pure-Mojo decision contrast groups (75% direct System 1, 25% `<thought>` System 2)
  - 40% Stage 1 Relational Carving replay (protects `<abstain>` and raw-byte gates)
  - 10% pure-Mojo multilingual script corpus (retains en/ko/ja byte literacy)

Optionally adds coordinate-free relational & contrast-vector stimulus losses
from a discarded temporary LLM's intermediate hidden states (zero extra heads,
zero logit KD, host completely absent at evaluation time).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from scripts.eval_decision_suite import evaluate_model_on_suite, load_decision_jsonl
from scripts.run_25m_pure_pilot import (
    _build_scaled_arm,
    _load_split_jsonl,
    _pad_batch_min_length,
    _sample_balanced_by_lang,
    _train_accum_step,
)
from scripts.run_fortress_showdown import _build_optimizer, _learning_rate_for_step
from scripts.run_loop_pilot import _eval_rc_gates
from src.torch_hirpa.cognitive_core.checkpoint import save_cognitive_checkpoint
from src.torch_hirpa.cognitive_core.frontend import ProtectedByteSubwordTokenizer
from src.torch_hirpa.cognitive_core.thought_tasks import (
    TokenizedTaskExample,
    sample_rc_thought_train_example,
)


def capture_slow_core_anchor(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    anchor: dict[str, torch.Tensor] = {}
    for name, parameter in model.named_parameters():
        if _is_slow_core_parameter(name):
            anchor[name] = parameter.detach().clone()
    return anchor


def _is_slow_core_parameter(name: str) -> bool:
    return (
        name.startswith("write_gate_logits")
        or name.startswith("trust_logits")
        or name.startswith("trust_alpha_logit")
        or "decay_step_raw" in name
        or name.startswith("blocks.0.")
        or name.startswith("blocks.1.")
        or name.startswith("blocks.2.")
        or name.startswith("blocks.3.")
    )


def compute_synaptic_anchor_loss(
    model: torch.nn.Module,
    anchor: dict[str, torch.Tensor],
) -> torch.Tensor:
    terms: list[torch.Tensor] = []
    for name, parameter in model.named_parameters():
        if name in anchor:
            diff = parameter.float() - anchor[name].float()
            terms.append(diff.pow(2).mean())
    if not terms:
        return next(model.parameters()).new_tensor(0.0)
    return torch.stack(terms).mean()


def _build_cms_optimizer(
    model: torch.nn.Module,
    kind: str,
    learning_rate: float,
    slow_scale: float,
) -> tuple[torch.optim.Optimizer, list[float]]:
    if slow_scale >= 1.0:
        return _build_optimizer(model, kind, learning_rate)
    slow_params: list[torch.nn.Parameter] = []
    fast_params: list[torch.nn.Parameter] = []
    gate_params: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if (
            name.startswith("write_gate_logits")
            or name.startswith("trust_logits")
            or name.startswith("trust_alpha_logit")
        ):
            gate_params.append(parameter)
        elif _is_slow_core_parameter(name):
            slow_params.append(parameter)
        else:
            fast_params.append(parameter)
    groups = [
        {"params": fast_params, "lr": learning_rate, "weight_decay": 0.01},
        {"params": slow_params, "lr": learning_rate * slow_scale, "weight_decay": 0.01},
        {"params": gate_params, "lr": learning_rate * slow_scale, "weight_decay": 0.0},
    ]
    multipliers = [1.0, slow_scale, slow_scale]
    return torch.optim.AdamW(groups, betas=(0.9, 0.95)), multipliers


def compute_relational_geometry_loss(
    hirpa_hidden: torch.Tensor,
    stimulus_vectors: torch.Tensor | list[torch.Tensor],
) -> torch.Tensor:
    if hirpa_hidden.shape[0] < 2:
        return hirpa_hidden.new_tensor(0.0)
    h_norm = F.normalize(hirpa_hidden.float(), dim=-1)
    h_gram = h_norm @ h_norm.T
    banks = stimulus_vectors if isinstance(stimulus_vectors, list) else [stimulus_vectors]
    s_gram = torch.stack(
        [
            F.normalize(bank.float(), dim=-1) @ F.normalize(bank.float(), dim=-1).T
            for bank in banks
        ],
        dim=0,
    ).mean(dim=0)
    mask = ~torch.eye(h_gram.shape[0], dtype=torch.bool, device=h_gram.device)
    return F.smooth_l1_loss(h_gram[mask], s_gram[mask])


def compute_contrast_direction_loss(
    hirpa_hidden: torch.Tensor,
    stimulus_vectors: torch.Tensor | list[torch.Tensor],
    group_ids: list[str],
) -> torch.Tensor:
    buckets: dict[str, list[int]] = defaultdict(list)
    for index, gid in enumerate(group_ids):
        buckets[gid].append(index)

    banks = stimulus_vectors if isinstance(stimulus_vectors, list) else [stimulus_vectors]
    h_float = hirpa_hidden.float()
    s_floats = [bank.float() for bank in banks]
    h_deltas: list[torch.Tensor] = []
    s_delta_lists: list[list[torch.Tensor]] = [[] for _ in s_floats]
    for indices in buckets.values():
        if len(indices) < 2:
            continue
        for left_pos in range(len(indices)):
            for right_pos in range(left_pos + 1, len(indices)):
                left = indices[left_pos]
                right = indices[right_pos]
                diffs = [s_bank[left] - s_bank[right] for s_bank in s_floats]
                if any(float(diff.norm().item()) < 1e-6 for diff in diffs):
                    continue
                h_deltas.append(h_float[left] - h_float[right])
                for bank_index, diff in enumerate(diffs):
                    s_delta_lists[bank_index].append(diff)
    if len(h_deltas) < 2:
        return hirpa_hidden.new_tensor(0.0)
    h_dirs = F.normalize(torch.stack(h_deltas, dim=0), dim=-1)
    # Average coordinate-free contrast Grams across teachers without mixing hidden axes.
    s_gram = torch.stack(
        [
            F.normalize(torch.stack(deltas, dim=0), dim=-1)
            @ F.normalize(torch.stack(deltas, dim=0), dim=-1).T
            for deltas in s_delta_lists
        ],
        dim=0,
    ).mean(dim=0)
    return F.mse_loss(h_dirs @ h_dirs.T, s_gram)


def _load_decision_groups_with_indices(
    path: Path,
) -> tuple[
    list[list[tuple[int, dict[str, object]]]],
    dict[str, list[list[tuple[int, dict[str, object]]]]],
]:
    grouped: dict[str, list[tuple[int, dict[str, object]]]] = defaultdict(list)
    for row_index, item in enumerate(load_decision_jsonl(path)):
        grouped[str(item["group_id"])].append((row_index, item))
    all_groups = list(grouped.values())
    by_role: dict[str, list[list[tuple[int, dict[str, object]]]]] = defaultdict(list)
    for group in all_groups:
        by_role[str(group[0][1]["role"])].append(group)
    return all_groups, by_role


def _load_decision_groups(
    path: Path,
) -> tuple[list[list[dict[str, object]]], dict[str, list[list[dict[str, object]]]]]:
    all_indexed, by_role_indexed = _load_decision_groups_with_indices(path)
    all_groups = [[item for _idx, item in group] for group in all_indexed]
    by_role = {
        role: [[item for _idx, item in group] for group in groups]
        for role, groups in by_role_indexed.items()
    }
    return all_groups, by_role


def _decision_item_to_example(
    item: dict[str, object],
    tokenizer: ProtectedByteSubwordTokenizer,
    use_thought: bool,
) -> TokenizedTaskExample:
    raw_prompt = str(item["prompt"])
    label = str(item["label"])
    thought = str(item.get("thought", ""))
    if use_thought and thought and raw_prompt.endswith("<answer>"):
        prompt_text = raw_prompt[: -len("<answer>")] + "<thought>"
        target_text = f"{thought}<answer>{label}<EOS>"
    else:
        prompt_text = raw_prompt
        target_text = f"{label}<EOS>"
    prompt_ids = tuple(tokenizer.encode(prompt_text))
    target_ids = tuple(tokenizer.encode(target_text))
    return TokenizedTaskExample(
        str(item["id"]),
        prompt_ids,
        target_ids,
        target_ids,
        uses_thought=use_thought,
    )


def _sample_decision_batch(
    by_role: dict[str, list[list[dict[str, object]]]],
    roles: list[str],
    target_count: int,
    thought_mix: float,
    tokenizer: ProtectedByteSubwordTokenizer,
    rng: random.Random,
) -> list[TokenizedTaskExample]:
    batch: list[TokenizedTaskExample] = []
    while len(batch) < target_count:
        role = rng.choice(roles)
        group = rng.choice(by_role[role])
        # Keep every sibling of a contrast group in the same step to defeat class priors.
        for item in group:
            use_thought = rng.random() < thought_mix
            batch.append(_decision_item_to_example(item, tokenizer, use_thought))
            if len(batch) >= target_count:
                break
    return batch


def _sample_decision_chunks_with_meta(
    by_role_indexed: dict[str, list[list[tuple[int, dict[str, object]]]]],
    roles: list[str],
    target_count: int,
    chunk_limit: int,
    thought_mix: float,
    byte_thought_mix: float,
    tokenizer: ProtectedByteSubwordTokenizer,
    rng: random.Random,
) -> list[list[tuple[int, str, str, TokenizedTaskExample]]]:
    chunks: list[list[tuple[int, str, str, TokenizedTaskExample]]] = []
    current: list[tuple[int, str, str, TokenizedTaskExample]] = []
    total = 0
    while total < target_count:
        role = rng.choice(roles)
        group = rng.choice(by_role_indexed[role])
        if current and len(current) + len(group) > chunk_limit:
            chunks.append(current)
            current = []
        for row_index, item in group:
            item_role = str(item["role"])
            active_mix = byte_thought_mix if item_role == "byte_contract" else thought_mix
            use_thought = rng.random() < active_mix
            example = _decision_item_to_example(item, tokenizer, use_thought)
            current.append((row_index, str(item["group_id"]), item_role, example))
            total += 1
    if current:
        chunks.append(current)
    return chunks


def _train_stimulus_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    decision_chunks: list[list[tuple[int, str, str, TokenizedTaskExample]]],
    other_examples: list[TokenizedTaskExample],
    stimulus_banks: list[torch.Tensor],
    geometry_weight: float,
    contrast_weight: float,
    skip_stimulus_roles: set[str],
    anchor_params: dict[str, torch.Tensor] | None,
    anchor_l2_weight: float,
    device: torch.device,
    micro_batch_size: int,
    min_length: int,
    use_bf16: bool,
) -> tuple[float, float, float]:
    optimizer.zero_grad(set_to_none=True)
    decision_examples = [ex for chunk in decision_chunks for _idx, _gid, _role, ex in chunk]
    total_target_tokens = float(
        sum(len(ex.target_ids) for ex in decision_examples)
        + sum(len(ex.target_ids) for ex in other_examples)
    )
    total_ce = 0.0
    total_geom = 0.0
    total_contrast = 0.0
    chunk_count = max(1, len(decision_chunks))

    for chunk in decision_chunks:
        row_indices = [row_idx for row_idx, _gid, _role, _ex in chunk]
        group_ids = [gid for _row_idx, gid, _role, _ex in chunk]
        chunk_roles = [role for _row_idx, _gid, role, _ex in chunk]
        examples = [ex for _row_idx, _gid, _role, ex in chunk]
        input_ids, target_ids, loss_mask = _pad_batch_min_length(
            examples, device, min_length=min_length
        )
        prompt_last = torch.tensor(
            [len(ex.prompt_ids) - 1 for ex in examples], dtype=torch.long, device=device
        )
        row_positions = torch.arange(len(examples), device=device)
        keep_positions = [
            pos for pos, role in enumerate(chunk_roles) if role not in skip_stimulus_roles
        ]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            hidden, _aux = model.forward_hidden(input_ids)
            raw_logits = (
                hidden @ model.embedding.weight.T
                if model.lm_head is None
                else model.lm_head(hidden)
            )
            cap = model.config.final_logit_softcap
            logits = cap * torch.tanh(raw_logits / cap) if cap > 0.0 else raw_logits
            per_token = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                target_ids.reshape(-1),
                reduction="none",
            ).view_as(target_ids)
            ce_loss = (per_token * loss_mask.to(per_token.dtype)).sum() / max(
                1.0, total_target_tokens
            )
            last_hidden = hidden[row_positions, prompt_last]
            if len(keep_positions) >= 2:
                kept_rows = [row_indices[pos] for pos in keep_positions]
                kept_groups = [group_ids[pos] for pos in keep_positions]
                kept_hidden = last_hidden[keep_positions]
                stimulus_slices = [bank[kept_rows].to(device) for bank in stimulus_banks]
                geom_loss = compute_relational_geometry_loss(kept_hidden, stimulus_slices)
                contrast_loss = compute_contrast_direction_loss(
                    kept_hidden, stimulus_slices, kept_groups
                )
            else:
                geom_loss = last_hidden.new_tensor(0.0)
                contrast_loss = last_hidden.new_tensor(0.0)
            scaled = (
                ce_loss
                + (geometry_weight / chunk_count) * geom_loss
                + (contrast_weight / chunk_count) * contrast_loss
            )
        scaled.backward()
        total_ce += float(ce_loss.detach().item())
        total_geom += float(geom_loss.detach().item()) / chunk_count
        total_contrast += float(contrast_loss.detach().item()) / chunk_count

    ordered_other = sorted(other_examples, key=lambda ex: len(ex.prompt_ids) + len(ex.target_ids))
    index = 0
    while index < len(ordered_other):
        candidate = ordered_other[index : index + micro_batch_size]
        max_len = max(len(ex.prompt_ids) + len(ex.target_ids) for ex in candidate)
        if max_len > 448 and len(candidate) > 6:
            candidate = ordered_other[index : index + 6]
        input_ids, target_ids, loss_mask = _pad_batch_min_length(
            candidate, device, min_length=min_length
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(input_ids)
            per_token = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                target_ids.reshape(-1),
                reduction="none",
            ).view_as(target_ids)
            ce_loss = (per_token * loss_mask.to(per_token.dtype)).sum() / max(
                1.0, total_target_tokens
            )
        ce_loss.backward()
        total_ce += float(ce_loss.detach().item())
        index += len(candidate)

    if anchor_params is not None and anchor_l2_weight > 0.0:
        anchor_loss = anchor_l2_weight * compute_synaptic_anchor_loss(model, anchor_params)
        anchor_loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return total_ce, total_geom, total_contrast


def _select_quick_ood_items(ood_items: list[dict[str, object]]) -> list[dict[str, object]]:
    ood_by_role: dict[str, list[dict[str, object]]] = defaultdict(list)
    for item in ood_items:
        ood_by_role[str(item["role"])].append(item)
    selected: list[dict[str, object]] = []
    for role in sorted(ood_by_role.keys()):
        seen_groups: set[str] = set()
        for item in ood_by_role[role]:
            gid = str(item["group_id"])
            if gid not in seen_groups and len(seen_groups) >= 4:
                continue
            seen_groups.add(gid)
            selected.append(item)
    return selected


def run_stage3(
    arm_name: str,
    init_checkpoint_dir: str,
    decision_train_path: Path,
    decision_ood_path: Path,
    mojo_train_path: Path,
    swe_eval_path: Path,
    dimension: int,
    hirpa_layers: int,
    steps: int,
    batch_size: int,
    micro_batch_size: int,
    learning_rate: float,
    decision_fraction: float,
    replay_fraction: float,
    thought_mix: float,
    escalate_threshold: float,
    eval_count: int,
    seed: int,
    checkpoint_dir: str,
    device: torch.device,
    stimulus_path: str = "",
    geometry_weight: float = 0.0,
    contrast_weight: float = 0.0,
    skip_stimulus_roles: str = "byte_contract",
    cms_slow_lr_scale: float = 1.0,
    anchor_l2_weight: float = 0.0,
    byte_thought_mix: float = 0.25,
    max_thought_tokens: int = 32,
) -> dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    use_bf16 = device.type == "cuda"
    tokenizer = ProtectedByteSubwordTokenizer()

    model, kind = _build_scaled_arm(arm_name, tokenizer.vocab_size, dimension, hirpa_layers, device)
    state_path = Path(init_checkpoint_dir) / "model.safetensors"
    model.load_state_dict(load_file(str(state_path), device=str(device)), strict=True)
    optimizer, rate_multipliers = _build_cms_optimizer(
        model, kind, learning_rate, cms_slow_lr_scale
    )
    anchor_params = capture_slow_core_anchor(model) if anchor_l2_weight > 0.0 else None

    _all_indexed, train_by_role_indexed = _load_decision_groups_with_indices(decision_train_path)
    roles = sorted(train_by_role_indexed.keys())
    train_by_role = {
        role: [[item for _idx, item in group] for group in groups]
        for role, groups in train_by_role_indexed.items()
    }
    stimulus_banks: list[torch.Tensor] = []
    if stimulus_path and (geometry_weight > 0.0 or contrast_weight > 0.0):
        for path_item in stimulus_path.split(","):
            cleaned = path_item.strip()
            if cleaned:
                stimulus_banks.append(load_file(cleaned, device="cpu")["vectors"])

    mojo_rows = _load_split_jsonl(mojo_train_path, tokenizer) if mojo_train_path.exists() else []
    mojo_by_lang: dict[str, list[TokenizedTaskExample]] = defaultdict(list)
    for lang, _axis, example in mojo_rows:
        mojo_by_lang[lang].append(example)
    mojo_langs = sorted(mojo_by_lang.keys())

    decision_count = max(4, int(round(batch_size * decision_fraction)))
    replay_count = max(2, int(round(batch_size * replay_fraction)))
    mojo_count = max(0, batch_size - decision_count - replay_count) if mojo_langs else 0
    if mojo_count == 0:
        replay_count = batch_size - decision_count

    min_length = 256 if use_bf16 else 0
    ood_items = load_decision_jsonl(decision_ood_path)
    quick_ood_items = _select_quick_ood_items(ood_items)
    curve: list[dict[str, object]] = []
    start_time = time.monotonic()

    skip_roles_set = {name.strip() for name in skip_stimulus_roles.split(",") if name.strip()}
    for step_index in range(steps):
        base_rate = _learning_rate_for_step(step_index, steps, learning_rate, "cosine")
        for group, multiplier in zip(optimizer.param_groups, rate_multipliers):
            group["lr"] = base_rate * multiplier

        other_examples = [sample_rc_thought_train_example(rng, tokenizer) for _ in range(replay_count)]
        other_examples.extend(
            _sample_balanced_by_lang(mojo_by_lang, mojo_langs, rng) for _ in range(mojo_count)
        )
        geom_value = 0.0
        contrast_value = 0.0
        if stimulus_banks:
            decision_chunks = _sample_decision_chunks_with_meta(
                train_by_role_indexed,
                roles,
                decision_count,
                max(8, micro_batch_size),
                thought_mix,
                byte_thought_mix,
                tokenizer,
                rng,
            )
            loss_value, geom_value, contrast_value = _train_stimulus_step(
                model,
                optimizer,
                decision_chunks,
                other_examples,
                stimulus_banks,
                geometry_weight,
                contrast_weight,
                skip_roles_set,
                anchor_params,
                anchor_l2_weight,
                device,
                micro_batch_size,
                min_length,
                use_bf16,
            )
        else:
            batch = _sample_decision_batch(
                train_by_role, roles, decision_count, thought_mix, tokenizer, rng
            )
            batch.extend(other_examples)
            loss_value = _train_accum_step(
                model, optimizer, batch, device, micro_batch_size, min_length, use_bf16
            )

        eval_every = 400 if steps >= 1200 else 200
        if (step_index + 1) % eval_every == 0 or (step_index + 1) == steps:
            quick_ood = evaluate_model_on_suite(
                model, tokenizer, quick_ood_items, device=device
            )["overall"]
            curve.append(
                {
                    "step": step_index + 1,
                    "ce": round(loss_value, 4),
                    "geom": round(geom_value, 4),
                    "contrast": round(contrast_value, 4),
                    "quick_acc": quick_ood["accuracy"],
                    "quick_grp": quick_ood["group_consistency"],
                    "quick_brier": quick_ood["brier_score"],
                    "mass": quick_ood["option_mass_mean"],
                }
            )
            print(
                f"[stage3 {arm_name}] step={step_index+1}/{steps} loss={loss_value:.4f} "
                f"geom={geom_value:.4f} ctr={contrast_value:.4f} "
                f"quick_acc={quick_ood['accuracy']} quick_grp={quick_ood['group_consistency']} "
                f"quick_brier={quick_ood['brier_score']} mass={quick_ood['option_mass_mean']} "
                f"elapsed={time.monotonic()-start_time:.1f}s",
                flush=True,
            )

    train_seconds = round(time.monotonic() - start_time, 2)
    ood_sys1 = evaluate_model_on_suite(model, tokenizer, ood_items, device=device)
    ood_sys2 = evaluate_model_on_suite(
        model,
        tokenizer,
        ood_items,
        device=device,
        escalate_threshold=escalate_threshold,
        max_thought_tokens=max_thought_tokens,
    )
    rc_gates = _eval_rc_gates(model, tokenizer, eval_count, seed, device)
    swe_report: dict[str, object] = {}
    if swe_eval_path.exists():
        swe_items = load_decision_jsonl(swe_eval_path)
        swe_report = evaluate_model_on_suite(model, tokenizer, swe_items, device=device)

    result: dict[str, object] = {
        "experiment": "decision_stage3_stimulus_v1" if stimulus_banks else "decision_stage3_v1",
        "arm": arm_name,
        "seed": seed,
        "params": model.parameter_count(),
        "init_checkpoint": str(state_path),
        "stimulus_path": stimulus_path,
        "geometry_weight": geometry_weight,
        "contrast_weight": contrast_weight,
        "steps": steps,
        "train_seconds": train_seconds,
        "thought_mix": thought_mix,
        "escalate_threshold": escalate_threshold,
        "curve": curve,
        "rc_gates": rc_gates,
        "ood_system1": ood_sys1,
        "ood_system2_escalated": ood_sys2,
        "swe_decision_eval": swe_report,
    }
    if checkpoint_dir:
        save_cognitive_checkpoint(
            model, Path(checkpoint_dir) / f"{arm_name}_seed{seed}", metadata=result
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="slot_delta_3to1")
    parser.add_argument("--init-checkpoint-dir", required=True)
    parser.add_argument("--decision-train", type=Path, required=True)
    parser.add_argument("--decision-ood", type=Path, required=True)
    parser.add_argument("--mojo-train", type=Path, default=Path("data/loop/pure_mojo_train.jsonl"))
    parser.add_argument("--swe-eval", type=Path, default=Path("data/decision/swe_decision_test_eval.jsonl"))
    parser.add_argument("--dimension", type=int, default=512)
    parser.add_argument("--hirpa-layers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=4e-4)
    parser.add_argument("--decision-fraction", type=float, default=0.50)
    parser.add_argument("--replay-fraction", type=float, default=0.40)
    parser.add_argument("--thought-mix", type=float, default=0.25)
    parser.add_argument("--escalate-threshold", type=float, default=0.80)
    parser.add_argument("--stimulus-path", default="")
    parser.add_argument("--geometry-weight", type=float, default=0.0)
    parser.add_argument("--contrast-weight", type=float, default=0.0)
    parser.add_argument("--skip-stimulus-roles", default="byte_contract")
    parser.add_argument("--cms-slow-lr-scale", type=float, default=1.0)
    parser.add_argument("--anchor-l2-weight", type=float, default=0.0)
    parser.add_argument("--byte-thought-mix", type=float, default=0.25)
    parser.add_argument("--max-thought-tokens", type=int, default=32)
    parser.add_argument("--eval-count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", default="")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    row = run_stage3(
        arm_name=args.arm,
        init_checkpoint_dir=args.init_checkpoint_dir,
        decision_train_path=args.decision_train,
        decision_ood_path=args.decision_ood,
        mojo_train_path=args.mojo_train,
        swe_eval_path=args.swe_eval,
        dimension=args.dimension,
        hirpa_layers=args.hirpa_layers,
        steps=args.steps,
        batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size,
        learning_rate=args.learning_rate,
        decision_fraction=args.decision_fraction,
        replay_fraction=args.replay_fraction,
        thought_mix=args.thought_mix,
        escalate_threshold=args.escalate_threshold,
        eval_count=args.eval_count,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        device=device,
        stimulus_path=args.stimulus_path,
        geometry_weight=args.geometry_weight,
        contrast_weight=args.contrast_weight,
        skip_stimulus_roles=args.skip_stimulus_roles,
        cms_slow_lr_scale=args.cms_slow_lr_scale,
        anchor_l2_weight=args.anchor_l2_weight,
        byte_thought_mix=args.byte_thought_mix,
        max_thought_tokens=args.max_thought_tokens,
    )
    print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
