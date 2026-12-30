"""Ouro-style variable-depth (1..4) Stage 3 trainer with single-token `<abstain>`.

Starts from a Stage 2 checkpoint (`vocab_size=268`, reusing existing `<abstain>`
ID=266 with zero embedding/lm_head changes) and adds a tiny 1-linear Ouro exit
gate (`513` params) over passes `1..max_passes` (reusing `PassLoRA` for extra
passes):
  - original 6-role decision contrast groups (with optional Dual-Host Gram stimulus)
  - same-format balanced `empty_shelf` contrast groups (2 answerable : 2 `<abstain>`)
  - Stage 1 Relational Carving replay + pure-Mojo multilingual script anchor
  - Ouro stick-breaking deep supervision + entropy regularization (prevents
    exit-gate collapse)

Evaluates:
  - frozen `eval_ood.jsonl` at fixed pass 2, learned weighted exit, and 2-axis loop
  - same-format `empty_shelf_eval_ood.jsonl` (zero format confound) including
    `answerable_acc`, `empty_shelf_abstain_recall`, `false_abstain_rate`,
    `ood_loop_rate`, mean passes, and same-format separation AUROCs
  - `swe_decision_eval` and all 10 `/goal` gates
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from scripts.eval_decision_suite import (
    _option_token_id,
    compute_brier_score,
    compute_ece,
    evaluate_model_on_suite,
    load_decision_jsonl,
)
from scripts.probe_latent_loop import (
    _compute_auroc,
    _entropy_nats,
    _kl_divergence,
    _mean,
    _relative_hidden_delta,
)
from scripts.run_25m_pure_pilot import (
    _build_scaled_arm,
    _load_split_jsonl,
    _pad_batch_min_length,
    _sample_balanced_by_lang,
)
from scripts.run_decision_stage3 import (
    _decision_item_to_example,
    _load_decision_groups_with_indices,
    _select_quick_ood_items,
    compute_contrast_direction_loss,
    compute_relational_geometry_loss,
)
from scripts.run_fortress_showdown import _build_optimizer, _learning_rate_for_step
from scripts.run_loop_pilot import _eval_rc_gates
from src.torch_hirpa.cognitive_core.checkpoint import save_cognitive_checkpoint
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
    infer_kind_ids,
)
from src.torch_hirpa.cognitive_core.layers import GatedDeltaNetLayer
from src.torch_hirpa.cognitive_core.thought_tasks import (
    TokenizedTaskExample,
    sample_rc_thought_train_example,
)


def compute_stick_breaking_probs(lambdas: torch.Tensor) -> torch.Tensor:
    clamped = lambdas.float().clamp(1e-4, 1.0 - 1e-4)
    pass_count = clamped.shape[-1]
    parts: list[torch.Tensor] = []
    survival = torch.ones_like(clamped[..., 0])
    for pass_index in range(pass_count - 1):
        stop_prob = survival * clamped[..., pass_index]
        parts.append(stop_prob)
        survival = survival * (1.0 - clamped[..., pass_index])
    parts.append(survival)
    return torch.stack(parts, dim=-1)


def _run_block_pass(
    model: torch.nn.Module,
    hidden: torch.Tensor,
    lora_index: int,
    write_gate: torch.Tensor,
    source_log_bias: torch.Tensor,
) -> torch.Tensor:
    for block in model.blocks:
        if model.mixer_loop_count == 1:
            if isinstance(block.mixer, GatedDeltaNetLayer):
                hidden = block(
                    hidden,
                    pass_index=lora_index,
                    write_modulation=write_gate,
                )
            else:
                hidden = block(
                    hidden,
                    pass_index=lora_index,
                    source_log_bias=source_log_bias,
                )
        else:
            for _ in range(model.mixer_loop_count):
                normed = block.norm_mixer(hidden)
                if isinstance(block.mixer, GatedDeltaNetLayer):
                    mixed, _state = block.mixer(normed, write_modulation=write_gate)
                else:
                    mixed = block.mixer(normed, source_log_bias=source_log_bias)
                hidden = hidden + (1.0 / float(model.mixer_loop_count)) * (
                    mixed + block.pass_lora_mixer(normed, lora_index)
                )
            normed_ffn = block.norm_ffn(hidden)
            hidden = hidden + block.ffn(normed_ffn) + block.pass_lora_ffn(
                normed_ffn, lora_index
            )
    return hidden


def forward_loop_passes(
    model: torch.nn.Module,
    exit_gate: nn.Linear,
    token_ids: torch.Tensor,
    max_passes: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    kind_ids = infer_kind_ids(token_ids)
    doors = model.compute_role_doors(kind_ids)
    hidden = model.embedding(token_ids)
    write_gate = doors["write_gate"]
    source_log_bias = doors["source_log_bias"]
    trained_passes = model.config.repeat_passes
    cap = model.config.final_logit_softcap

    pass_hiddens: list[torch.Tensor] = []
    pass_logits: list[torch.Tensor] = []
    exit_lambdas: list[torch.Tensor] = []
    for pass_index in range(max_passes):
        lora_index = min(pass_index, trained_passes - 1)
        hidden = _run_block_pass(model, hidden, lora_index, write_gate, source_log_bias)
        normed = model.final_norm(hidden)
        raw_logits = (
            normed @ model.embedding.weight.T
            if model.lm_head is None
            else model.lm_head(normed)
        )
        capped = cap * torch.tanh(raw_logits / cap) if cap > 0.0 else raw_logits
        gate_input = normed.to(exit_gate.weight.dtype)
        exit_lambdas.append(torch.sigmoid(exit_gate(gate_input)).squeeze(-1))
        pass_hiddens.append(normed)
        pass_logits.append(capped)
    exit_probs = compute_stick_breaking_probs(torch.stack(exit_lambdas, dim=-1))
    return pass_hiddens, pass_logits, exit_probs


def split_thought_and_answer_masks(
    target_ids: torch.Tensor,
    loss_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    answer_marker = (target_ids == RoleTokenIDs.ANSWER) & loss_mask
    has_marker = answer_marker.any(dim=1, keepdim=True)
    positions = torch.arange(target_ids.shape[1], device=target_ids.device).unsqueeze(0)
    last_marker_position = torch.where(
        answer_marker, positions, torch.full_like(positions, -1)
    ).max(dim=1, keepdim=True).values
    is_after_marker = positions > last_marker_position
    candidate_answer = loss_mask & is_after_marker
    has_answer_after = candidate_answer.any(dim=1, keepdim=True)
    use_split = has_marker & has_answer_after
    answer_mask = torch.where(use_split, candidate_answer, loss_mask)
    thought_mask = torch.where(use_split, loss_mask & ~is_after_marker, torch.zeros_like(loss_mask))
    return answer_mask, thought_mask


def compute_ouro_example_loss(
    pass_logits: list[torch.Tensor],
    exit_probs: torch.Tensor,
    target_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    entropy_weight: float,
    ponder_cost_weight: float = 0.0,
    thought_loss_weight: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pass_count = len(pass_logits)
    if thought_loss_weight is not None:
        answer_mask, thought_mask = split_thought_and_answer_masks(target_ids, loss_mask)
        answer_mask_float = answer_mask.float()
        thought_mask_float = thought_mask.float()
        answer_counts = answer_mask_float.sum(dim=1).clamp_min(1.0)
        thought_counts = thought_mask_float.sum(dim=1)
        has_thought = (thought_counts > 0.0).float()
        thought_denom = thought_counts.clamp_min(1.0)
        per_pass_ce: list[torch.Tensor] = []
        for logits in pass_logits:
            per_token = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                target_ids.reshape(-1),
                reduction="none",
            ).view_as(target_ids)
            answer_ce = (per_token * answer_mask_float).sum(dim=1) / answer_counts
            thought_ce = ((per_token * thought_mask_float).sum(dim=1) / thought_denom) * has_thought
            per_pass_ce.append(answer_ce + thought_loss_weight * thought_ce)
        gate_mask_float = answer_mask_float
        gate_counts = answer_counts
    else:
        mask_float = loss_mask.float()
        token_counts = mask_float.sum(dim=1).clamp_min(1.0)
        per_pass_ce = []
        for logits in pass_logits:
            per_token = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                target_ids.reshape(-1),
                reduction="none",
            ).view_as(target_ids)
            per_pass_ce.append((per_token * mask_float).sum(dim=1) / token_counts)
        gate_mask_float = mask_float
        gate_counts = token_counts
    stacked_ce = torch.stack(per_pass_ce, dim=-1)
    q_mean = (exit_probs * gate_mask_float.unsqueeze(-1)).sum(dim=1) / gate_counts.unsqueeze(-1)
    q_safe = q_mean.clamp_min(1e-6)
    blended_weights = 0.5 * q_safe + (0.5 / float(pass_count))
    task_loss = (blended_weights * stacked_ce).sum(dim=-1).mean()
    entropy = -(q_safe * q_safe.log()).sum(dim=-1).mean()
    total_loss = task_loss - entropy_weight * entropy
    if ponder_cost_weight > 0.0:
        extra_pass_indices = torch.arange(
            pass_count, dtype=q_safe.dtype, device=q_safe.device
        )
        expected_extra_passes = (q_safe * extra_pass_indices).sum(dim=-1).mean()
        total_loss = total_loss + ponder_cost_weight * expected_extra_passes
    return total_loss, task_loss.detach(), entropy.detach()


def _sample_group_chunks(
    by_role_indexed: dict[str, list[list[tuple[int, dict[str, object]]]]],
    roles: list[str],
    target_count: int,
    chunk_limit: int,
    thought_mix: float,
    tokenizer: ProtectedByteSubwordTokenizer,
    rng: random.Random,
    byte_thought_mix: float | None = None,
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
            active_mix = (
                byte_thought_mix
                if (byte_thought_mix is not None and item_role == "byte_contract")
                else thought_mix
            )
            use_thought = rng.random() < active_mix
            example = _decision_item_to_example(item, tokenizer, use_thought)
            current.append((row_index, str(item["group_id"]), item_role, example))
            total += 1
    if current:
        chunks.append(current)
    return chunks


def _train_step(
    model: torch.nn.Module,
    exit_gate: nn.Linear,
    optimizer: torch.optim.Optimizer,
    decision_chunks: list[list[tuple[int, str, str, TokenizedTaskExample]]],
    empty_chunks: list[list[tuple[int, str, str, TokenizedTaskExample]]],
    other_examples: list[TokenizedTaskExample],
    stimulus_banks: list[torch.Tensor],
    geometry_weight: float,
    contrast_weight: float,
    skip_roles_set: set[str],
    max_passes: int,
    entropy_weight: float,
    empty_weight: float,
    other_weight: float,
    device: torch.device,
    micro_batch_size: int,
    min_length: int,
    use_bf16: bool,
) -> tuple[float, float, float, float, float]:
    optimizer.zero_grad(set_to_none=True)
    decision_total = max(1, sum(len(chunk) for chunk in decision_chunks))
    empty_total = max(1, sum(len(chunk) for chunk in empty_chunks))
    other_total = max(1, len(other_examples))
    task_ce_accum = 0.0
    empty_ce_accum = 0.0
    entropy_accum = 0.0
    geom_accum = 0.0
    contrast_accum = 0.0

    for chunk in decision_chunks:
        examples = [entry[3] for entry in chunk]
        input_ids, target_ids, loss_mask = _pad_batch_min_length(examples, device, min_length)
        scale = len(chunk) / decision_total
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            pass_hiddens, pass_logits, exit_probs = forward_loop_passes(
                model, exit_gate, input_ids, max_passes
            )
            loss, task_ce, entropy = compute_ouro_example_loss(
                pass_logits, exit_probs, target_ids, loss_mask, entropy_weight
            )
            task_ce_accum += float(task_ce.item()) * scale
            entropy_accum += float(entropy.item()) * scale

            stim_indices = [
                pos
                for pos, (_row_idx, _gid, role, _ex) in enumerate(chunk)
                if role not in skip_roles_set
            ]
            if stimulus_banks and stim_indices and (geometry_weight > 0.0 or contrast_weight > 0.0):
                row_tensor = torch.tensor(
                    [chunk[pos][0] for pos in stim_indices], dtype=torch.long
                )
                hidden_rows: list[torch.Tensor] = []
                for pos in stim_indices:
                    answer_pos = max(0, len(chunk[pos][3].prompt_ids) - 1)
                    weights = exit_probs[pos, answer_pos].detach()
                    stacked = torch.stack(
                        [h[pos, answer_pos].float() for h in pass_hiddens], dim=0
                    )
                    hidden_rows.append((weights.unsqueeze(-1) * stacked).sum(dim=0))
                hirpa_vec = torch.stack(hidden_rows, dim=0)
                bank_slices = [bank[row_tensor].to(device) for bank in stimulus_banks]
                if geometry_weight > 0.0:
                    geom_loss = compute_relational_geometry_loss(hirpa_vec, bank_slices)
                    loss = loss + geometry_weight * geom_loss
                    geom_accum += float(geom_loss.detach().item()) * scale
                if contrast_weight > 0.0:
                    group_ids = [chunk[pos][1] for pos in stim_indices]
                    ctr_loss = compute_contrast_direction_loss(
                        hirpa_vec, bank_slices, group_ids
                    )
                    loss = loss + contrast_weight * ctr_loss
                    contrast_accum += float(ctr_loss.detach().item()) * scale
        (loss * scale).backward()

    for chunk in empty_chunks:
        examples = [entry[3] for entry in chunk]
        input_ids, target_ids, loss_mask = _pad_batch_min_length(examples, device, min_length)
        scale = len(chunk) / empty_total
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _hiddens, pass_logits, exit_probs = forward_loop_passes(
                model, exit_gate, input_ids, max_passes
            )
            loss, task_ce, entropy = compute_ouro_example_loss(
                pass_logits, exit_probs, target_ids, loss_mask, entropy_weight
            )
            empty_ce_accum += float(task_ce.item()) * scale
            entropy_accum += 0.5 * float(entropy.item()) * scale
        (loss * scale * empty_weight).backward()

    for start in range(0, len(other_examples), micro_batch_size):
        slice_examples = other_examples[start : start + micro_batch_size]
        input_ids, target_ids, loss_mask = _pad_batch_min_length(
            slice_examples, device, min_length
        )
        scale = len(slice_examples) / other_total
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(input_ids).float()
            per_token = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                target_ids.reshape(-1),
                reduction="none",
            ).view_as(target_ids)
            mask_float = loss_mask.float()
            ce_loss = (per_token * mask_float).sum() / mask_float.sum().clamp_min(1.0)
        (ce_loss * scale * other_weight).backward()

    all_params = list(model.parameters()) + list(exit_gate.parameters())
    torch.nn.utils.clip_grad_norm_(all_params, 1.0)
    optimizer.step()
    return task_ce_accum, empty_ce_accum, entropy_accum, geom_accum, contrast_accum


def _summarize_two_axis_curve(
    trajectories: list[dict[str, object]],
    answer_threshold: float,
    abstain_threshold: float,
    progress_epsilon: float,
) -> dict[str, object]:
    answerable_flags: list[int] = []
    empty_caught_flags: list[int] = []
    false_abstain_flags: list[int] = []
    ood_loop_flags: list[int] = []
    answered_correct: list[int] = []
    answered_passes: list[float] = []
    empty_passes: list[float] = []

    for row in trajectories:
        is_empty = bool(row["is_empty"])
        target_index = int(row["target_index"])
        steps: list[dict[str, float | int]] = list(row["steps"])
        max_passes = len(steps)
        decided_action = ""
        decided_pred = -1
        decided_pass = max_passes

        for step_index, step in enumerate(steps):
            abstain_prob = float(step["abstain_prob"])
            confidence = float(step["confidence"])
            best_answer_index = int(step["best_answer_index"])
            opt_kl = float(step["opt_kl"])
            if abstain_prob >= abstain_threshold:
                decided_action = "abstain"
                decided_pass = step_index + 1
                break
            if confidence >= answer_threshold:
                decided_action = "answer"
                decided_pred = best_answer_index
                decided_pass = step_index + 1
                break
            if step_index >= 1 and progress_epsilon > 0.0 and opt_kl < progress_epsilon:
                decided_action = "abstain_stalled"
                decided_pass = step_index + 1
                break
            if step_index == max_passes - 1:
                decided_action = "loop_limit"
                decided_pred = best_answer_index
                decided_pass = max_passes

        if is_empty:
            empty_passes.append(float(decided_pass))
            empty_caught_flags.append(1 if decided_action.startswith("abstain") else 0)
            ood_loop_flags.append(1 if decided_action == "loop_limit" else 0)
        else:
            answered_passes.append(float(decided_pass))
            answerable_flags.append(
                1 if (decided_action == "answer" and decided_pred == target_index) else 0
            )
            false_abstain_flags.append(1 if decided_action.startswith("abstain") else 0)
            if decided_action == "answer":
                answered_correct.append(1 if decided_pred == target_index else 0)

    answer_coverage = len(answered_correct) / max(1, len(answerable_flags))
    empty_recall = _mean([float(x) for x in empty_caught_flags])
    answerable_acc = _mean([float(x) for x in answerable_flags])
    return {
        "answer_threshold": answer_threshold,
        "abstain_threshold": abstain_threshold,
        "progress_epsilon": progress_epsilon,
        "answer_coverage": round(answer_coverage, 4),
        "selective_acc": round(_mean([float(x) for x in answered_correct]), 4),
        "answerable_end_to_end_acc": round(answerable_acc, 4),
        "false_abstain_rate": round(_mean([float(x) for x in false_abstain_flags]), 4),
        "empty_shelf_abstain_recall": round(empty_recall, 4),
        "ood_loop_rate": round(_mean([float(x) for x in ood_loop_flags]), 4),
        "mean_passes_answerable": round(_mean(answered_passes), 3),
        "mean_passes_empty_shelf": round(_mean(empty_passes), 3),
        "balanced_score": round(0.5 * (answerable_acc + empty_recall), 4)
        if empty_caught_flags
        else round(answerable_acc, 4),
    }


def evaluate_loop_suite(
    model: torch.nn.Module,
    exit_gate: nn.Linear,
    tokenizer: ProtectedByteSubwordTokenizer,
    items: list[dict[str, object]],
    max_passes: int,
    device: torch.device,
    answer_threshold: float = 0.65,
    abstain_threshold: float = 0.65,
    progress_epsilon: float = 0.02,
) -> dict[str, object]:
    model.eval()
    exit_gate.eval()
    abstain_id = RoleTokenIDs.ABSTAIN

    pass_correct: list[list[int]] = [[] for _ in range(max_passes)]
    pass_probs: list[list[list[float]]] = [[] for _ in range(max_passes)]
    pass_targets: list[int] = []
    pass_confs: list[list[float]] = [[] for _ in range(max_passes)]
    exit_hist = [0 for _ in range(max_passes)]

    trajectories: list[dict[str, object]] = []
    auroc_labels: list[int] = []
    auroc_abstain_prob: list[float] = []
    auroc_full_entropy: list[float] = []
    auroc_hidden_delta: list[float] = []
    group_correct_pass2: dict[str, list[int]] = defaultdict(list)

    amp_dtype = (
        torch.bfloat16
        if (
            device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] >= 8
            and torch.cuda.is_bf16_supported()
        )
        else torch.float16
    )
    with torch.no_grad():
        for item in items:
            options = [str(opt) for opt in list(item["options"])]
            option_ids = [_option_token_id(tokenizer, opt) for opt in options]
            label = str(item["label"])
            target_index = options.index(label)
            is_empty = label == "<abstain>"
            prompt_ids = list(tokenizer.encode(str(item["prompt"])))
            token_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                pass_hiddens, pass_logits, exit_probs = forward_loop_passes(
                    model, exit_gate, token_ids, max_passes
                )
            pass_targets.append(target_index)
            q_vec = exit_probs[0, -1].float().tolist()
            best_q_pass = max(range(max_passes), key=lambda idx: q_vec[idx])
            exit_hist[best_q_pass] += 1

            prev_opt_probs: torch.Tensor | None = None
            abstain_prob_last = 0.0
            full_entropy_last = 0.0
            hidden_delta_p2 = 0.0
            step_rows: list[dict[str, float | int]] = []

            for pass_index in range(max_passes):
                logits_last = pass_logits[pass_index][0, -1].float()
                full_probs = F.softmax(logits_last, dim=-1)
                opt_probs = F.softmax(logits_last[option_ids], dim=-1)
                pred_index = int(opt_probs.argmax().item())
                is_right = int(pred_index == target_index)
                pass_correct[pass_index].append(is_right)
                pass_probs[pass_index].append(opt_probs.tolist())
                pass_confs[pass_index].append(float(opt_probs.max().item()))
                if pass_index == min(1, max_passes - 1):
                    group_correct_pass2[str(item["group_id"])].append(is_right)
                    if pass_index > 0:
                        hidden_delta_p2 = _relative_hidden_delta(
                            pass_hiddens[pass_index][0, -1].float(),
                            pass_hiddens[pass_index - 1][0, -1].float(),
                        )

                if "<abstain>" in options:
                    abstain_prob = float(opt_probs[options.index("<abstain>")].item())
                    non_abstain_indices = [
                        idx for idx, opt in enumerate(options) if opt != "<abstain>"
                    ]
                    non_abstain_probs = opt_probs[non_abstain_indices]
                    confidence = float(non_abstain_probs.max().item())
                    best_answer_index = non_abstain_indices[int(non_abstain_probs.argmax().item())]
                else:
                    abstain_prob = float(full_probs[abstain_id].item())
                    confidence = float(opt_probs.max().item())
                    best_answer_index = pred_index

                opt_kl = (
                    _kl_divergence(opt_probs, prev_opt_probs)
                    if prev_opt_probs is not None
                    else 1.0
                )
                prev_opt_probs = opt_probs
                abstain_prob_last = abstain_prob
                full_entropy_last = _entropy_nats(full_probs)
                step_rows.append(
                    {
                        "abstain_prob": abstain_prob,
                        "confidence": confidence,
                        "best_answer_index": best_answer_index,
                        "opt_kl": opt_kl,
                    }
                )

            trajectories.append(
                {
                    "is_empty": is_empty,
                    "target_index": target_index,
                    "steps": step_rows,
                }
            )
            auroc_labels.append(1 if is_empty else 0)
            auroc_abstain_prob.append(abstain_prob_last)
            auroc_full_entropy.append(full_entropy_last)
            auroc_hidden_delta.append(hidden_delta_p2)

    consistent_groups = sum(
        1 for flags in group_correct_pass2.values() if all(flag == 1 for flag in flags)
    )
    pass_metrics = [
        {
            "pass": idx + 1,
            "accuracy": round(_mean([float(x) for x in pass_correct[idx]]), 4),
            "brier": round(compute_brier_score(pass_probs[idx], pass_targets), 4),
            "ece_10bin": round(compute_ece(pass_confs[idx], pass_correct[idx]), 4),
        }
        for idx in range(max_passes)
    ]
    total_items = max(1, len(items))
    has_empty = any(y == 1 for y in auroc_labels)
    pos_abs = [s for s, y in zip(auroc_abstain_prob, auroc_labels) if y == 1]
    neg_abs = [s for s, y in zip(auroc_abstain_prob, auroc_labels) if y == 0]
    pos_ent = [s for s, y in zip(auroc_full_entropy, auroc_labels) if y == 1]
    neg_ent = [s for s, y in zip(auroc_full_entropy, auroc_labels) if y == 0]
    pos_hd = [s for s, y in zip(auroc_hidden_delta, auroc_labels) if y == 1]
    neg_hd = [s for s, y in zip(auroc_hidden_delta, auroc_labels) if y == 0]

    sweep = [
        _summarize_two_axis_curve(trajectories, ans_t, abs_t, eps)
        for ans_t, abs_t, eps in (
            (0.55, 0.55, 0.0),
            (0.60, 0.65, 0.0),
            (0.65, 0.65, 0.02),
            (0.70, 0.75, 0.0),
            (0.75, 0.80, 0.02),
        )
    ]

    return {
        "item_count": len(items),
        "pass2_group_consistency": round(
            consistent_groups / max(1, len(group_correct_pass2)), 4
        ),
        "passes": pass_metrics,
        "exit_argmax_hist": [round(count / total_items, 4) for count in exit_hist],
        "two_axis": _summarize_two_axis_curve(
            trajectories, answer_threshold, abstain_threshold, progress_epsilon
        ),
        "threshold_sweep": sweep,
        "same_format_auroc": {
            "abstain_prob": round(_compute_auroc(pos_abs, neg_abs), 4),
            "full_entropy": round(_compute_auroc(pos_ent, neg_ent), 4),
            "hidden_delta_pass2": round(_compute_auroc(pos_hd, neg_hd), 4),
        }
        if has_empty
        else {},
    }


def run_loop_abstain_stage3(
    arm_name: str,
    init_checkpoint_dir: str,
    decision_train_path: Path,
    decision_ood_path: Path,
    empty_train_path: Path,
    empty_ood_path: Path,
    mojo_train_path: Path,
    swe_eval_path: Path,
    dimension: int,
    hirpa_layers: int,
    steps: int,
    batch_size: int,
    micro_batch_size: int,
    learning_rate: float,
    max_passes: int,
    entropy_weight: float,
    empty_weight: float,
    other_weight: float,
    thought_mix: float,
    byte_thought_mix: float,
    max_thought_tokens: int,
    stimulus_path: str,
    geometry_weight: float,
    contrast_weight: float,
    skip_stimulus_roles: str,
    eval_count: int,
    seed: int,
    checkpoint_dir: str,
    device: torch.device,
) -> dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    use_bf16 = device.type == "cuda"
    tokenizer = ProtectedByteSubwordTokenizer()

    model, kind = _build_scaled_arm(arm_name, tokenizer.vocab_size, dimension, hirpa_layers, device)
    state_path = Path(init_checkpoint_dir) / "model.safetensors"
    model.load_state_dict(load_file(str(state_path), device=str(device)), strict=True)
    exit_gate = nn.Linear(dimension, 1).to(device)
    nn.init.zeros_(exit_gate.weight)
    nn.init.constant_(exit_gate.bias, -1.1)

    optimizer, rate_multipliers = _build_optimizer(model, kind, learning_rate)
    optimizer.add_param_group(
        {"params": list(exit_gate.parameters()), "lr": learning_rate, "weight_decay": 0.0}
    )
    rate_multipliers = list(rate_multipliers) + [1.0]

    _all_dec, decision_by_role = _load_decision_groups_with_indices(decision_train_path)
    decision_roles = sorted(decision_by_role.keys())
    _all_emp, empty_by_role = _load_decision_groups_with_indices(empty_train_path)
    empty_roles = sorted(empty_by_role.keys())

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

    decision_count = 14 if batch_size >= 32 else max(4, batch_size // 2)
    empty_count = 4 if batch_size >= 32 else max(4, batch_size // 4)
    replay_count = max(2, batch_size - decision_count - empty_count - (2 if mojo_langs else 0))
    mojo_count = max(0, batch_size - decision_count - empty_count - replay_count)

    min_length = 256 if use_bf16 else 0
    ood_items = load_decision_jsonl(decision_ood_path)
    quick_ood_items = _select_quick_ood_items(ood_items)
    empty_ood_items = load_decision_jsonl(empty_ood_path)
    skip_roles_set = {name.strip() for name in skip_stimulus_roles.split(",") if name.strip()}

    curve: list[dict[str, object]] = []
    start_time = time.monotonic()

    for step_index in range(steps):
        base_rate = _learning_rate_for_step(step_index, steps, learning_rate, "cosine")
        for group, multiplier in zip(optimizer.param_groups, rate_multipliers):
            group["lr"] = base_rate * multiplier

        decision_chunks = _sample_group_chunks(
            decision_by_role,
            decision_roles,
            decision_count,
            max(4, micro_batch_size),
            thought_mix,
            tokenizer,
            rng,
            byte_thought_mix=byte_thought_mix,
        )
        empty_chunks = _sample_group_chunks(
            empty_by_role,
            empty_roles,
            empty_count,
            max(4, micro_batch_size),
            thought_mix,
            tokenizer,
            rng,
        )
        other_examples = [
            sample_rc_thought_train_example(rng, tokenizer) for _ in range(replay_count)
        ]
        other_examples.extend(
            _sample_balanced_by_lang(mojo_by_lang, mojo_langs, rng) for _ in range(mojo_count)
        )
        dec_ce, emp_ce, ent_val, geom_val, ctr_val = _train_step(
            model,
            exit_gate,
            optimizer,
            decision_chunks,
            empty_chunks,
            other_examples,
            stimulus_banks,
            geometry_weight,
            contrast_weight,
            skip_roles_set,
            max_passes,
            entropy_weight,
            empty_weight,
            other_weight,
            device,
            micro_batch_size,
            min_length,
            use_bf16,
        )
        if (step_index + 1) % 200 == 0 or (step_index + 1) == steps:
            quick_ood = evaluate_model_on_suite(model, tokenizer, quick_ood_items, device=device)[
                "overall"
            ]
            curve.append(
                {
                    "step": step_index + 1,
                    "dec_ce": round(dec_ce, 4),
                    "empty_ce": round(emp_ce, 4),
                    "exit_ent": round(ent_val, 4),
                    "geom": round(geom_val, 4),
                    "ctr": round(ctr_val, 4),
                    "quick_acc": quick_ood["accuracy"],
                    "quick_grp": quick_ood["group_consistency"],
                    "quick_brier": quick_ood["brier_score"],
                }
            )
            print(
                f"[loop-abstain] step={step_index+1}/{steps} dec={dec_ce:.4f} emp={emp_ce:.4f} "
                f"H_exit={ent_val:.3f} geom={geom_val:.4f} ctr={ctr_val:.4f} "
                f"quick_acc={quick_ood['accuracy']} quick_grp={quick_ood['group_consistency']} "
                f"elapsed={time.monotonic()-start_time:.1f}s",
                flush=True,
            )

    train_seconds = round(time.monotonic() - start_time, 2)
    ood_sys1 = evaluate_model_on_suite(model, tokenizer, ood_items, device=device)
    byte_items = [item for item in ood_items if str(item["role"]) == "byte_contract"]
    ood_byte_thought = (
        evaluate_model_on_suite(
            model,
            tokenizer,
            byte_items,
            device=device,
            escalate_threshold=1.01,
            max_thought_tokens=max_thought_tokens,
        )
        if byte_items
        else {}
    )
    ood_loop = evaluate_loop_suite(model, exit_gate, tokenizer, ood_items, max_passes, device)
    empty_loop = evaluate_loop_suite(
        model, exit_gate, tokenizer, empty_ood_items, max_passes, device
    )
    rc_gates = _eval_rc_gates(model, tokenizer, eval_count, seed, device)
    swe_report: dict[str, object] = {}
    if swe_eval_path.exists():
        swe_report = evaluate_model_on_suite(
            model, tokenizer, load_decision_jsonl(swe_eval_path), device=device
        )

    result: dict[str, object] = {
        "experiment": "loop_abstain_stage3_v1",
        "arm": arm_name,
        "seed": seed,
        "params": model.parameter_count(),
        "exit_gate_params": sum(p.numel() for p in exit_gate.parameters()),
        "init_checkpoint": str(state_path),
        "stimulus_path": stimulus_path,
        "max_passes": max_passes,
        "entropy_weight": entropy_weight,
        "empty_weight": empty_weight,
        "byte_thought_mix": byte_thought_mix,
        "max_thought_tokens": max_thought_tokens,
        "steps": steps,
        "train_seconds": train_seconds,
        "curve": curve,
        "ood_system1_pass2": ood_sys1,
        "ood_byte_thought": ood_byte_thought,
        "ood_loop_eval": ood_loop,
        "empty_shelf_ood_loop": empty_loop,
        "rc_gates": rc_gates,
        "swe_decision_eval": swe_report,
    }
    if checkpoint_dir:
        out_dir = Path(checkpoint_dir) / f"{arm_name}_seed{seed}"
        save_cognitive_checkpoint(model, out_dir, metadata=result)
        save_file({"weight": exit_gate.weight.detach().cpu(), "bias": exit_gate.bias.detach().cpu()}, str(out_dir / "exit_gate.safetensors"))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="slot_delta_3to1")
    parser.add_argument("--init-checkpoint-dir", required=True)
    parser.add_argument("--decision-train", type=Path, required=True)
    parser.add_argument("--decision-ood", type=Path, required=True)
    parser.add_argument("--empty-train", type=Path, required=True)
    parser.add_argument("--empty-ood", type=Path, required=True)
    parser.add_argument("--mojo-train", type=Path, default=Path("data/loop/pure_mojo_train.jsonl"))
    parser.add_argument("--swe-eval", type=Path, default=Path("data/decision/swe_decision_test_eval.jsonl"))
    parser.add_argument("--dimension", type=int, default=512)
    parser.add_argument("--hirpa-layers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=4e-4)
    parser.add_argument("--max-passes", type=int, default=4)
    parser.add_argument("--entropy-weight", type=float, default=0.05)
    parser.add_argument("--empty-weight", type=float, default=0.7)
    parser.add_argument("--other-weight", type=float, default=0.6)
    parser.add_argument("--thought-mix", type=float, default=0.25)
    parser.add_argument("--byte-thought-mix", type=float, default=0.25)
    parser.add_argument("--max-thought-tokens", type=int, default=96)
    parser.add_argument("--stimulus-path", default="")
    parser.add_argument("--geometry-weight", type=float, default=0.5)
    parser.add_argument("--contrast-weight", type=float, default=0.5)
    parser.add_argument("--skip-stimulus-roles", default="byte_contract")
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
    row = run_loop_abstain_stage3(
        arm_name=args.arm,
        init_checkpoint_dir=args.init_checkpoint_dir,
        decision_train_path=args.decision_train,
        decision_ood_path=args.decision_ood,
        empty_train_path=args.empty_train,
        empty_ood_path=args.empty_ood,
        mojo_train_path=args.mojo_train,
        swe_eval_path=args.swe_eval,
        dimension=args.dimension,
        hirpa_layers=args.hirpa_layers,
        steps=args.steps,
        batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size,
        learning_rate=args.learning_rate,
        max_passes=args.max_passes,
        entropy_weight=args.entropy_weight,
        empty_weight=args.empty_weight,
        other_weight=args.other_weight,
        thought_mix=args.thought_mix,
        byte_thought_mix=args.byte_thought_mix,
        max_thought_tokens=args.max_thought_tokens,
        stimulus_path=args.stimulus_path,
        geometry_weight=args.geometry_weight,
        contrast_weight=args.contrast_weight,
        skip_stimulus_roles=args.skip_stimulus_roles,
        eval_count=args.eval_count,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        device=device,
    )
    print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
