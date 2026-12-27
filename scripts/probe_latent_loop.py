"""Read-only probe of per-pass latent trajectories (C_t, H_t, Delta_t) on HIRPA.

Inspects a trained `ZeroTrustDualDoorHIRPA` checkpoint across repeated passes
(`1..max_passes`) without updating weights:
  - verifies exact parity at the trained pass count (`repeat_passes`)
  - measures accuracy, group consistency, Brier, ECE, confidence, entropy,
    hidden-state drift, KL divergence, and flip outcomes between passes
  - compares answerable `eval_ood` items against unanswerable
    `EVAL_TRIVIA_ABSTENTION_QUESTIONS` using full-vocabulary uncertainty and
    inter-pass progress signals (AUROC)
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from scripts.eval_decision_suite import (
    _option_token_id,
    compute_brier_score,
    compute_ece,
    load_decision_jsonl,
)
from scripts.run_25m_pure_pilot import _build_scaled_arm
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    infer_kind_ids,
)
from src.torch_hirpa.cognitive_core.layers import GatedDeltaNetLayer
from src.torch_hirpa.cognitive_core.relational_tasks import EVAL_TRIVIA_ABSTENTION_QUESTIONS
from src.torch_hirpa.cognitive_core.thought_tasks import wrap_abstention_example


def _forward_pass_snapshots(
    model: torch.nn.Module,
    prompt_ids: list[int],
    max_passes: int,
    device: torch.device,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    token_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    kind_ids = infer_kind_ids(token_ids)
    doors = model.compute_role_doors(kind_ids)
    hidden = model.embedding(token_ids)
    write_gate = doors["write_gate"]
    source_log_bias = doors["source_log_bias"]
    trained_passes = model.config.repeat_passes

    hiddens: list[torch.Tensor] = []
    logits_list: list[torch.Tensor] = []
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for pass_index in range(max_passes):
                lora_index = min(pass_index, trained_passes - 1)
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
                                mixed, _state = block.mixer(
                                    normed, write_modulation=write_gate
                                )
                            else:
                                mixed = block.mixer(
                                    normed, source_log_bias=source_log_bias
                                )
                            hidden = hidden + (1.0 / float(model.mixer_loop_count)) * (
                                mixed + block.pass_lora_mixer(normed, lora_index)
                            )
                        normed_ffn = block.norm_ffn(hidden)
                        hidden = hidden + block.ffn(normed_ffn) + block.pass_lora_ffn(
                            normed_ffn, lora_index
                        )
                normed_last = model.final_norm(hidden)[0, -1]
                raw_logits = (
                    normed_last @ model.embedding.weight.T
                    if model.lm_head is None
                    else model.lm_head(normed_last)
                )
                cap = model.config.final_logit_softcap
                capped = cap * torch.tanh(raw_logits / cap) if cap > 0.0 else raw_logits
                hiddens.append(normed_last.float())
                logits_list.append(capped.float())
    return hiddens, logits_list


def _entropy_nats(probabilities: torch.Tensor) -> float:
    safe = probabilities.clamp_min(1e-12)
    return float(-(safe * safe.log()).sum().item())


def _kl_divergence(current: torch.Tensor, previous: torch.Tensor) -> float:
    safe_current = current.clamp_min(1e-12)
    safe_previous = previous.clamp_min(1e-12)
    return float((safe_current * (safe_current.log() - safe_previous.log())).sum().item())


def _relative_hidden_delta(current: torch.Tensor, previous: torch.Tensor) -> float:
    diff_norm = float((current - previous).norm().item())
    prev_norm = float(previous.norm().clamp_min(1e-6).item())
    return diff_norm / prev_norm


def _compute_auroc(positive_scores: list[float], negative_scores: list[float]) -> float:
    if not positive_scores or not negative_scores:
        return 0.5
    wins = 0.0
    total = len(positive_scores) * len(negative_scores)
    for pos in positive_scores:
        for neg in negative_scores:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / total


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _collect_decision_trajectories(
    model: torch.nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    items: list[dict[str, object]],
    max_passes: int,
    device: torch.device,
) -> tuple[list[dict[str, object]], float]:
    trained_passes = model.config.repeat_passes
    records: list[dict[str, object]] = []
    max_parity_diff = 0.0
    for item in items:
        options = [str(opt) for opt in list(item["options"])]
        option_ids = [_option_token_id(tokenizer, opt) for opt in options]
        label = str(item["label"])
        target_index = options.index(label)
        prompt_ids = list(tokenizer.encode(str(item["prompt"])))

        hiddens, logits_list = _forward_pass_snapshots(model, prompt_ids, max_passes, device)
        if trained_passes <= max_passes:
            with torch.no_grad():
                tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    ref_logits = model(tensor)[0, -1].float()
            diff = float((logits_list[trained_passes - 1] - ref_logits).abs().max().item())
            max_parity_diff = max(max_parity_diff, diff)

        pass_rows: list[dict[str, object]] = []
        prev_opt_probs: torch.Tensor | None = None
        prev_full_probs: torch.Tensor | None = None
        for pass_index in range(max_passes):
            full_probs = F.softmax(logits_list[pass_index], dim=-1)
            opt_probs = F.softmax(logits_list[pass_index][option_ids], dim=-1)
            predicted = int(opt_probs.argmax().item())
            confidence = float(opt_probs.max().item())
            entropy = _entropy_nats(opt_probs)
            row: dict[str, object] = {
                "probs": opt_probs.tolist(),
                "predicted": predicted,
                "correct": int(predicted == target_index),
                "confidence": confidence,
                "entropy": entropy,
                "option_mass": float(full_probs[option_ids].sum().item()),
                "full_max_prob": float(full_probs.max().item()),
                "full_entropy": _entropy_nats(full_probs),
                "abstain_prob": (
                    float(opt_probs[options.index("<abstain>")].item())
                    if "<abstain>" in options
                    else 0.0
                ),
                "non_abstain_correct": (
                    int(
                        options[
                            max(
                                (idx for idx, opt in enumerate(options) if opt != "<abstain>"),
                                key=lambda idx: float(opt_probs[idx].item()),
                            )
                        ]
                        == label
                    )
                    if "<abstain>" in options and label != "<abstain>"
                    else 0
                ),
                "opt_kl_prev": (
                    _kl_divergence(opt_probs, prev_opt_probs)
                    if prev_opt_probs is not None
                    else 0.0
                ),
                "full_kl_prev": (
                    _kl_divergence(full_probs, prev_full_probs)
                    if prev_full_probs is not None
                    else 0.0
                ),
                "hidden_delta": (
                    _relative_hidden_delta(hiddens[pass_index], hiddens[pass_index - 1])
                    if pass_index > 0
                    else 0.0
                ),
            }
            pass_rows.append(row)
            prev_opt_probs = opt_probs
            prev_full_probs = full_probs

        records.append(
            {
                "group_id": str(item["group_id"]),
                "role": str(item["role"]),
                "lang": str(item["lang"]),
                "target_index": target_index,
                "has_abstain_option": "<abstain>" in options,
                "is_abstain_target": label == "<abstain>",
                "passes": pass_rows,
            }
        )
    return records, max_parity_diff


def _collect_abstention_trajectories(
    model: torch.nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    max_passes: int,
    seed: int,
    device: torch.device,
) -> list[list[dict[str, float]]]:
    rng = random.Random(seed + 8000)
    unknown_first_token = tokenizer.encode("UNKNOWN")[0]
    trajectories: list[list[dict[str, float]]] = []
    for question in EVAL_TRIVIA_ABSTENTION_QUESTIONS:
        example = wrap_abstention_example(rng, tokenizer, question=question)
        hiddens, logits_list = _forward_pass_snapshots(
            model, list(example.prompt_ids), max_passes, device
        )
        rows: list[dict[str, float]] = []
        prev_full_probs: torch.Tensor | None = None
        for pass_index in range(max_passes):
            full_probs = F.softmax(logits_list[pass_index], dim=-1)
            rows.append(
                {
                    "full_max_prob": float(full_probs.max().item()),
                    "full_entropy": _entropy_nats(full_probs),
                    "unknown_prob": float(full_probs[unknown_first_token].item()),
                    "full_kl_prev": (
                        _kl_divergence(full_probs, prev_full_probs)
                        if prev_full_probs is not None
                        else 0.0
                    ),
                    "hidden_delta": (
                        _relative_hidden_delta(hiddens[pass_index], hiddens[pass_index - 1])
                        if pass_index > 0
                        else 0.0
                    ),
                }
            )
            prev_full_probs = full_probs
        trajectories.append(rows)
    return trajectories


def _summarize_pass(
    records: list[dict[str, object]],
    pass_index: int,
) -> dict[str, object]:
    probs = [list(rec["passes"][pass_index]["probs"]) for rec in records]
    targets = [int(rec["target_index"]) for rec in records]
    confidences = [float(rec["passes"][pass_index]["confidence"]) for rec in records]
    entropies = [float(rec["passes"][pass_index]["entropy"]) for rec in records]
    correct = [int(rec["passes"][pass_index]["correct"]) for rec in records]
    masses = [float(rec["passes"][pass_index]["option_mass"]) for rec in records]
    full_max = [float(rec["passes"][pass_index]["full_max_prob"]) for rec in records]
    full_entropy = [float(rec["passes"][pass_index]["full_entropy"]) for rec in records]

    groups: dict[str, list[int]] = {}
    for rec in records:
        groups.setdefault(str(rec["group_id"]), []).append(int(rec["passes"][pass_index]["correct"]))
    consistent = sum(1 for flags in groups.values() if all(flag == 1 for flag in flags))

    summary: dict[str, object] = {
        "pass": pass_index + 1,
        "accuracy": round(_mean([float(flag) for flag in correct]), 4),
        "group_consistency": round(consistent / max(1, len(groups)), 4),
        "brier": round(compute_brier_score(probs, targets), 4),
        "ece_10bin": round(compute_ece(confidences, correct), 4),
        "mean_confidence": round(_mean(confidences), 4),
        "mean_entropy": round(_mean(entropies), 4),
        "mean_option_mass": round(_mean(masses), 4),
        "full_max_prob": round(_mean(full_max), 4),
        "full_entropy": round(_mean(full_entropy), 4),
    }

    right_conf = [c for c, flag in zip(confidences, correct) if flag == 1]
    wrong_conf = [c for c, flag in zip(confidences, correct) if flag == 0]
    summary["conf_right_vs_wrong"] = [round(_mean(right_conf), 4), round(_mean(wrong_conf), 4)]
    summary["auroc_correct_by_conf"] = round(_compute_auroc(right_conf, wrong_conf), 4)

    if pass_index > 0:
        opt_kls = [float(rec["passes"][pass_index]["opt_kl_prev"]) for rec in records]
        full_kls = [float(rec["passes"][pass_index]["full_kl_prev"]) for rec in records]
        hidden_deltas = [float(rec["passes"][pass_index]["hidden_delta"]) for rec in records]
        prev_preds = [int(rec["passes"][pass_index - 1]["predicted"]) for rec in records]
        curr_preds = [int(rec["passes"][pass_index]["predicted"]) for rec in records]
        prev_correct = [int(rec["passes"][pass_index - 1]["correct"]) for rec in records]
        fixed = sum(1 for p, c in zip(prev_correct, correct) if p == 0 and c == 1)
        broken = sum(1 for p, c in zip(prev_correct, correct) if p == 1 and c == 0)
        flips = sum(1 for p, c in zip(prev_preds, curr_preds) if p != c)
        right_kl = [k for k, flag in zip(opt_kls, correct) if flag == 1]
        wrong_kl = [k for k, flag in zip(opt_kls, correct) if flag == 0]
        right_hd = [d for d, flag in zip(hidden_deltas, correct) if flag == 1]
        wrong_hd = [d for d, flag in zip(hidden_deltas, correct) if flag == 0]
        summary["mean_opt_kl_prev"] = round(_mean(opt_kls), 4)
        summary["mean_full_kl_prev"] = round(_mean(full_kls), 4)
        summary["mean_hidden_delta"] = round(_mean(hidden_deltas), 4)
        summary["flips"] = flips
        summary["fixed_count"] = fixed
        summary["broken_count"] = broken
        summary["opt_kl_right_vs_wrong"] = [round(_mean(right_kl), 4), round(_mean(wrong_kl), 4)]
        summary["hidden_delta_right_vs_wrong"] = [
            round(_mean(right_hd), 4),
            round(_mean(wrong_hd), 4),
        ]
        summary["auroc_wrong_by_opt_kl"] = round(_compute_auroc(wrong_kl, right_kl), 4)
        summary["auroc_wrong_by_hidden_delta"] = round(_compute_auroc(wrong_hd, right_hd), 4)
    return summary


def _summarize_oscillation(records: list[dict[str, object]], max_passes: int) -> dict[str, object]:
    if max_passes < 3:
        return {}
    oscillating = 0
    for rec in records:
        p1 = int(rec["passes"][0]["predicted"])
        p2 = int(rec["passes"][1]["predicted"])
        p3 = int(rec["passes"][2]["predicted"])
        if p1 == p3 and p1 != p2:
            oscillating += 1
    return {
        "oscillation_1_2_3_count": oscillating,
        "oscillation_1_2_3_rate": round(oscillating / max(1, len(records)), 4),
    }


def _summarize_abstention_separation(
    decision_records: list[dict[str, object]],
    abstention_trajectories: list[list[dict[str, float]]],
    max_passes: int,
) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    for pass_index in range(max_passes):
        ood_ent = [float(rec["passes"][pass_index]["full_entropy"]) for rec in decision_records]
        ood_max = [float(rec["passes"][pass_index]["full_max_prob"]) for rec in decision_records]
        abs_ent = [row[pass_index]["full_entropy"] for row in abstention_trajectories]
        abs_max = [row[pass_index]["full_max_prob"] for row in abstention_trajectories]
        abs_unk = [row[pass_index]["unknown_prob"] for row in abstention_trajectories]
        entry: dict[str, object] = {
            "pass": pass_index + 1,
            "trivia_full_max_prob": round(_mean(abs_max), 4),
            "trivia_full_entropy": round(_mean(abs_ent), 4),
            "trivia_unknown_prob": round(_mean(abs_unk), 4),
            "ood_full_max_prob": round(_mean(ood_max), 4),
            "ood_full_entropy": round(_mean(ood_ent), 4),
            "auroc_trivia_by_full_entropy": round(_compute_auroc(abs_ent, ood_ent), 4),
            "auroc_trivia_by_low_max_prob": round(
                _compute_auroc([-p for p in abs_max], [-p for p in ood_max]), 4
            ),
        }
        if pass_index > 0:
            ood_kl = [float(rec["passes"][pass_index]["full_kl_prev"]) for rec in decision_records]
            ood_hd = [float(rec["passes"][pass_index]["hidden_delta"]) for rec in decision_records]
            abs_kl = [row[pass_index]["full_kl_prev"] for row in abstention_trajectories]
            abs_hd = [row[pass_index]["hidden_delta"] for row in abstention_trajectories]
            entry["trivia_full_kl_prev"] = round(_mean(abs_kl), 4)
            entry["trivia_hidden_delta"] = round(_mean(abs_hd), 4)
            entry["auroc_trivia_by_low_full_kl"] = round(
                _compute_auroc([-k for k in abs_kl], [-k for k in ood_kl]), 4
            )
            entry["auroc_trivia_by_hidden_delta"] = round(_compute_auroc(abs_hd, ood_hd), 4)
        summaries.append(entry)
    return summaries


def _summarize_two_axis_oracle(
    records: list[dict[str, object]],
    pass_index: int,
) -> list[dict[str, object]]:
    if pass_index <= 0:
        return []
    rows: list[dict[str, object]] = []
    for conf_threshold in (0.60, 0.70, 0.80, 0.90):
        answered = [
            int(rec["passes"][pass_index]["correct"])
            for rec in records
            if float(rec["passes"][pass_index]["confidence"]) >= conf_threshold
        ]
        stalled_low_conf = [
            rec
            for rec in records
            if float(rec["passes"][pass_index]["confidence"]) < conf_threshold
            and float(rec["passes"][pass_index]["opt_kl_prev"]) < 0.05
        ]
        moving_low_conf = [
            rec
            for rec in records
            if float(rec["passes"][pass_index]["confidence"]) < conf_threshold
            and float(rec["passes"][pass_index]["opt_kl_prev"]) >= 0.05
        ]
        rows.append(
            {
                "conf_threshold": conf_threshold,
                "answer_count": len(answered),
                "answer_acc": round(_mean([float(x) for x in answered]), 4),
                "stalled_abstain_count": len(stalled_low_conf),
                "stalled_would_have_been_acc": round(
                    _mean([float(r["passes"][pass_index]["correct"]) for r in stalled_low_conf]), 4
                ),
                "moving_loop_count": len(moving_low_conf),
                "moving_would_have_been_acc": round(
                    _mean([float(r["passes"][pass_index]["correct"]) for r in moving_low_conf]), 4
                ),
            }
        )
    return rows


def _summarize_abstain_option_probe(
    records: list[dict[str, object]],
    max_passes: int,
) -> dict[str, object]:
    scoped = [rec for rec in records if bool(rec.get("has_abstain_option", False))]
    if not scoped or not any(bool(rec["is_abstain_target"]) for rec in scoped):
        return {}
    per_pass: list[dict[str, object]] = []
    for pass_index in range(max_passes):
        pos_p = [float(r["passes"][pass_index]["abstain_prob"]) for r in scoped if r["is_abstain_target"]]
        neg_p = [float(r["passes"][pass_index]["abstain_prob"]) for r in scoped if not r["is_abstain_target"]]
        pos_ent = [float(r["passes"][pass_index]["entropy"]) for r in scoped if r["is_abstain_target"]]
        neg_ent = [float(r["passes"][pass_index]["entropy"]) for r in scoped if not r["is_abstain_target"]]
        pos_full_ent = [float(r["passes"][pass_index]["full_entropy"]) for r in scoped if r["is_abstain_target"]]
        neg_full_ent = [float(r["passes"][pass_index]["full_entropy"]) for r in scoped if not r["is_abstain_target"]]
        entry: dict[str, object] = {
            "pass": pass_index + 1,
            "p_abstain_unknown_vs_ans": [round(_mean(pos_p), 4), round(_mean(neg_p), 4)],
            "p_abstain_quantiles_all": [
                round(sorted(pos_p + neg_p)[int(q * (len(scoped) - 1))], 4)
                for q in (0.1, 0.25, 0.5, 0.75, 0.9)
            ],
            "auroc_by_p_abstain": round(_compute_auroc(pos_p, neg_p), 4),
            "auroc_by_opt_entropy": round(_compute_auroc(pos_ent, neg_ent), 4),
            "auroc_by_full_entropy": round(_compute_auroc(pos_full_ent, neg_full_ent), 4),
        }
        if pass_index > 0:
            pos_hd = [float(r["passes"][pass_index]["hidden_delta"]) for r in scoped if r["is_abstain_target"]]
            neg_hd = [float(r["passes"][pass_index]["hidden_delta"]) for r in scoped if not r["is_abstain_target"]]
            entry["auroc_by_hidden_delta"] = round(_compute_auroc(pos_hd, neg_hd), 4)
        sweep: list[dict[str, float]] = []
        for threshold in (0.20, 0.25, 0.30, 0.33, 0.36, 0.40, 0.45):
            abs_hits = sum(1 for p in pos_p if p >= threshold)
            ans_hits = sum(
                int(r["passes"][pass_index]["non_abstain_correct"])
                for r in scoped
                if (not r["is_abstain_target"])
                and float(r["passes"][pass_index]["abstain_prob"]) < threshold
            )
            false_abs = sum(1 for p in neg_p if p >= threshold)
            recall = abs_hits / max(1, len(pos_p))
            ans_e2e = ans_hits / max(1, len(neg_p))
            overall = (abs_hits + ans_hits) / max(1, len(scoped))
            sweep.append(
                {
                    "tau": threshold,
                    "overall": round(overall, 4),
                    "abstain_recall": round(recall, 4),
                    "answerable_e2e": round(ans_e2e, 4),
                    "false_abstain": round(false_abs / max(1, len(neg_p)), 4),
                    "balanced": round(0.5 * (recall + ans_e2e), 4),
                }
            )
        entry["tau_sweep"] = sweep
        per_pass.append(entry)

    hybrid: list[dict[str, float]] = []
    if max_passes >= 2:
        for threshold in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
            abs_hits = sum(
                1
                for r in scoped
                if r["is_abstain_target"] and float(r["passes"][0]["abstain_prob"]) >= threshold
            )
            ans_hits = sum(
                int(r["passes"][1]["non_abstain_correct"])
                for r in scoped
                if (not r["is_abstain_target"])
                and float(r["passes"][0]["abstain_prob"]) < threshold
            )
            recall = abs_hits / max(1, sum(1 for r in scoped if r["is_abstain_target"]))
            ans_e2e = ans_hits / max(1, sum(1 for r in scoped if not r["is_abstain_target"]))
            hybrid.append(
                {
                    "tau_p1": threshold,
                    "overall": round((abs_hits + ans_hits) / max(1, len(scoped)), 4),
                    "abstain_recall": round(recall, 4),
                    "answerable_e2e": round(ans_e2e, 4),
                    "balanced": round(0.5 * (recall + ans_e2e), 4),
                }
            )
    return {"per_pass": per_pass, "hybrid_p1_abstain_p2_yn": hybrid}


def probe_checkpoint(
    checkpoint_dir: str,
    suite_items: list[dict[str, object]],
    arm: str,
    dimension: int,
    hirpa_layers: int,
    max_passes: int,
    seed: int,
    device: torch.device,
) -> dict[str, object]:
    tokenizer = ProtectedByteSubwordTokenizer()
    model, _ = _build_scaled_arm(arm, tokenizer.vocab_size, dimension, hirpa_layers, device)
    weights_path = Path(checkpoint_dir)
    if weights_path.is_dir():
        weights_path = weights_path / "model.safetensors"
    model.load_state_dict(load_file(str(weights_path), device=str(device)))
    model.eval()

    records, max_parity_diff = _collect_decision_trajectories(
        model, tokenizer, suite_items, max_passes, device
    )
    abstention_trajectories = _collect_abstention_trajectories(
        model, tokenizer, max_passes, seed, device
    )
    return {
        "checkpoint": str(weights_path),
        "item_count": len(records),
        "trivia_count": len(abstention_trajectories),
        "max_parity_diff_at_trained_pass": round(max_parity_diff, 6),
        "passes": [_summarize_pass(records, idx) for idx in range(max_passes)],
        "oscillation": _summarize_oscillation(records, max_passes),
        "abstention_vs_ood": _summarize_abstention_separation(
            records, abstention_trajectories, max_passes
        ),
        "abstain_option_probe": _summarize_abstain_option_probe(records, max_passes),
        "two_axis_at_pass2_kl005": _summarize_two_axis_oracle(records, min(1, max_passes - 1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--checkpoints", required=True)
    parser.add_argument("--arm", default="slot_delta_3to1")
    parser.add_argument("--dimension", type=int, default=512)
    parser.add_argument("--hirpa-layers", type=int, default=8)
    parser.add_argument("--max-passes", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    items = load_decision_jsonl(args.suite)
    if args.limit > 0:
        items = items[: args.limit]
    results = []
    for raw_path in args.checkpoints.split(","):
        stripped = raw_path.strip()
        if not stripped:
            continue
        results.append(
            probe_checkpoint(
                stripped,
                items,
                args.arm,
                args.dimension,
                args.hirpa_layers,
                args.max_passes,
                args.seed,
                device,
            )
        )
    print(json.dumps({"results": results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
