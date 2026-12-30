"""Single-pass Jev-style decision evaluator for HIRPA checkpoints (System 1 + Brier/ECE).

Evaluates any Mojo-exported decision JSONL using single-pass option logprobs
at the final token position (right after `<answer>`), with zero extra heads:
  - accuracy & contrast group consistency
  - multi-class Brier score & 10-bin Expected Calibration Error (ECE)
  - selective accuracy at 80% and 50% coverage (confidence-sorted)
  - raw full-vocab option mass diagnostic (detects format mismatch honestly)
  - optional System 2 `<thought>` generation check when max probability < threshold
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from scripts.run_25m_pure_pilot import _build_scaled_arm
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)


def load_decision_jsonl(path: Path) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        items.append(json.loads(stripped))
    return items


def compute_brier_score(
    probabilities: list[list[float]], target_indices: list[int]
) -> float:
    if not probabilities:
        return 0.0
    total = 0.0
    for probs, target in zip(probabilities, target_indices):
        for option_index, prob in enumerate(probs):
            truth = 1.0 if option_index == target else 0.0
            diff = prob - truth
            total += diff * diff
    return total / len(probabilities)


def compute_ece(
    confidences: list[float], correctness: list[int], bin_count: int = 10
) -> float:
    if not confidences:
        return 0.0
    total = len(confidences)
    error = 0.0
    for bin_index in range(bin_count):
        low = bin_index / bin_count
        high = (bin_index + 1) / bin_count
        bucket = [
            index
            for index, conf in enumerate(confidences)
            if (conf >= low and (conf < high or (bin_index == bin_count - 1 and conf <= 1.0)))
        ]
        if not bucket:
            continue
        mean_conf = sum(confidences[index] for index in bucket) / len(bucket)
        mean_acc = sum(correctness[index] for index in bucket) / len(bucket)
        error += (len(bucket) / total) * abs(mean_acc - mean_conf)
    return error


def compute_selective_accuracy(
    confidences: list[float], correctness: list[int], coverage: float
) -> float:
    if not confidences:
        return 0.0
    ordered = sorted(zip(confidences, correctness), key=lambda pair: pair[0], reverse=True)
    keep_count = max(1, int(round(len(ordered) * coverage)))
    return sum(item[1] for item in ordered[:keep_count]) / keep_count


def compute_soft_ce_bits(
    probabilities: list[list[float]], target_distributions: list[list[float]]
) -> float:
    if not probabilities:
        return 0.0
    total = 0.0
    for probs, target in zip(probabilities, target_distributions):
        row_loss = 0.0
        for prob, target_prob in zip(probs, target):
            if target_prob > 0.0:
                row_loss -= target_prob * math.log2(max(1e-12, prob))
        total += row_loss
    return total / len(probabilities)


def compute_target_relative_ece(
    confidences: list[float],
    predicted_target_probs: list[float],
    bin_count: int = 15,
) -> float:
    if not confidences:
        return 0.0
    ordered = sorted(zip(confidences, predicted_target_probs), key=lambda pair: pair[0])
    total = len(ordered)
    error = 0.0
    for bin_index in range(bin_count):
        start = (bin_index * total) // bin_count
        end = ((bin_index + 1) * total) // bin_count
        if end <= start:
            continue
        bucket = ordered[start:end]
        mean_conf = sum(item[0] for item in bucket) / len(bucket)
        mean_target = sum(item[1] for item in bucket) / len(bucket)
        error += (len(bucket) / total) * abs(mean_target - mean_conf)
    return error


def summarize_records(records: list[dict[str, object]]) -> dict[str, object]:
    if not records:
        return {"count": 0}
    probabilities = [list(row["probs"]) for row in records]
    target_indices = [int(row["target_index"]) for row in records]
    confidences = [float(row["confidence"]) for row in records]
    correctness = [int(row["correct"]) for row in records]
    option_masses = [float(row["option_mass"]) for row in records]
    latencies = [float(row["latency_ms"]) for row in records]

    groups: dict[str, list[int]] = defaultdict(list)
    for row in records:
        groups[str(row["group_id"])].append(int(row["correct"]))
    consistent_groups = sum(1 for flags in groups.values() if all(flag == 1 for flag in flags))

    summary: dict[str, object] = {
        "count": len(records),
        "group_count": len(groups),
        "accuracy": round(sum(correctness) / len(correctness), 4),
        "group_consistency": round(consistent_groups / max(1, len(groups)), 4),
        "brier_score": round(compute_brier_score(probabilities, target_indices), 4),
        "ece_10bin": round(compute_ece(confidences, correctness), 4),
        "selective_acc_80": round(compute_selective_accuracy(confidences, correctness, 0.8), 4),
        "selective_acc_50": round(compute_selective_accuracy(confidences, correctness, 0.5), 4),
        "option_mass_mean": round(sum(option_masses) / len(option_masses), 4),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 2),
    }
    soft_rows = [row for row in records if "target_dist" in row]
    if soft_rows:
        summary["soft_ce_bits"] = round(
            compute_soft_ce_bits(
                [list(row["probs"]) for row in soft_rows],
                [list(row["target_dist"]) for row in soft_rows],
            ),
            4,
        )
        summary["target_ece_15bin"] = round(
            compute_target_relative_ece(
                [float(row["confidence"]) for row in soft_rows],
                [
                    float(row["target_dist"][int(row["predicted_index"])])
                    for row in soft_rows
                ],
            ),
            4,
        )
        implied_hits = [int(row["implied_correct"]) for row in soft_rows]
        summary["implied_accuracy"] = round(sum(implied_hits) / len(implied_hits), 4)
    return summary


def _option_token_id(tokenizer: ProtectedByteSubwordTokenizer, label: str) -> int:
    encoded = tokenizer.encode(label)
    if len(encoded) != 1:
        raise ValueError(f"Decision option must be a single token, got {label!r} -> {encoded}")
    return encoded[0]


def _score_prompt_options(
    model: torch.nn.Module,
    prompt_ids: list[int],
    option_ids: list[int],
    device: torch.device,
) -> tuple[list[float], float, float]:
    tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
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
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            logits = model(tensor)[0, -1].float()
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - start) * 1000.0
    full_probs = F.softmax(logits, dim=-1)
    option_mass = float(full_probs[option_ids].sum().item())
    option_probs = F.softmax(logits[option_ids], dim=-1).tolist()
    return option_probs, option_mass, latency_ms


def _greedy_thought_prefix(
    model: torch.nn.Module,
    prompt_ids: list[int],
    max_thought_tokens: int,
    device: torch.device,
) -> list[int]:
    if not prompt_ids or prompt_ids[-1] != RoleTokenIDs.ANSWER:
        return list(prompt_ids)
    sequence = list(prompt_ids[:-1]) + [RoleTokenIDs.THOUGHT]
    tensor = torch.tensor([sequence], dtype=torch.long, device=device)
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
        for _ in range(max_thought_tokens):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                next_token = int(model(tensor)[0, -1].argmax(dim=-1).item())
            sequence.append(next_token)
            if next_token in (RoleTokenIDs.ANSWER, RoleTokenIDs.EOS):
                break
            tensor = torch.cat(
                [tensor, torch.tensor([[next_token]], dtype=torch.long, device=device)], dim=1
            )
    if sequence[-1] != RoleTokenIDs.ANSWER:
        sequence.append(RoleTokenIDs.ANSWER)
    return sequence


def evaluate_model_on_suite(
    model: torch.nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    items: list[dict[str, object]],
    device: torch.device,
    escalate_threshold: float = 0.0,
    max_thought_tokens: int = 48,
) -> dict[str, object]:
    model.eval()
    records: list[dict[str, object]] = []
    by_role: dict[str, list[dict[str, object]]] = defaultdict(list)
    by_lang: dict[str, list[dict[str, object]]] = defaultdict(list)
    escalated_count = 0

    for item in items:
        options = [str(opt) for opt in list(item["options"])]
        option_ids = [_option_token_id(tokenizer, opt) for opt in options]
        label = str(item["label"])
        target_index = options.index(label)
        prompt_ids = list(tokenizer.encode(str(item["prompt"])))

        probs, option_mass, latency_ms = _score_prompt_options(
            model, prompt_ids, option_ids, device
        )
        confidence = max(probs)
        if escalate_threshold > 0.0 and confidence < escalate_threshold:
            escalated_count += 1
            thought_ids = _greedy_thought_prefix(
                model, prompt_ids, max_thought_tokens, device
            )
            probs, option_mass, extra_ms = _score_prompt_options(
                model, thought_ids, option_ids, device
            )
            latency_ms += extra_ms
            confidence = max(probs)

        predicted_index = int(max(range(len(probs)), key=lambda idx: probs[idx]))
        record: dict[str, object] = {
            "id": str(item["id"]),
            "group_id": str(item["group_id"]),
            "role": str(item["role"]),
            "lang": str(item["lang"]),
            "probs": probs,
            "target_index": target_index,
            "predicted_index": predicted_index,
            "confidence": confidence,
            "correct": int(predicted_index == target_index),
            "option_mass": option_mass,
            "latency_ms": latency_ms,
        }
        if "target_probs" in item:
            raw_target = dict(item["target_probs"])
            record["target_dist"] = [float(raw_target.get(opt, 0.0)) for opt in options]
            implied_label = str(item.get("implied_label", label))
            record["implied_correct"] = int(options[predicted_index] == implied_label)
        records.append(record)
        by_role[str(item["role"])].append(record)
        by_lang[str(item["lang"])].append(record)

    return {
        "overall": summarize_records(records),
        "escalated_count": escalated_count,
        "by_role": {role: summarize_records(rows) for role, rows in sorted(by_role.items())},
        "by_lang": {lang: summarize_records(rows) for lang, rows in sorted(by_lang.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--arm", default="slot_delta_3to1")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dimension", type=int, default=512)
    parser.add_argument("--hirpa-layers", type=int, default=8)
    parser.add_argument("--escalate-threshold", type=float, default=0.0)
    parser.add_argument("--max-thought-tokens", type=int, default=48)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    tokenizer = ProtectedByteSubwordTokenizer()
    model, _kind = _build_scaled_arm(
        args.arm, tokenizer.vocab_size, args.dimension, args.hirpa_layers, device
    )
    state_path = args.checkpoint / "model.safetensors" if args.checkpoint.is_dir() else args.checkpoint
    model.load_state_dict(load_file(str(state_path), device=str(device)), strict=True)

    items = load_decision_jsonl(args.suite)
    if args.limit > 0:
        items = items[: args.limit]
    report = evaluate_model_on_suite(
        model,
        tokenizer,
        items,
        device=device,
        escalate_threshold=args.escalate_threshold,
        max_thought_tokens=args.max_thought_tokens,
    )
    report["arm"] = args.arm
    report["checkpoint"] = str(state_path)
    report["suite"] = str(args.suite)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
