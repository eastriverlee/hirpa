"""Thin Python Sleep-consolidation seam for HIRPA's 4-role CLS loop.

All replay selection, canary gating, and promotion/rollback decisions live in
pure Mojo (`src/training/wake_sleep_controller.mojo`). This script only runs
the decoupled-loss Sleep backward step over `HybridCognitiveCore`, evaluates
the frozen canary probe, writes `candidate_canary.json`, and applies Mojo's
promotion decision (including EMA update of `pi_ref`).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core.checkpoint import (
    load_cognitive_checkpoint,
    save_cognitive_checkpoint,
)
from src.torch_hirpa.cognitive_core.config import CognitiveCoreConfig, local_probe_config
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.hybrid_core import HybridCognitiveCore

DECISION_WEIGHT = 1.0
FOLLOWUP_WEIGHT = 0.25
TURN2_ANSWER_WEIGHT = 1.0
PASSIVE_LISTENING_WEIGHT = 0.15


def _build_config(payload: dict[str, Any]) -> CognitiveCoreConfig:
    raw = payload.get("config")
    if isinstance(raw, dict):
        return CognitiveCoreConfig(**raw)
    return local_probe_config(
        local_mixer="deltanet",
        frontend="subword",
        vocab_size=268,
        model_dimension=128,
        physical_layer_count=4,
        repeat_passes=2,
    )


def _load_model(
    checkpoint_dir: Path, device: torch.device
) -> tuple[HybridCognitiveCore, dict[str, Any]]:
    config_path = checkpoint_dir / "config.json"
    metadata = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    model = HybridCognitiveCore(_build_config(metadata)).to(device)
    load_cognitive_checkpoint(model, checkpoint_dir, device=device)
    return model, metadata


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


def _encode_weighted_episode(
    episode: dict[str, Any], tokenizer: ProtectedByteSubwordTokenizer
) -> tuple[list[int], list[float]]:
    prompt = str(episode.get("turn1_prompt", ""))
    question = str(episode.get("infant_turn1_question", ""))
    parent_reply = str(episode.get("parent_turn2_reply", ""))
    feedback = str(episode.get("turn2_feedback", ""))
    answer = str(episode.get("turn2_target", ""))

    prompt_ids = tokenizer.encode(prompt)
    question_ids = tokenizer.encode(question)
    reply_ids = tokenizer.encode(parent_reply)
    feedback_ids = tokenizer.encode(feedback)
    answer_ids = tokenizer.encode(answer)

    tokens: list[int] = list(prompt_ids)
    weights: list[float] = [0.0] * len(prompt_ids)

    if question_ids:
        tokens.extend(question_ids)
        weights.append(DECISION_WEIGHT)
        weights.extend([FOLLOWUP_WEIGHT] * (len(question_ids) - 1))

    if reply_ids:
        tokens.extend(reply_ids)
        weights.extend([PASSIVE_LISTENING_WEIGHT] * len(reply_ids))

    tokens.extend(feedback_ids)
    weights.extend([0.0] * len(feedback_ids))

    tokens.extend(answer_ids)
    weights.extend([TURN2_ANSWER_WEIGHT] * len(answer_ids))

    tokens.append(RoleTokenIDs.EOS)
    weights.append(TURN2_ANSWER_WEIGHT)
    return tokens, weights


def _weighted_kl_and_ce(
    model: HybridCognitiveCore,
    reference_model: HybridCognitiveCore,
    tokens: list[int],
    weights: list[float],
    kl_beta: float,
    device: torch.device,
) -> torch.Tensor:
    input_ids = torch.tensor([tokens[:-1]], dtype=torch.long, device=device)
    target_ids = torch.tensor([tokens[1:]], dtype=torch.long, device=device)
    target_weights = torch.tensor([weights[1:]], dtype=torch.float32, device=device)

    logits = model(input_ids).float()
    per_token_ce = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        target_ids.view(-1),
        reduction="none",
    ).view_as(target_ids)
    weight_sum = target_weights.sum().clamp_min(1.0)
    weighted_ce = (per_token_ce * target_weights).sum() / weight_sum

    with torch.no_grad():
        ref_logits = reference_model(input_ids).float()
        ref_probs = F.softmax(ref_logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    token_count = max(1, logits.size(0) * logits.size(1))
    kl_loss = F.kl_div(log_probs, ref_probs, reduction="sum") / token_count
    return weighted_ce + kl_beta * kl_loss


def _safe_metric(value: float) -> float | str:
    if not math.isfinite(value):
        return "nan"
    return round(value, 6)


def _evaluate_canary_probe(
    model: HybridCognitiveCore,
    tokenizer: ProtectedByteSubwordTokenizer,
    canary_rows: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, float | str]:
    model.eval()
    group_scores: dict[str, list[float]] = {
        "eval_ood_accuracy": [],
        "proofwriter_accuracy": [],
        "empty_shelf_auroc": [],
        "rc_gates_mean": [],
    }
    with torch.no_grad():
        for row in canary_rows:
            group = str(row.get("metric", "eval_ood_accuracy"))
            prompt = str(row.get("prompt", ""))
            expected_id = int(row.get("expected_token_id", RoleTokenIDs.ANSWER))
            prompt_ids = tokenizer.encode(prompt)
            if not prompt_ids:
                continue
            logits = model(torch.tensor([prompt_ids], dtype=torch.long, device=device))[0, -1].float()
            if not torch.isfinite(logits).all():
                return {key: "nan" for key in group_scores}
            probs = F.softmax(logits, dim=-1)
            group_scores.setdefault(group, []).append(float(probs[expected_id].item()))

    output: dict[str, float | str] = {}
    for key, values in group_scores.items():
        if not values:
            output[key] = "nan"
        else:
            output[key] = _safe_metric(sum(values) / len(values))
    return output


def _mode_init_tiny(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    config = local_probe_config(
        local_mixer="deltanet",
        frontend="subword",
        vocab_size=268,
        model_dimension=128,
        physical_layer_count=4,
        repeat_passes=2,
    )
    model = HybridCognitiveCore(config)
    metadata = {"model_name": "hirpa-tiny-cls-probe", "seed": args.seed}
    save_cognitive_checkpoint(model, args.checkpoint_out, metadata=metadata)
    save_cognitive_checkpoint(model, args.ref_out, metadata=metadata)


def _mode_sleep_step(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model, metadata = _load_model(Path(args.checkpoint_in), device)
    ref_model, _ = _load_model(Path(args.ref_in), device)
    ref_model.eval()
    for parameter in ref_model.parameters():
        parameter.requires_grad_(False)

    tokenizer = ProtectedByteSubwordTokenizer()
    episodes = _read_jsonl(Path(args.sleep_batch))
    if args.anchor_jsonl:
        episodes.extend(_read_jsonl(Path(args.anchor_jsonl)))
    if not episodes:
        raise ValueError("sleep-step requires at least one episode or anchor row")
    canary_rows = _read_jsonl(Path(args.canary_jsonl))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    model.train()
    for step_index in range(args.steps):
        episode = episodes[step_index % len(episodes)]
        tokens, weights = _encode_weighted_episode(episode, tokenizer)
        if len(tokens) < 2:
            continue
        optimizer.zero_grad(set_to_none=True)
        loss = _weighted_kl_and_ce(model, ref_model, tokens, weights, args.kl_beta, device)
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        else:
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.fill_(float("nan"))
            break

    save_cognitive_checkpoint(model, args.candidate_out, metadata=metadata)
    canary_metrics = _evaluate_canary_probe(model, tokenizer, canary_rows, device)
    canary_path = Path(args.canary_out)
    canary_path.parent.mkdir(parents=True, exist_ok=True)
    canary_path.write_text(json.dumps(canary_metrics, indent=2) + "\n", encoding="utf-8")


def _mode_apply_decision(args: argparse.Namespace) -> None:
    decision = json.loads(Path(args.decision_json).read_text(encoding="utf-8"))
    promoted = bool(decision.get("promote", False))
    checkpoint_out = Path(args.checkpoint_out)
    ref_out = Path(args.ref_out)

    if not promoted:
        if Path(args.checkpoint_in).resolve() != checkpoint_out.resolve():
            shutil.copytree(args.checkpoint_in, checkpoint_out, dirs_exist_ok=True)
        if Path(args.ref_in).resolve() != ref_out.resolve():
            shutil.copytree(args.ref_in, ref_out, dirs_exist_ok=True)
        return

    ema_tau = float(decision.get("ema_tau", 0.2))
    device = torch.device("cpu")
    candidate_model, metadata = _load_model(Path(args.candidate_in), device)
    ref_model, ref_metadata = _load_model(Path(args.ref_in), device)

    with torch.no_grad():
        for ref_param, cand_param in zip(ref_model.parameters(), candidate_model.parameters()):
            ref_param.mul_(1.0 - ema_tau).add_(cand_param, alpha=ema_tau)

    save_cognitive_checkpoint(candidate_model, checkpoint_out, metadata=metadata)
    save_cognitive_checkpoint(ref_model, ref_out, metadata=ref_metadata)


def _mode_eval_canary(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model, _ = _load_model(Path(args.checkpoint_in), device)
    tokenizer = ProtectedByteSubwordTokenizer()
    canary_rows = _read_jsonl(Path(args.canary_jsonl))
    canary_metrics = _evaluate_canary_probe(model, tokenizer, canary_rows, device)
    canary_path = Path(args.canary_out)
    canary_path.parent.mkdir(parents=True, exist_ok=True)
    canary_path.write_text(json.dumps(canary_metrics, indent=2) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Thin Sleep step seam for HIRPA CLS.")
    parser.add_argument(
        "--mode",
        choices=["init-tiny", "eval-canary", "sleep-step", "apply-decision"],
        required=True,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint-in", default="")
    parser.add_argument("--checkpoint-out", default="")
    parser.add_argument("--ref-in", default="")
    parser.add_argument("--ref-out", default="")
    parser.add_argument("--candidate-in", default="")
    parser.add_argument("--candidate-out", default="")
    parser.add_argument("--sleep-batch", default="")
    parser.add_argument("--anchor-jsonl", default="")
    parser.add_argument("--canary-jsonl", default="")
    parser.add_argument("--canary-out", default="")
    parser.add_argument("--decision-json", default="")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--kl-beta", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.mode == "init-tiny":
        _mode_init_tiny(args)
    elif args.mode == "eval-canary":
        _mode_eval_canary(args)
    elif args.mode == "sleep-step":
        _mode_sleep_step(args)
    else:
        _mode_apply_decision(args)


if __name__ == "__main__":
    main()
