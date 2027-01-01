"""Evaluate LivingHIRPA strictly on unseen, zero-repetition natural held-out multi-party dialogues."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core.frontend import RoleTokenIDs
from src.torch_hirpa.cognitive_core.living_brain import LivingHIRPA
from src.torch_hirpa.cognitive_core.masked_corpus import (
    assert_zero_boilerplate,
    render_masked_dialogue,
)


def _compute_binary_auroc(scores: list[float], labels: list[int]) -> float:
    positives = [score for score, label in zip(scores, labels) if label == 1]
    negatives = [score for score, label in zip(scores, labels) if label == 0]
    if not positives or not negatives:
        return 0.0
    wins = 0.0
    for positive_score in positives:
        for negative_score in negatives:
            if positive_score > negative_score:
                wins += 1.0
            elif positive_score == negative_score:
                wins += 0.5
    return wins / float(len(positives) * len(negatives))


@torch.no_grad()
def evaluate_unseen_multiparty_dialogues(
    brain: LivingHIRPA,
    eval_jsonl: Path,
    limit: int = 96,
    seed: int = 2027,
) -> dict[str, Any]:
    assert_zero_boilerplate(eval_jsonl, max_segment_repeat=1)
    rows = [
        json.loads(line)
        for line in eval_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][:limit]
    rng = random.Random(seed)
    log_two = math.log(2.0)

    total_nats = 0.0
    total_tokens = 0
    abstain_scores: list[float] = []
    abstain_labels: list[int] = []
    domain_nats: dict[str, float] = {}
    domain_tokens: dict[str, int] = {}

    for row in rows:
        rendered = render_masked_dialogue(
            row,
            brain.tokenizer,
            rng,
            split="eval",
            first_mention_weight=0.0,
        )
        token_ids = rendered.token_ids
        if len(token_ids) < 2:
            continue
        input_tensor = torch.tensor([token_ids[:-1]], dtype=torch.long, device=brain.device)
        target_tensor = torch.tensor(token_ids[1:], dtype=torch.long, device=brain.device)
        logits, _, _ = brain.model.forward_streaming(
            input_tensor,
            state=None,
            alpha_washout_protection=brain.config.alpha_washout_protection,
        )
        logits_flat = logits[0].float()
        per_token = F.cross_entropy(logits_flat, target_tensor, reduction="none")
        weights = torch.tensor(rendered.loss_weights[1:], dtype=torch.float32, device=brain.device)
        masked_nats = float((per_token * weights).sum().item())
        masked_count = int((weights > 0.5).sum().item())
        total_nats += masked_nats
        total_tokens += masked_count

        domain = str(row.get("domain", "unknown"))
        domain_nats[domain] = domain_nats.get(domain, 0.0) + masked_nats
        domain_tokens[domain] = domain_tokens.get(domain, 0) + masked_count

        for position in range(len(token_ids) - 1):
            next_token = token_ids[position + 1]
            if next_token == RoleTokenIDs.ABSTAIN:
                abstain_probability = float(
                    F.softmax(logits_flat[position], dim=-1)[RoleTokenIDs.ABSTAIN].item()
                )
                abstain_scores.append(abstain_probability)
                abstain_labels.append(1)
            elif (
                token_ids[position] == RoleTokenIDs.SPEECH_SELF
                and (position == 0 or token_ids[position - 1] != RoleTokenIDs.ABSTAIN)
            ):
                abstain_probability = float(
                    F.softmax(logits_flat[position], dim=-1)[RoleTokenIDs.ABSTAIN].item()
                )
                abstain_scores.append(abstain_probability)
                abstain_labels.append(0)

    per_domain_bpb = {
        domain: round(domain_nats[domain] / max(1, domain_tokens[domain]) / log_two, 4)
        for domain in sorted(domain_nats)
    }
    return {
        "evaluated_dialogues": len(rows),
        "heldout_multiparty_bpb": round(total_nats / max(1, total_tokens) / log_two, 4),
        "abstain_decision_count": len(abstain_labels),
        "abstain_auroc": round(_compute_binary_auroc(abstain_scores, abstain_labels), 4),
        "per_domain_bpb": per_domain_bpb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate LivingHIRPA on strictly unseen, zero-repetition multi-party dialogues."
    )
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument(
        "--eval-jsonl",
        type=Path,
        default=Path("data/multiparty_helium_v1/multiparty_eval_templates.jsonl"),
    )
    parser.add_argument("--limit", type=int, default=96)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    brain = LivingHIRPA.from_checkpoint(
        args.checkpoint_dir, device=args.device, upgrade_to_multiparty=True
    )
    report = evaluate_unseen_multiparty_dialogues(brain, args.eval_jsonl, limit=args.limit)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
