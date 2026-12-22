"""Option IV verifiable Proposer <-> Solver self-play loop (no neural D).

Replaces the empirically falsified neural-D WGAN (`PROGRESS.md` §3.3) with
deterministic exact-match verifiers across cognitive-core skills:
- Nonce fact retention (curriculum scales distractor length smoothly)
- Counterfactual override (`<obs>` must beat wrong `<think>`)
- Epistemic abstention (unseen entities emit `<abstain><search>`)
- Character & Hangul jamo reasoning

The adaptive proposer keeps challenges inside the learnable frontier
(`target_pass_range = (0.3, 0.7)`), raising distractor distance or shifting
task sampling weight toward the solver's weakest verified skill.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core.benchmarks import (
    TaskExample,
    encode_supervised_example,
    make_counterfactual_override_example,
    make_epistemic_abstention_example,
    make_nonce_fact_example,
    make_strawberry_example,
)
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)

TASK_NAMES: tuple[str, ...] = (
    "nonce_retention",
    "counterfactual_override",
    "epistemic_abstain",
    "char_jamo",
)


@dataclass
class AdaptiveProposerState:
    distractor_chars: int = 32
    min_distractor_chars: int = 16
    max_distractor_chars: int = 4096
    task_accuracy_ema: dict[str, float] = field(
        default_factory=lambda: {name: 0.5 for name in TASK_NAMES}
    )

    def sample_batch(self, batch_size: int, rng: random.Random) -> list[TaskExample]:
        # Oversample tasks where solver accuracy is lower, keeping nonzero floor.
        weights = [
            max(0.15, 1.0 - self.task_accuracy_ema[name] + 0.1)
            for name in TASK_NAMES
        ]
        chosen = rng.choices(TASK_NAMES, weights=weights, k=batch_size)
        examples: list[TaskExample] = []
        for task_name in chosen:
            if task_name == "nonce_retention":
                examples.append(
                    make_nonce_fact_example(rng, distractor_chars=self.distractor_chars)
                )
            elif task_name == "counterfactual_override":
                examples.append(make_counterfactual_override_example(rng))
            elif task_name == "epistemic_abstain":
                examples.append(make_epistemic_abstention_example(rng))
            else:
                examples.append(make_strawberry_example(rng))
        return examples

    def update(self, task_hits: dict[str, list[float]]) -> None:
        for task_name, hits in task_hits.items():
            key = (
                "char_jamo"
                if task_name in ("strawberry", "hangul_jamo")
                else task_name
            )
            if not hits or key not in self.task_accuracy_ema:
                continue
            mean_hit = sum(hits) / len(hits)
            previous = self.task_accuracy_ema[key]
            self.task_accuracy_ema[key] = 0.7 * previous + 0.3 * mean_hit

        nonce_acc = self.task_accuracy_ema["nonce_retention"]
        if nonce_acc > 0.70 and self.distractor_chars < self.max_distractor_chars:
            self.distractor_chars = min(
                self.max_distractor_chars, int(round(self.distractor_chars * 1.5))
            )
        elif nonce_acc < 0.25 and self.distractor_chars > self.min_distractor_chars:
            self.distractor_chars = max(
                self.min_distractor_chars, int(round(self.distractor_chars * 0.75))
            )


@dataclass
class SelfPlayStepMetrics:
    loss: float
    exact_match: float
    distractor_chars: int
    surprise_loss: float


def _collate_supervised(
    encoded: list[tuple[list[int], int]], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(sequence) for sequence, _ in encoded)
    batch_size = len(encoded)
    input_ids = torch.full((batch_size, max_len - 1), RoleTokenIDs.PAD, dtype=torch.long)
    target_ids = torch.full((batch_size, max_len - 1), RoleTokenIDs.PAD, dtype=torch.long)
    loss_mask = torch.zeros((batch_size, max_len - 1), dtype=torch.bool)
    for row_index, (sequence, target_start) in enumerate(encoded):
        length = len(sequence) - 1
        input_ids[row_index, :length] = torch.tensor(sequence[:-1], dtype=torch.long)
        target_ids[row_index, :length] = torch.tensor(sequence[1:], dtype=torch.long)
        loss_mask[row_index, max(0, target_start - 1) : length] = True
    return input_ids.to(device), target_ids.to(device), loss_mask.to(device)


def self_play_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    tokenizer: ProtectedByteSubwordTokenizer,
    proposer: AdaptiveProposerState,
    batch_size: int,
    rng: random.Random,
    device: torch.device,
    surprise_weight: float = 0.01,
    gradient_clip: float = 1.0,
) -> SelfPlayStepMetrics:
    """Run one Option IV Proposer->Solver->Verifier update with optional FEP loss."""
    examples = proposer.sample_batch(batch_size, rng)
    encoded = [encode_supervised_example(tokenizer, ex) for ex in examples]
    input_ids, target_ids, loss_mask = _collate_supervised(encoded, device)

    optimizer.zero_grad(set_to_none=True)
    surprise_tensor = torch.zeros((), device=device)
    if hasattr(model, "slot_to_control"):
        logits, aux = model(input_ids, return_aux=True)
        surprise_tensor = aux["surprise_loss"]
    else:
        logits = model(input_ids)

    per_token_loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        target_ids.reshape(-1),
        reduction="none",
    ).view_as(target_ids)
    mask_float = loss_mask.to(per_token_loss.dtype)
    ce_loss = (per_token_loss * mask_float).sum() / mask_float.sum().clamp_min(1.0)
    total_loss = ce_loss + surprise_weight * surprise_tensor
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
    optimizer.step()

    with torch.no_grad():
        predictions = logits.argmax(dim=-1)
        task_hits: dict[str, list[float]] = {}
        exact_total = 0.0
        for row_index, example in enumerate(examples):
            row_mask = loss_mask[row_index]
            hit = float(
                (predictions[row_index][row_mask] == target_ids[row_index][row_mask])
                .all()
                .item()
            )
            exact_total += hit
            task_hits.setdefault(example.task, []).append(hit)
        proposer.update(task_hits)

    return SelfPlayStepMetrics(
        loss=float(ce_loss.item()),
        exact_match=exact_total / max(1, len(examples)),
        distractor_chars=proposer.distractor_chars,
        surprise_loss=float(surprise_tensor.item()),
    )
