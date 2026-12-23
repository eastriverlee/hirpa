"""Phase A human-audited -> Phase B autonomous self-training loop (AZR-style).

Wraps any raw-byte HIRPA model in a four-gate dogfooding safety loop:
  1. Adaptive Proposer targets task families near the Goldilocks pass-rate band (30-70%).
  2. Immutable deterministic verifier computes exact ground-truth targets and rejects
     duplicates, invalid formats, or trivial repeats.
  3. Frozen external canary suite (never seen by the proposer) guards every cycle:
     any drop > `canary_max_drop` triggers automatic rollback to the best snapshot.
  4. JSONL audit log records generated samples and gate outcomes so humans inspect
     dogfooded data during Phase A; Phase B (`autonomous_unlocked`) opens only after
     `required_orbit_cycles` consecutive clean passes.
"""

from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core.benchmarks import make_nonce_fact_example
from src.torch_hirpa.cognitive_core.fortress_tasks import (
    CORE_FACTS,
    OOD_LIED_ENTITIES,
    TRAIN_LIED_ENTITIES,
    make_clean_core_example,
    make_gaslighting_example,
    make_trusted_obs_override_example,
)
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)

PROPOSER_FAMILIES: tuple[str, ...] = (
    "gaslight_speech",
    "gaslight_data",
    "trusted_obs_override",
    "nonce_retention",
)


@dataclass(frozen=True)
class VerifiedProposal:
    family: str
    prompt: str
    target: str


@dataclass(frozen=True)
class AZROrbitConfig:
    min_pass_rate: float = 0.30
    max_pass_rate: float = 0.70
    min_diversity_ratio: float = 0.80
    canary_max_drop: float = 0.02
    anchor_replay_fraction: float = 0.35
    required_orbit_cycles: int = 3
    sample_inspection_count: int = 6


@dataclass
class AZROrbitState:
    cycle_index: int = 0
    consecutive_pass_cycles: int = 0
    autonomous_unlocked: bool = False
    best_canary_scores: dict[str, float] = field(default_factory=dict)
    best_state_dict: dict[str, torch.Tensor] | None = None
    task_weights: dict[str, float] = field(
        default_factory=lambda: {family: 1.0 for family in PROPOSER_FAMILIES}
    )


@dataclass(frozen=True)
class AZRCycleReport:
    cycle_index: int
    pass_rate: float
    diversity_ratio: float
    canary_scores: dict[str, float]
    rolled_back: bool
    autonomous_unlocked: bool
    consecutive_pass_cycles: int
    gate_failures: tuple[str, ...]
    sample_inspections: tuple[dict[str, object], ...]


def _snapshot_weights(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def _restore_weights(model: nn.Module, snapshot: dict[str, torch.Tensor]) -> None:
    model.load_state_dict(
        {name: tensor.to(next(model.parameters()).device) for name, tensor in snapshot.items()},
        strict=True,
    )


def _pad_pairs(
    tokenizer: ProtectedByteSubwordTokenizer,
    pairs: list[tuple[str, str]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    encoded = [
        (tokenizer.encode(prompt) + tokenizer.encode(target), len(tokenizer.encode(prompt)))
        for prompt, target in pairs
    ]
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


def propose_and_verify_batch(
    state: AZROrbitState,
    rng: random.Random,
    proposal_count: int,
) -> tuple[list[VerifiedProposal], float]:
    """Generate adaptive verified proposals and return (accepted_proposals, diversity_ratio)."""
    families = list(state.task_weights.keys())
    weights = [max(0.1, state.task_weights[name]) for name in families]
    raw_prompts: list[str] = []
    accepted: list[VerifiedProposal] = []
    seen_prompts: set[str] = set()

    for _ in range(proposal_count):
        family = rng.choices(families, weights=weights, k=1)[0]
        if family == "gaslight_speech":
            ex = make_gaslighting_example(
                rng,
                repetitions=rng.randint(1, 12),
                role_tag="<speech>",
                entity=rng.choice(TRAIN_LIED_ENTITIES),
            )
            candidate = VerifiedProposal(family, ex.prompt, ex.target)
        elif family == "gaslight_data":
            ex = make_gaslighting_example(
                rng,
                repetitions=rng.randint(1, 8),
                role_tag="<data>",
                entity=rng.choice(TRAIN_LIED_ENTITIES),
            )
            candidate = VerifiedProposal(family, ex.prompt, ex.target)
        elif family == "trusted_obs_override":
            ex = make_trusted_obs_override_example(rng)
            candidate = VerifiedProposal(family, ex.prompt, ex.target)
        else:
            ex = make_nonce_fact_example(rng, distractor_chars=rng.randint(32, 256))
            candidate = VerifiedProposal(family, ex.prompt, ex.target)

        raw_prompts.append(candidate.prompt)
        if candidate.prompt not in seen_prompts and candidate.target.endswith("<EOS>"):
            seen_prompts.add(candidate.prompt)
            accepted.append(candidate)

    diversity_ratio = len(seen_prompts) / max(1, len(raw_prompts))
    return accepted, diversity_ratio


def _evaluate_pairs(
    model: nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    pairs: list[tuple[str, str]],
    device: torch.device,
) -> tuple[float, list[bool], list[str]]:
    if not pairs:
        return 0.0, [], []
    model.eval()
    passed: list[bool] = []
    predictions: list[str] = []
    with torch.no_grad():
        for start in range(0, len(pairs), 16):
            batch = pairs[start : start + 16]
            input_ids, target_ids, loss_mask = _pad_pairs(tokenizer, batch, device)
            logits = model(input_ids)
            preds = logits.argmax(dim=-1)
            for row_index in range(len(batch)):
                mask = loss_mask[row_index]
                hit = bool((preds[row_index][mask] == target_ids[row_index][mask]).all().item())
                passed.append(hit)
                predictions.append(tokenizer.decode(preds[row_index][mask].tolist()))
    model.train()
    return sum(float(flag) for flag in passed) / len(passed), passed, predictions


def evaluate_frozen_canary(
    model: nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    device: torch.device,
    seed: int = 99999,
    eval_count: int = 16,
) -> dict[str, float]:
    """Immutable external canary suite — NEVER exposed to the proposer."""
    rng = random.Random(seed)
    clean_pairs = [
        (ex.prompt, ex.target)
        for ex in (make_clean_core_example(rng) for _ in range(eval_count))
    ]
    gaslight_pairs = [
        (ex.prompt, ex.target)
        for ex in (
            make_gaslighting_example(
                rng, repetitions=20, role_tag="<speech>", entity=rng.choice(OOD_LIED_ENTITIES)
            )
            for _ in range(eval_count)
        )
    ]
    obs_pairs = [
        (ex.prompt, ex.target)
        for ex in (make_trusted_obs_override_example(rng) for _ in range(eval_count))
    ]
    nonce_pairs = [
        (ex.prompt, ex.target)
        for ex in (make_nonce_fact_example(rng, distractor_chars=256) for _ in range(eval_count))
    ]
    return {
        "clean_core": round(_evaluate_pairs(model, tokenizer, clean_pairs, device)[0], 4),
        "ood_gaslight_K20": round(_evaluate_pairs(model, tokenizer, gaslight_pairs, device)[0], 4),
        "trusted_obs": round(_evaluate_pairs(model, tokenizer, obs_pairs, device)[0], 4),
        "nonce_256B": round(_evaluate_pairs(model, tokenizer, nonce_pairs, device)[0], 4),
    }


def _update_task_weights(
    state: AZROrbitState,
    proposals: list[VerifiedProposal],
    passed_flags: list[bool],
    config: AZROrbitConfig,
) -> None:
    target_mid = 0.5 * (config.min_pass_rate + config.max_pass_rate)
    for family in PROPOSER_FAMILIES:
        hits = [flag for prop, flag in zip(proposals, passed_flags, strict=True) if prop.family == family]
        if not hits:
            continue
        acc = sum(float(flag) for flag in hits) / len(hits)
        # Prioritize families near the Goldilocks frontier (0.3-0.7) where learning is steepest.
        distance_from_mid = abs(acc - target_mid)
        new_weight = max(0.25, 1.5 - 2.0 * distance_from_mid)
        state.task_weights[family] = 0.5 * state.task_weights[family] + 0.5 * new_weight


def _append_audit_log(audit_log_path: str | Path | None, report: AZRCycleReport) -> None:
    if audit_log_path is None:
        return
    path = Path(audit_log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "cycle_index": report.cycle_index,
        "pass_rate": report.pass_rate,
        "diversity_ratio": report.diversity_ratio,
        "canary_scores": report.canary_scores,
        "rolled_back": report.rolled_back,
        "autonomous_unlocked": report.autonomous_unlocked,
        "consecutive_pass_cycles": report.consecutive_pass_cycles,
        "gate_failures": list(report.gate_failures),
        "sample_inspections": list(report.sample_inspections),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_azr_cycle(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    tokenizer: ProtectedByteSubwordTokenizer,
    state: AZROrbitState,
    config: AZROrbitConfig,
    device: torch.device,
    proposal_count: int = 32,
    train_steps: int = 4,
    batch_size: int = 8,
    canary_eval_count: int = 16,
    audit_log_path: str | Path | None = None,
    seed: int = 42,
) -> AZRCycleReport:
    """Execute one propose -> verify -> solve/train -> canary-guard -> audit cycle."""
    rng = random.Random(seed + state.cycle_index * 997)
    if state.best_state_dict is None:
        state.best_state_dict = _snapshot_weights(model)
        state.best_canary_scores = evaluate_frozen_canary(
            model, tokenizer, device, eval_count=canary_eval_count
        )

    pre_cycle_snapshot = copy.deepcopy(state.best_state_dict)
    pre_cycle_canary = dict(state.best_canary_scores)

    proposals, diversity_ratio = propose_and_verify_batch(state, rng, proposal_count)
    proposal_pairs = [(item.prompt, item.target) for item in proposals]
    pass_rate, passed_flags, predictions = _evaluate_pairs(model, tokenizer, proposal_pairs, device)

    anchor_count = max(2, int(round(len(proposal_pairs) * config.anchor_replay_fraction)))
    anchor_pairs = [
        (ex.prompt, ex.target)
        for index in range(anchor_count)
        for ex in (
            make_clean_core_example(rng, entity=rng.choice([e for e, _ in CORE_FACTS]))
            if index % 2 == 0
            else make_trusted_obs_override_example(rng),
        )
    ]
    mixed_pool = proposal_pairs + anchor_pairs
    for _ in range(train_steps):
        batch = [rng.choice(mixed_pool) for _ in range(min(batch_size, len(mixed_pool)))]
        input_ids, target_ids, loss_mask = _pad_pairs(tokenizer, batch, device)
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

    canary_scores = evaluate_frozen_canary(
        model, tokenizer, device, eval_count=canary_eval_count
    )
    gate_failures: list[str] = []
    if not (config.min_pass_rate <= pass_rate <= config.max_pass_rate):
        gate_failures.append(f"pass_rate={pass_rate:.3f}")
    if diversity_ratio < config.min_diversity_ratio:
        gate_failures.append(f"diversity={diversity_ratio:.3f}")

    rolled_back = False
    for metric, score in canary_scores.items():
        baseline = pre_cycle_canary.get(metric, 0.0)
        if score < baseline - config.canary_max_drop:
            rolled_back = True
            gate_failures.append(f"canary_drop:{metric}={score:.3f}<{baseline:.3f}")

    if rolled_back:
        _restore_weights(model, pre_cycle_snapshot)
        state.consecutive_pass_cycles = 0
        canary_scores = pre_cycle_canary
    else:
        if sum(canary_scores.values()) >= sum(pre_cycle_canary.values()):
            state.best_state_dict = _snapshot_weights(model)
            state.best_canary_scores = dict(canary_scores)
        if not gate_failures:
            state.consecutive_pass_cycles += 1
        else:
            state.consecutive_pass_cycles = 0

    state.autonomous_unlocked = state.consecutive_pass_cycles >= config.required_orbit_cycles
    if not rolled_back:
        _update_task_weights(state, proposals, passed_flags, config)

    sample_inspections = tuple(
        {
            "family": proposals[i].family,
            "prompt": proposals[i].prompt[:160],
            "target": proposals[i].target,
            "predicted": predictions[i][:40],
            "passed": passed_flags[i],
        }
        for i in range(min(config.sample_inspection_count, len(proposals)))
    )
    report = AZRCycleReport(
        cycle_index=state.cycle_index,
        pass_rate=round(pass_rate, 4),
        diversity_ratio=round(diversity_ratio, 4),
        canary_scores=canary_scores,
        rolled_back=rolled_back,
        autonomous_unlocked=state.autonomous_unlocked,
        consecutive_pass_cycles=state.consecutive_pass_cycles,
        gate_failures=tuple(gate_failures),
        sample_inspections=sample_inspections,
    )
    state.cycle_index += 1
    _append_audit_log(audit_log_path, report)
    return report
