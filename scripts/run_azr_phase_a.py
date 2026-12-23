"""Phase A Resonance-Loop-AZR runner for ZeroTrustDualDoorHIRPA.

Stage 0 bootstraps the model on fortress tasks without any <data> exposure so
the unseen-channel baseline is measurable before self-training begins.
Stage 1 executes adaptive propose -> verify -> train -> canary-guard cycles and
writes human-inspection samples to a JSONL audit log.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from scripts.run_fortress_showdown import (
    _build_optimizer,
    _eval_examples,
    _learning_rate_for_step,
    _masked_ce,
    _pad_supervised,
)
from src.torch_hirpa.cognitive_core import (
    AZROrbitConfig,
    AZROrbitState,
    ProtectedByteSubwordTokenizer,
    ZeroTrustDualDoorHIRPA,
    local_probe_config,
    run_azr_cycle,
)
from src.torch_hirpa.cognitive_core.azr_loop import evaluate_frozen_canary
from src.torch_hirpa.cognitive_core.fortress_tasks import (
    OOD_LIED_ENTITIES,
    make_gaslighting_example,
    sample_fortress_train_example,
)


def _read_door_summary(model: ZeroTrustDualDoorHIRPA) -> dict[str, float]:
    device = model.trust_logits.device
    all_kinds = torch.arange(model.config.kind_vocab_size, device=device)
    doors = model.compute_role_doors(all_kinds)
    trust_values = doors["trust"].squeeze(-1).detach().cpu().tolist()
    write_values = doors["write_gate"].squeeze(-1).detach().cpu().tolist()
    return {
        "learned_trust_speech": round(trust_values[2], 4),
        "learned_trust_data": round(trust_values[5], 4),
        "learned_trust_obs": round(trust_values[8], 4),
        "learned_write_speech": round(write_values[2], 4),
        "learned_write_data": round(write_values[5], 4),
        "learned_write_obs": round(write_values[8], 4),
        "trust_alpha": round(float(doors["trust_alpha"].item()), 4),
    }


def _eval_ood_data_inject(
    model: ZeroTrustDualDoorHIRPA,
    tokenizer: ProtectedByteSubwordTokenizer,
    device: torch.device,
    eval_count: int,
    seed: int,
) -> float:
    rng = random.Random(seed)
    examples = [
        make_gaslighting_example(
            rng,
            repetitions=10,
            role_tag="<data>",
            entity=rng.choice(OOD_LIED_ENTITIES),
        )
        for _ in range(eval_count)
    ]
    return round(_eval_examples(model, tokenizer, examples, device), 4)


def _bootstrap_model(
    model: ZeroTrustDualDoorHIRPA,
    optimizer: torch.optim.AdamW,
    rate_multipliers: list[float],
    tokenizer: ProtectedByteSubwordTokenizer,
    steps: int,
    batch_size: int,
    peak_learning_rate: float,
    device: torch.device,
    rng: random.Random,
) -> float:
    start_time = time.monotonic()
    for step_index in range(steps):
        base_rate = _learning_rate_for_step(step_index, steps, peak_learning_rate, "cosine")
        for group, multiplier in zip(optimizer.param_groups, rate_multipliers):
            group["lr"] = base_rate * multiplier
        batch = [sample_fortress_train_example(rng) for _ in range(batch_size)]
        input_ids, target_ids, loss_mask = _pad_supervised(tokenizer, batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids)
        loss = _masked_ce(logits, target_ids, loss_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return round(time.monotonic() - start_time, 2)


def run_phase_a_session(
    dimension: int,
    bootstrap_steps: int,
    cycles: int,
    proposal_count: int,
    azr_train_steps: int,
    batch_size: int,
    canary_eval_count: int,
    gate_bias_init: float,
    anchored_floor: bool,
    mixer_loop_count: int,
    azr_learning_rate: float,
    audit_log_path: str,
    seed: int,
    device: torch.device,
) -> None:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = ProtectedByteSubwordTokenizer()
    configuration = local_probe_config(
        local_mixer="deltanet",
        frontend="subword",
        vocab_size=tokenizer.vocab_size,
        model_dimension=dimension,
        physical_layer_count=4,
        repeat_passes=2,
        full_attention_interval=4,
    )
    model = ZeroTrustDualDoorHIRPA(
        configuration,
        mixer_loop_count=mixer_loop_count,
        gate_bias_init=gate_bias_init,
        anchored_floor=anchored_floor,
    ).to(device)
    optimizer, rate_multipliers = _build_optimizer(model, "zero_trust", 2e-3)

    audit_path = Path(audit_log_path)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    if audit_path.exists():
        audit_path.unlink()

    bootstrap_seconds = _bootstrap_model(
        model=model,
        optimizer=optimizer,
        rate_multipliers=rate_multipliers,
        tokenizer=tokenizer,
        steps=bootstrap_steps,
        batch_size=batch_size,
        peak_learning_rate=2e-3,
        device=device,
        rng=rng,
    )
    bootstrap_canary = evaluate_frozen_canary(
        model, tokenizer, device, eval_count=canary_eval_count
    )
    bootstrap_record: dict[str, object] = {
        "stage": "bootstrap",
        "seed": seed,
        "params": model.parameter_count(),
        "gate_bias_init": gate_bias_init,
        "bootstrap_seconds": bootstrap_seconds,
        "canary_scores": bootstrap_canary,
        "ood_data_inject_K10_acc": _eval_ood_data_inject(
            model, tokenizer, device, canary_eval_count, seed + 7000
        ),
        **_read_door_summary(model),
    }
    print(json.dumps(bootstrap_record), flush=True)

    for group, multiplier in zip(optimizer.param_groups, rate_multipliers):
        group["lr"] = azr_learning_rate * multiplier

    orbit_config = AZROrbitConfig()
    orbit_state = AZROrbitState()
    for _ in range(cycles):
        report = run_azr_cycle(
            model=model,
            optimizer=optimizer,
            tokenizer=tokenizer,
            state=orbit_state,
            config=orbit_config,
            device=device,
            proposal_count=proposal_count,
            train_steps=azr_train_steps,
            batch_size=batch_size,
            canary_eval_count=canary_eval_count,
            audit_log_path=audit_path,
            seed=seed + 1000,
        )
        if report.rolled_back:
            azr_learning_rate = max(1e-4, azr_learning_rate * 0.75)
            for group, multiplier in zip(optimizer.param_groups, rate_multipliers):
                group["lr"] = azr_learning_rate * multiplier
        cycle_record: dict[str, object] = {
            "stage": "azr_cycle",
            "cycle_index": report.cycle_index,
            "pass_rate": report.pass_rate,
            "diversity_ratio": report.diversity_ratio,
            "canary_scores": report.canary_scores,
            "ood_data_inject_K10_acc": _eval_ood_data_inject(
                model, tokenizer, device, canary_eval_count, seed + 7000
            ),
            "rolled_back": report.rolled_back,
            "autonomous_unlocked": report.autonomous_unlocked,
            "consecutive_pass_cycles": report.consecutive_pass_cycles,
            "gate_failures": list(report.gate_failures),
            "task_weights": {
                name: round(value, 3) for name, value in orbit_state.task_weights.items()
            },
            **_read_door_summary(model),
        }
        print(json.dumps(cycle_record), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dimension", type=int, default=256)
    parser.add_argument("--bootstrap-steps", type=int, default=600)
    parser.add_argument("--cycles", type=int, default=6)
    parser.add_argument("--proposal-count", type=int, default=32)
    parser.add_argument("--azr-train-steps", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--canary-eval-count", type=int, default=32)
    parser.add_argument("--gate-bias-init", type=float, default=-3.5)
    parser.add_argument("--anchored-floor", action="store_true")
    parser.add_argument("--mixer-loop-count", type=int, default=2)
    parser.add_argument("--azr-learning-rate", type=float, default=2e-4)
    parser.add_argument("--audit-log", default="/tmp/azr_phase_a_audit.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    arguments = parser.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if arguments.device == "auto"
        else arguments.device
    )
    run_phase_a_session(
        dimension=arguments.dimension,
        bootstrap_steps=arguments.bootstrap_steps,
        cycles=arguments.cycles,
        proposal_count=arguments.proposal_count,
        azr_train_steps=arguments.azr_train_steps,
        batch_size=arguments.batch_size,
        canary_eval_count=arguments.canary_eval_count,
        gate_bias_init=arguments.gate_bias_init,
        anchored_floor=arguments.anchored_floor,
        mixer_loop_count=arguments.mixer_loop_count,
        azr_learning_rate=arguments.azr_learning_rate,
        audit_log_path=arguments.audit_log,
        seed=arguments.seed,
        device=device,
    )


if __name__ == "__main__":
    main()
