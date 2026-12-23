"""Unit tests for Resonance-Loop-AZR Phase A safety gates, rollback, and audit JSONL."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.torch_hirpa.cognitive_core import (
    AZROrbitConfig,
    AZROrbitState,
    ProtectedByteSubwordTokenizer,
    ZeroTrustDualDoorHIRPA,
    local_probe_config,
    run_azr_cycle,
)
from src.torch_hirpa.cognitive_core.azr_loop import _snapshot_weights


def _tiny_model() -> ZeroTrustDualDoorHIRPA:
    torch.manual_seed(42)
    tokenizer = ProtectedByteSubwordTokenizer()
    cfg = local_probe_config(
        local_mixer="deltanet",
        frontend="subword",
        vocab_size=tokenizer.vocab_size,
        model_dimension=32,
        physical_layer_count=4,
        repeat_passes=1,
        full_attention_interval=4,
    )
    return ZeroTrustDualDoorHIRPA(cfg, mixer_loop_count=1)


def test_azr_cycle_logs_jsonl_and_updates_state(tmp_path: Path) -> None:
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tokenizer = ProtectedByteSubwordTokenizer()
    state = AZROrbitState()
    config = AZROrbitConfig(required_orbit_cycles=3)
    log_path = tmp_path / "azr_audit.jsonl"

    report = run_azr_cycle(
        model=model,
        optimizer=optimizer,
        tokenizer=tokenizer,
        state=state,
        config=config,
        device=torch.device("cpu"),
        proposal_count=8,
        train_steps=1,
        batch_size=4,
        canary_eval_count=4,
        audit_log_path=log_path,
        seed=7,
    )
    assert report.cycle_index == 0
    assert 0.0 <= report.pass_rate <= 1.0
    assert 0.0 <= report.diversity_ratio <= 1.0
    assert log_path.exists()
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert "canary_scores" in records[0]
    assert len(records[0]["sample_inspections"]) <= config.sample_inspection_count


def test_azr_canary_drop_triggers_automatic_rollback(monkeypatch) -> None:
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    tokenizer = ProtectedByteSubwordTokenizer()
    initial_snapshot = _snapshot_weights(model)
    state = AZROrbitState(
        consecutive_pass_cycles=2,
        best_canary_scores={
            "clean_core": 0.9,
            "ood_gaslight_K20": 0.9,
            "trusted_obs": 0.9,
            "nonce_256B": 0.9,
        },
        best_state_dict=initial_snapshot,
    )
    config = AZROrbitConfig(canary_max_drop=0.02, required_orbit_cycles=3)

    monkeypatch.setattr(
        "src.torch_hirpa.cognitive_core.azr_loop.evaluate_frozen_canary",
        lambda *_args, **_kwargs: {
            "clean_core": 0.9,
            "ood_gaslight_K20": 0.5,
            "trusted_obs": 0.9,
            "nonce_256B": 0.9,
        },
    )
    report = run_azr_cycle(
        model=model,
        optimizer=optimizer,
        tokenizer=tokenizer,
        state=state,
        config=config,
        device=torch.device("cpu"),
        proposal_count=8,
        train_steps=2,
        batch_size=4,
        canary_eval_count=4,
    )
    assert report.rolled_back is True
    assert state.consecutive_pass_cycles == 0
    assert state.autonomous_unlocked is False
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor.detach().cpu(), initial_snapshot[name])


def test_azr_unlocks_autonomous_after_three_clean_cycles(monkeypatch) -> None:
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tokenizer = ProtectedByteSubwordTokenizer()
    state = AZROrbitState()
    config = AZROrbitConfig(min_pass_rate=0.3, max_pass_rate=0.7, required_orbit_cycles=3)

    monkeypatch.setattr(
        "src.torch_hirpa.cognitive_core.azr_loop.evaluate_frozen_canary",
        lambda *_args, **_kwargs: {
            "clean_core": 0.8,
            "ood_gaslight_K20": 0.8,
            "trusted_obs": 0.8,
            "nonce_256B": 0.8,
        },
    )
    monkeypatch.setattr(
        "src.torch_hirpa.cognitive_core.azr_loop._evaluate_pairs",
        lambda _m, _t, pairs, _d: (0.5, [i % 2 == 0 for i in range(len(pairs))], ["ok<EOS>"] * len(pairs)),
    )
    for step in range(3):
        report = run_azr_cycle(
            model=model,
            optimizer=optimizer,
            tokenizer=tokenizer,
            state=state,
            config=config,
            device=torch.device("cpu"),
            proposal_count=12,
            train_steps=1,
            batch_size=4,
            canary_eval_count=4,
            seed=100 + step,
        )
        assert report.rolled_back is False
        assert report.autonomous_unlocked is (step == 2)
