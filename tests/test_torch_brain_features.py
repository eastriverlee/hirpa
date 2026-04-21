"""PyTest tests for the 4 brain features in PyTorch HIRPA."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.torch_hirpa import BaseHIRPA, HIRPAConfig, sleep_step


def _make_input_and_state(config: HIRPAConfig):
    torch.manual_seed(0)
    batch = config.batch_size
    v_0 = torch.randn(batch, config.slot_dimension)
    slots = torch.randn(batch, config.slot_count, config.slot_dimension)
    hebbian = torch.zeros(
        batch, config.slot_count, config.slot_dimension, config.slot_dimension
    )
    return v_0, slots, hebbian


def test_predictive_path_diverges_from_default() -> None:
    # Use a larger init scale so the W_pred contribution is numerically visible
    # after passing through the small subsequent matmul chain.
    base_config = HIRPAConfig(
        slot_dimension=8, slot_count=4, batch_size=2,
        reference_turn_length=4.0, initialization_scale=0.5,
    )
    pc_config = HIRPAConfig(
        slot_dimension=8, slot_count=4, batch_size=2,
        reference_turn_length=4.0, initialization_scale=0.5,
        use_predictive_path=True,
    )
    torch.manual_seed(0)
    base_model = BaseHIRPA(base_config)
    torch.manual_seed(0)
    pc_model = BaseHIRPA(pc_config)
    v_0, slots, _ = _make_input_and_state(base_config)
    _, base_u_0, _, _ = base_model(v_0, slots)
    _, pc_u_0, _, _ = pc_model(v_0, slots)
    assert not torch.allclose(base_u_0, pc_u_0, atol=1e-4)


def test_neuromodulation_gate_produces_modulation_in_unit_interval() -> None:
    config = HIRPAConfig(
        slot_dimension=8, slot_count=4, batch_size=2,
        reference_turn_length=4.0,
        use_predictive_path=True,
        use_neuromodulation_gate=True,
    )
    torch.manual_seed(1)
    model = BaseHIRPA(config)
    v_0, slots, _ = _make_input_and_state(config)
    # Access internal modulation through explicit compute
    _, errors = model._predictive_path_inputs_and_errors(v_0, slots)
    modulation = model._neuromod_modulation(errors, v_0)
    assert (modulation >= 0.0).all()
    assert (modulation <= 1.0).all()
    assert modulation.shape == (config.batch_size, config.slot_count)


def test_hebbian_read_differs_from_default_when_hebbian_nonzero() -> None:
    config = HIRPAConfig(
        slot_dimension=8, slot_count=4, batch_size=2,
        reference_turn_length=4.0, use_hebbian_read=True,
    )
    torch.manual_seed(2)
    model = BaseHIRPA(config)
    v_0, slots, hebbian_zero = _make_input_and_state(config)
    hebbian_nonzero = torch.randn_like(hebbian_zero) * 0.05

    _, u_0_zero, _, _ = model(v_0, slots, hebbian=hebbian_zero)
    _, u_0_nonzero, _, _ = model(v_0, slots, hebbian=hebbian_nonzero)
    assert not torch.allclose(u_0_zero, u_0_nonzero, atol=1e-5)


def test_hebbian_plasticity_writes_nonzero_from_zero_state() -> None:
    config = HIRPAConfig(
        slot_dimension=8, slot_count=4, batch_size=2,
        reference_turn_length=4.0,
        use_hebbian_plasticity=True, use_hebbian_read=True,
    )
    torch.manual_seed(3)
    model = BaseHIRPA(config)
    # Push η up so the rank-1 outer product is visible
    with torch.no_grad():
        model.hebbian_eta_raw_per_slot.fill_(2.0)
    v_0, slots, hebbian_zero = _make_input_and_state(config)
    _, _, _, hebbian_new = model(v_0, slots, hebbian=hebbian_zero)
    assert hebbian_new is not None
    assert hebbian_new.abs().sum() > 0.0


def test_sleep_step_decays_hebbian_and_distills_into_w_v() -> None:
    config = HIRPAConfig(
        slot_dimension=8, slot_count=4, batch_size=2,
        reference_turn_length=4.0, use_hebbian_plasticity=True,
    )
    torch.manual_seed(4)
    model = BaseHIRPA(config)
    _, slots, _ = _make_input_and_state(config)
    hebbian = torch.randn(
        config.batch_size, config.slot_count,
        config.slot_dimension, config.slot_dimension,
    ) * 0.1
    initial_hebbian_norm = hebbian.norm().item()
    initial_w_v_snapshot = model.w_v.detach().clone()

    _, hebbian_after = sleep_step(
        model, slots, hebbian,
        distill_alpha=0.5, hebbian_decay=0.3,
    )

    assert hebbian_after is not None
    assert hebbian_after.norm().item() < initial_hebbian_norm
    assert not torch.allclose(model.w_v, initial_w_v_snapshot, atol=1e-6)


def test_sleep_step_shallow_slot_reset() -> None:
    config = HIRPAConfig(
        slot_dimension=8, slot_count=4, batch_size=2,
        reference_turn_length=4.0, use_hebbian_plasticity=True,
    )
    torch.manual_seed(5)
    model = BaseHIRPA(config)
    slots = torch.randn(
        config.batch_size, config.slot_count, config.slot_dimension
    )
    hebbian = torch.zeros(
        config.batch_size, config.slot_count,
        config.slot_dimension, config.slot_dimension,
    )
    slots_after, _ = sleep_step(
        model, slots, hebbian,
        shallow_slot_count=2, shallow_reset_factor=0.0,
    )
    # First 2 slots fully reset
    assert torch.allclose(
        slots_after[:, :2, :], torch.zeros_like(slots_after[:, :2, :])
    )
    # Last 2 slots unchanged
    assert torch.allclose(slots_after[:, 2:, :], slots[:, 2:, :])


def test_full_feature_stack_runs_and_has_gradient() -> None:
    """Two-turn unroll so Hebbian η participates in the second turn's read.

    Single-turn forward doesn't give η a gradient path — it only matters when
    the updated H from turn 1 feeds into turn 2's Hebbian read. This mirrors
    actual BPTT training over recursive CoT iterations.
    """
    config = HIRPAConfig(
        slot_dimension=8, slot_count=4, batch_size=2,
        reference_turn_length=4.0,
        use_predictive_path=True,
        use_neuromodulation_gate=True,
        use_hebbian_read=True,
        use_hebbian_plasticity=True,
    )
    torch.manual_seed(6)
    model = BaseHIRPA(config)
    v_0, slots, hebbian = _make_input_and_state(config)
    slots_t1, u_0_t1, _, hebbian_t1 = model(v_0, slots, hebbian=hebbian)
    slots_t2, u_0_t2, p_halt_t2, _ = model(u_0_t1, slots_t1, hebbian=hebbian_t1)
    loss = u_0_t2.pow(2).mean() + p_halt_t2.mean()
    loss.backward()
    for parameter_name, parameter_tensor in model.named_parameters():
        assert parameter_tensor.grad is not None, parameter_name
        assert torch.isfinite(parameter_tensor.grad).all(), parameter_name
