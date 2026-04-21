"""PyTest tests for PyTorch HIRPA reference implementation."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.torch_hirpa import BaseHIRPA, HIRPAConfig


@pytest.fixture
def tiny_config() -> HIRPAConfig:
    return HIRPAConfig(
        slot_dimension=8,
        slot_count=4,
        batch_size=2,
        reference_turn_length=8.0,
        initialization_scale=0.02,
    )


def test_forward_output_shapes(tiny_config: HIRPAConfig) -> None:
    torch.manual_seed(0)
    model = BaseHIRPA(tiny_config)
    v_0 = torch.randn(tiny_config.batch_size, tiny_config.slot_dimension)
    slots = torch.zeros(
        tiny_config.batch_size,
        tiny_config.slot_count,
        tiny_config.slot_dimension,
    )
    new_slots, u_0, p_halt, _ = model(v_0, slots)
    assert new_slots.shape == slots.shape
    assert u_0.shape == v_0.shape
    assert p_halt.shape == (tiny_config.batch_size,)


def test_halt_probability_in_unit_interval(tiny_config: HIRPAConfig) -> None:
    torch.manual_seed(1)
    model = BaseHIRPA(tiny_config)
    v_0 = torch.randn(tiny_config.batch_size, tiny_config.slot_dimension)
    slots = torch.zeros(
        tiny_config.batch_size,
        tiny_config.slot_count,
        tiny_config.slot_dimension,
    )
    _, _, p_halt, _ = model(v_0, slots)
    assert (p_halt >= 0.0).all()
    assert (p_halt <= 1.0).all()


def test_gradient_flows_through_all_parameters(tiny_config: HIRPAConfig) -> None:
    torch.manual_seed(2)
    model = BaseHIRPA(tiny_config)
    v_0 = torch.randn(tiny_config.batch_size, tiny_config.slot_dimension)
    slots = torch.zeros(
        tiny_config.batch_size,
        tiny_config.slot_count,
        tiny_config.slot_dimension,
    )
    _, u_0, p_halt, _ = model(v_0, slots)
    # Include both u_0 and p_halt in loss so every parameter has a gradient path
    loss = u_0.pow(2).mean() + p_halt.mean()
    loss.backward()
    for parameter_name, parameter_tensor in model.named_parameters():
        assert parameter_tensor.grad is not None, parameter_name
        assert torch.isfinite(parameter_tensor.grad).all(), parameter_name


def test_turn_length_zero_leaves_slots_unchanged(tiny_config: HIRPAConfig) -> None:
    torch.manual_seed(3)
    model = BaseHIRPA(tiny_config)
    v_0 = torch.randn(tiny_config.batch_size, tiny_config.slot_dimension)
    slots = torch.randn(
        tiny_config.batch_size,
        tiny_config.slot_count,
        tiny_config.slot_dimension,
    )
    new_slots, _, _, _ = model(v_0, slots, turn_length=0.0)
    assert torch.allclose(new_slots, slots, atol=1e-6)


def test_attention_weights_sum_to_one(tiny_config: HIRPAConfig) -> None:
    torch.manual_seed(4)
    model = BaseHIRPA(tiny_config)
    v_0 = torch.randn(tiny_config.batch_size, tiny_config.slot_dimension)
    slots = torch.randn(
        tiny_config.batch_size,
        tiny_config.slot_count,
        tiny_config.slot_dimension,
    )
    attention_weights = model._compute_attention(v_0, slots)
    sums = attention_weights.sum(dim=-1)
    expected = torch.ones_like(sums)
    assert torch.allclose(sums, expected, atol=1e-5)


def test_monotone_gate_bias() -> None:
    config = HIRPAConfig(slot_dimension=4, slot_count=6)
    torch.manual_seed(5)
    model = BaseHIRPA(config)
    with torch.no_grad():
        model.gate_bias_raw.copy_(torch.randn(config.slot_count))
    from src.torch_hirpa.model import cumulative_softplus
    cumulative_bias = cumulative_softplus(model.gate_bias_raw)
    differences = cumulative_bias[1:] - cumulative_bias[:-1]
    assert (differences >= 0.0).all()
