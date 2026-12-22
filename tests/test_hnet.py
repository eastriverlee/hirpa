"""Unit tests for H-Net + ATDC tokenizer-free hierarchical wrapper."""

from __future__ import annotations

import torch

from src.torch_hirpa.cognitive_core import (
    HNetHIRPA,
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
    compute_atdc_ratio_loss,
    local_probe_config,
    parallel_causal_ema,
)
from src.torch_hirpa.cognitive_core.hnet import build_byte_bit_table


def _sequential_causal_ema(
    chunk_states: torch.Tensor, chunk_probs: torch.Tensor
) -> torch.Tensor:
    outputs: list[torch.Tensor] = []
    state = chunk_probs[:, 0:1].unsqueeze(-1) * chunk_states[:, 0:1, :]
    outputs.append(state)
    for index in range(1, chunk_states.shape[1]):
        prob = chunk_probs[:, index : index + 1].unsqueeze(-1)
        state = prob * chunk_states[:, index : index + 1, :] + (1.0 - prob) * state
        outputs.append(state)
    return torch.cat(outputs, dim=1)


def test_parallel_causal_ema_matches_sequential_forward_and_backward() -> None:
    torch.manual_seed(0)
    states_parallel = torch.randn(3, 19, 16, requires_grad=True)
    probs_parallel = torch.rand(3, 19, requires_grad=True)
    probs_parallel.data[:, 0] = 1.0

    states_seq = states_parallel.detach().clone().requires_grad_(True)
    probs_seq = probs_parallel.detach().clone().requires_grad_(True)

    out_parallel = parallel_causal_ema(states_parallel, probs_parallel)
    out_seq = _sequential_causal_ema(states_seq, probs_seq)
    assert torch.allclose(out_parallel, out_seq, atol=1e-5, rtol=1e-5)

    weight = torch.randn_like(out_parallel)
    (out_parallel * weight).sum().backward()
    (out_seq * weight).sum().backward()
    assert states_parallel.grad is not None and states_seq.grad is not None
    assert probs_parallel.grad is not None and probs_seq.grad is not None
    assert torch.allclose(states_parallel.grad, states_seq.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(probs_parallel.grad, probs_seq.grad, atol=1e-4, rtol=1e-4)


def test_atdc_ratio_loss_equilibrium_and_signs() -> None:
    def slope_at(hard_fraction: float, target_ratio: float) -> float:
        soft = torch.full((2, 101), 0.5, requires_grad=True)
        hard = torch.zeros(2, 101, dtype=torch.bool)
        hard[:, 0] = True
        active_count = int(round(hard_fraction * 100))
        if active_count > 0:
            hard[:, 1 : 1 + active_count] = True
        loss = compute_atdc_ratio_loss(soft, hard, target_ratio=target_ratio)
        loss.backward()
        assert soft.grad is not None
        return float(soft.grad[:, 1:].sum().item())

    assert abs(slope_at(0.33, 3.0) - (3.0 * 0.33 - 1.0)) < 1e-4
    assert slope_at(0.6, 3.0) > 0.0
    assert slope_at(0.1, 3.0) < 0.0
    assert slope_at(0.5, 1.0) < 0.0
    assert abs(slope_at(1.0, 1.0)) < 1e-5


def test_byte_bit_table_encodes_bytes_and_zeros_specials() -> None:
    table = build_byte_bit_table(268)
    expected_a5 = torch.tensor([1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0])
    assert torch.equal(table[0xA5], expected_a5)
    assert torch.equal(table[0], torch.full((8,), -1.0))
    assert torch.equal(table[RoleTokenIDs.DATA], torch.zeros(8))


def test_hnet_strictly_causal_with_and_without_bits() -> None:
    tokenizer = ProtectedByteSubwordTokenizer()
    for use_bits in (False, True):
        torch.manual_seed(7)
        cfg = local_probe_config(
            local_mixer="deltanet",
            frontend="subword",
            vocab_size=tokenizer.vocab_size,
            model_dimension=64,
            physical_layer_count=4,
            repeat_passes=2,
            macro_slot_count=4,
            control_bus_dimension=16,
            full_attention_interval=4,
        )
        model = HNetHIRPA(cfg, use_bit_features=use_bits, target_ratio=3.0)
        model.eval()
        tokens_a = torch.randint(0, tokenizer.vocab_size, (2, 29))
        tokens_b = tokens_a.clone()
        tokens_b[:, 17:] = (tokens_b[:, 17:] + 13) % tokenizer.vocab_size
        with torch.no_grad():
            logits_a = model(tokens_a)
            logits_b = model(tokens_b)
        diff = (logits_a[:, :17] - logits_b[:, :17]).abs().max().item()
        assert diff < 1e-5, f"Causality leak (use_bits={use_bits}): max diff {diff}"


def test_hnet_gradient_flow_and_edge_lengths() -> None:
    torch.manual_seed(11)
    tokenizer = ProtectedByteSubwordTokenizer()
    cfg = local_probe_config(
        local_mixer="deltanet",
        frontend="subword",
        vocab_size=tokenizer.vocab_size,
        model_dimension=64,
        physical_layer_count=4,
        repeat_passes=2,
        macro_slot_count=4,
        control_bus_dimension=16,
        full_attention_interval=4,
    )
    model = HNetHIRPA(cfg, use_bit_features=True, target_ratio=3.0)

    short_tokens = torch.tensor([[65]])
    short_logits, short_aux = model(short_tokens, return_aux=True, current_target_ratio=1.0)
    assert short_logits.shape == (1, 1, tokenizer.vocab_size)
    assert torch.isfinite(short_logits).all()
    assert torch.isfinite(short_aux["ratio_loss"])

    ragged_tokens = torch.randint(1, tokenizer.vocab_size, (2, 25))
    ragged_tokens[0, 12:] = RoleTokenIDs.PAD
    logits, aux = model(ragged_tokens, return_aux=True, current_target_ratio=3.0)
    loss = logits.pow(2).mean() + 0.03 * aux["ratio_loss"] + 0.01 * aux["surprise_loss"]
    loss.backward()

    for parameter in (
        model.router_q.weight,
        model.router_k.weight,
        model.local_skip_logit,
        model.bit_gate,
    ):
        assert parameter is not None
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum().item() > 0.0

    assert model.inner_core.embedding is model.embedding
