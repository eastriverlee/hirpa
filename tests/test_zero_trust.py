"""Unit tests for Zero-Trust Dual-Door (causality, zero-trust init, MixerLoop, gradients)."""

from __future__ import annotations

import torch

from src.torch_hirpa.cognitive_core import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
    ZeroTrustDualDoorHIRPA,
    local_probe_config,
)


def test_zero_trust_dual_door_init_and_causality() -> None:
    tokenizer = ProtectedByteSubwordTokenizer()
    cfg = local_probe_config(
        local_mixer="deltanet",
        frontend="subword",
        vocab_size=tokenizer.vocab_size,
        model_dimension=64,
        physical_layer_count=4,
        repeat_passes=2,
        full_attention_interval=4,
    )
    for loop_count in (1, 2):
        torch.manual_seed(17)
        model = ZeroTrustDualDoorHIRPA(cfg, mixer_loop_count=loop_count)
        model.eval()
        doors = model.compute_role_doors(torch.tensor([[2, 5, 8]], dtype=torch.long))
        assert doors["trust"].max().item() < 0.20

        tokens_a = torch.randint(0, tokenizer.vocab_size, (2, 28))
        tokens_b = tokens_a.clone()
        tokens_b[:, 16:] = (tokens_b[:, 16:] + 9) % tokenizer.vocab_size
        with torch.no_grad():
            diff = (model(tokens_a) - model(tokens_b))[:, :16].abs().max().item()
        assert diff < 1e-5, f"Causality leak (loop_count={loop_count}): {diff}"


def test_zero_trust_dual_door_gradients_and_unseen_isolation() -> None:
    torch.manual_seed(21)
    tokenizer = ProtectedByteSubwordTokenizer()
    cfg = local_probe_config(
        local_mixer="deltanet",
        frontend="subword",
        vocab_size=tokenizer.vocab_size,
        model_dimension=64,
        physical_layer_count=4,
        repeat_passes=2,
        full_attention_interval=4,
    )
    model = ZeroTrustDualDoorHIRPA(cfg, mixer_loop_count=2, gate_bias_init=-5.5)
    initial_data_trust = model.trust_logits[5].item()
    initial_data_write = model.write_gate_logits[5].item()
    tokens = torch.tensor(
        [[RoleTokenIDs.SPEECH, 97, 98, RoleTokenIDs.OBS, 99, RoleTokenIDs.ANSWER, 100]],
        dtype=torch.long,
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": [model.write_gate_logits, model.trust_logits], "lr": 1e-2, "weight_decay": 0.0},
            {"params": [model.trust_alpha_logit], "lr": 1e-2, "weight_decay": 0.0},
        ]
    )
    logits = model(tokens)
    logits.pow(2).mean().backward()
    for parameter in (model.trust_logits, model.write_gate_logits):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad[2].abs().item() > 0.0
        assert parameter.grad[8].abs().item() > 0.0
        assert parameter.grad[5].item() == 0.0
    optimizer.step()
    assert model.trust_logits[5].item() == initial_data_trust
    assert model.write_gate_logits[5].item() == initial_data_write

    optimizer.zero_grad(set_to_none=True)
    model(tokens).pow(2).mean().backward()
    assert model.trust_alpha_logit.grad is not None
    assert torch.isfinite(model.trust_alpha_logit.grad).all()
    assert model.trust_alpha_logit.grad.abs().item() > 0.0


def test_zero_trust_anchored_floor_prevents_sub_floor_drop() -> None:
    tokenizer = ProtectedByteSubwordTokenizer()
    cfg = local_probe_config(
        local_mixer="deltanet",
        frontend="subword",
        vocab_size=tokenizer.vocab_size,
        model_dimension=64,
        physical_layer_count=4,
        repeat_passes=1,
        full_attention_interval=4,
    )
    model = ZeroTrustDualDoorHIRPA(cfg, gate_bias_init=-3.5, anchored_floor=True)
    with torch.no_grad():
        model.trust_logits[2] = -100.0
        model.trust_logits[8] = 2.0
        model.write_gate_logits[2] = -100.0
        model.write_gate_logits[8] = 2.0
    doors = model.compute_role_doors(torch.tensor([[2, 5, 8]], dtype=torch.long))
    trust = doors["trust"].squeeze().tolist()
    write = doors["write_gate"].squeeze().tolist()
    floor_value = torch.sigmoid(torch.tensor(-3.5)).item()
    assert trust[0] >= floor_value - 1e-6
    assert write[0] >= floor_value - 1e-6
    assert trust[0] < trust[1] < trust[2]
    assert trust[1] / trust[0] < 1.10
    assert write[1] / write[0] < 1.10
