"""Unit tests for Surprisal-Native HIRPA (SN-HIRPA) and vectorized infer_kind_ids."""

from __future__ import annotations

import torch

from src.torch_hirpa.cognitive_core import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
    SurprisalNativeHIRPA,
    local_probe_config,
    sn_hirpa_full_config,
)
from src.torch_hirpa.cognitive_core.frontend import infer_kind_ids


def _reference_infer_kind_ids(token_ids: torch.Tensor) -> torch.Tensor:
    rows: list[list[int]] = []
    for row in token_ids.tolist():
        active = 0
        mapped: list[int] = []
        for token_id in row:
            new_kind = RoleTokenIDs.kind_id_for_token(token_id)
            if new_kind != 0:
                active = new_kind
            mapped.append(active)
        rows.append(mapped)
    return torch.tensor(rows, dtype=token_ids.dtype, device=token_ids.device)


def test_vectorized_infer_kind_ids_matches_reference() -> None:
    sample = torch.tensor(
        [
            [65, 66, 67, RoleTokenIDs.DATA, 68, RoleTokenIDs.OBS, 69, RoleTokenIDs.ANSWER, 49],
            [RoleTokenIDs.SPEECH, RoleTokenIDs.THOUGHT, 70, 71, 72, RoleTokenIDs.ACTION, 73, 74, 75],
            [10, 20, 30, 40, 50, 60, 70, 80, 90],
        ],
        dtype=torch.long,
    )
    assert torch.equal(infer_kind_ids(sample), _reference_infer_kind_ids(sample))


def test_sn_hirpa_strictly_causal_with_and_without_bits() -> None:
    tokenizer = ProtectedByteSubwordTokenizer()
    for use_bits in (False, True):
        torch.manual_seed(5)
        cfg = local_probe_config(
            local_mixer="deltanet",
            frontend="subword",
            vocab_size=tokenizer.vocab_size,
            model_dimension=64,
            physical_layer_count=4,
            repeat_passes=2,
            full_attention_interval=4,
        )
        model = SurprisalNativeHIRPA(cfg, byte_dimension=32, use_bit_features=use_bits)
        model.eval()
        tokens_a = torch.randint(0, tokenizer.vocab_size, (2, 33))
        tokens_b = tokens_a.clone()
        tokens_b[:, 19:] = (tokens_b[:, 19:] + 17) % tokenizer.vocab_size
        with torch.no_grad():
            logits_a = model(tokens_a)
            logits_b = model(tokens_b)
        diff = (logits_a[:, :19] - logits_b[:, :19]).abs().max().item()
        assert diff < 1e-5, f"Causality leak (use_bits={use_bits}): max diff {diff}"


def test_sn_hirpa_zero_init_bit_gate_matches_no_bits_exactly() -> None:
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
    torch.manual_seed(13)
    model_plain = SurprisalNativeHIRPA(cfg, byte_dimension=32, use_bit_features=False)
    torch.manual_seed(13)
    model_bits = SurprisalNativeHIRPA(cfg, byte_dimension=32, use_bit_features=True)
    model_bits.load_state_dict(model_plain.state_dict(), strict=False)
    model_plain.eval()
    model_bits.eval()
    tokens = torch.randint(0, tokenizer.vocab_size, (2, 24))
    with torch.no_grad():
        diff = (model_plain(tokens) - model_bits(tokens)).abs().max().item()
    assert diff < 1e-6


def test_sn_hirpa_edge_lengths_and_gradients() -> None:
    torch.manual_seed(19)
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
    model = SurprisalNativeHIRPA(cfg, byte_dimension=32, use_bit_features=True)

    short_logits, short_aux = model(torch.tensor([[65]]), return_aux=True)
    assert short_logits.shape == (1, 1, tokenizer.vocab_size)
    assert torch.isfinite(short_logits).all()
    assert torch.isfinite(short_aux["byte_pc_loss"])

    ragged_tokens = torch.randint(1, tokenizer.vocab_size, (2, 31))
    ragged_tokens[0, 14:] = RoleTokenIDs.PAD
    logits, aux = model(ragged_tokens, return_aux=True)
    loss = logits.pow(2).mean() + 0.5 * aux["byte_pc_loss"]
    loss.backward()

    for parameter in (
        model.byte_embedding.weight,
        model.byte_to_core.weight,
        model.core_to_byte.weight,
        model.local_skip_logit,
        model.bit_gate,
    ):
        assert parameter is not None
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum().item() > 0.0
    assert aux["compression_ratio"].item() >= 1.0


def test_sn_hirpa_flushes_chunk_on_role_boundary() -> None:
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
    model = SurprisalNativeHIRPA(cfg, byte_dimension=32, max_chunk_len=8, surprisal_margin=10.0)
    tokens = torch.tensor(
        [[RoleTokenIDs.DATA, 97, 98, 99, RoleTokenIDs.ANSWER, 49, RoleTokenIDs.OBS, 50]],
        dtype=torch.long,
    )
    surprisal = torch.zeros_like(tokens, dtype=torch.float32)
    valid_mask = tokens != RoleTokenIDs.PAD
    close_mask = model._compute_close_mask(tokens, surprisal, valid_mask)
    assert bool(close_mask[0, 4].item()) is True
    assert bool(close_mask[0, 6].item()) is True
    assert bool(close_mask[0, 1].item()) is False

    static_model = SurprisalNativeHIRPA(
        cfg, byte_dimension=32, max_chunk_len=8, surprisal_margin=10.0, static_buffer=True
    )
    static_model.load_state_dict(model.state_dict())
    model.eval()
    static_model.eval()
    with torch.no_grad():
        diff = (model(tokens) - static_model(tokens)).abs().max().item()
    assert diff < 1e-6


def test_sn_hirpa_full_preset_budget() -> None:
    cfg = sn_hirpa_full_config()
    with torch.device("meta"):
        model = SurprisalNativeHIRPA(cfg)
    total_params = model.parameter_count()
    shell_params = (
        sum(p.numel() for p in model.byte_embedding.parameters())
        + sum(p.numel() for p in model.byte_encoder.parameters())
        + sum(p.numel() for p in model.byte_decoder.parameters())
        + sum(p.numel() for p in model.pc_norm.parameters())
        + sum(p.numel() for p in model.decoder_norm.parameters())
    )
    assert 400_000_000 < total_params < 550_000_000, f"Unexpected SN-HIRPA params: {total_params}"
    assert shell_params / total_params < 0.08, (
        f"Byte shell too large: {shell_params} / {total_params}"
    )

