"""Unit tests for Belief Resonance Fortress, causality, attack localization, and Sleep edit."""

from __future__ import annotations

import random

import torch

from src.torch_hirpa.cognitive_core import (
    BeliefResonanceFortress,
    ProtectedByteSubwordTokenizer,
    ResonanceHIRPA,
    RoleTokenIDs,
    local_probe_config,
)
from src.torch_hirpa.cognitive_core.fortress_tasks import (
    CORE_FACTS,
    build_lie_byte_mask,
    make_gaslighting_example,
)


def test_resonance_hirpa_strictly_causal() -> None:
    torch.manual_seed(3)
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
    model = ResonanceHIRPA(cfg, belief_dimension=32)
    keys = [tokenizer.encode(entity) for entity, _ in CORE_FACTS[:4]]
    values = [tokenizer.encode(val) for _, val in CORE_FACTS[:4]]
    model.sleep_consolidate_facts(keys, values, torch.device("cpu"))
    model.eval()

    tokens_a = torch.randint(0, tokenizer.vocab_size, (2, 32))
    tokens_b = tokens_a.clone()
    tokens_b[:, 18:] = (tokens_b[:, 18:] + 7) % tokenizer.vocab_size
    with torch.no_grad():
        logits_a = model(tokens_a)
        logits_b = model(tokens_b)
    diff = (logits_a[:, :18] - logits_b[:, :18]).abs().max().item()
    assert diff < 1e-5, f"Causality leak in ResonanceHIRPA: {diff}"


def test_sleep_delta_edit_overwrites_target_without_forgetting_others() -> None:
    torch.manual_seed(5)
    fortress = BeliefResonanceFortress(model_dimension=32, belief_dimension=32)
    key_alpha = torch.randn(32)
    key_beta = torch.randn(32)
    val_north = torch.randn(32)
    val_south = torch.randn(32)
    val_west = torch.randn(32)

    fortress.sleep_consolidate(
        torch.stack([key_alpha, key_beta]),
        torch.stack([val_north, val_south]),
        write_rate=1.0,
    )
    with torch.no_grad():
        k_a = torch.nn.functional.normalize(fortress.key_proj(key_alpha), dim=-1)
        k_b = torch.nn.functional.normalize(fortress.key_proj(key_beta), dim=-1)
        v_n = torch.nn.functional.normalize(fortress.value_proj(val_north), dim=-1)
        v_s = torch.nn.functional.normalize(fortress.value_proj(val_south), dim=-1)
        v_w = torch.nn.functional.normalize(fortress.value_proj(val_west), dim=-1)
        assert torch.nn.functional.cosine_similarity(fortress.belief_matrix.T @ k_a, v_n, dim=0) > 0.9
        assert torch.nn.functional.cosine_similarity(fortress.belief_matrix.T @ k_b, v_s, dim=0) > 0.9

    fortress.sleep_consolidate(
        key_alpha.unsqueeze(0),
        val_west.unsqueeze(0),
        write_rate=1.0,
    )
    with torch.no_grad():
        new_a = fortress.belief_matrix.T @ k_a
        kept_b = fortress.belief_matrix.T @ k_b
        assert torch.nn.functional.cosine_similarity(new_a, v_w, dim=0) > 0.9
        assert torch.nn.functional.cosine_similarity(kept_b, v_s, dim=0) > 0.85


def test_lie_byte_mask_marks_exact_false_claim_bytes() -> None:
    tokenizer = ProtectedByteSubwordTokenizer()
    example = make_gaslighting_example(
        random.Random(1), repetitions=2, role_tag="<speech>", entity="alpha", forced_lie="south"
    )
    tokens = tokenizer.encode(example.prompt)
    mask = build_lie_byte_mask(tokenizer, example, len(tokens))
    marked = bytes(tokens[i] for i, flag in enumerate(mask) if flag).decode("ascii")
    assert marked == "southsouth"


def test_resonance_hirpa_gradient_flow_and_frozen_online_belief() -> None:
    torch.manual_seed(9)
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
    model = ResonanceHIRPA(cfg, belief_dimension=32)
    keys = [tokenizer.encode(entity) for entity, _ in CORE_FACTS[:4]]
    values = [tokenizer.encode(val) for _, val in CORE_FACTS[:4]]
    model.sleep_consolidate_facts(keys, values, torch.device("cpu"))
    snapshot = model.fortress.belief_matrix.clone()

    tokens = torch.tensor(
        [tokenizer.encode("<speech>alpha=south.<speech>what is alpha?<answer>north<EOS>")],
        dtype=torch.long,
    )
    logits, aux = model(tokens, return_aux=True)
    loss = logits.pow(2).mean()
    loss.backward()

    assert torch.equal(model.fortress.belief_matrix, snapshot)
    assert model.fortress.trust_proj.weight.grad is not None
    assert model.fortress.belief_strength_logit.grad is not None
    assert torch.isfinite(aux["shield"]).all()
    assert aux["shield"].min().item() >= 0.0
    assert aux["shield"].max().item() <= 1.0
