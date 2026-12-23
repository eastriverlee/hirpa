"""Tests for Tier 1 bug fixes and Path A / Path B / Path C components."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

import random

from scripts.analyze_muse_glimmer import run_self_test as muse_self_test
from scripts.infer_fractal import detokenize, feed_prompt
from src.torch_hirpa import BaseHIRPA, HIRPAConfig, sleep_step
from src.torch_hirpa.cognitive_core import (
    AdaptiveProposerState,
    EggrollConfig,
    HIRPAv2,
    HybridCognitiveCore,
    ProtectedByteSubwordTokenizer,
    eggroll_es_step,
    hirpa_v2_full_config,
    local_probe_config,
    path_b_dn_8x4_config,
    path_b_dn_12x3_config,
    path_b_swa_16x2_config,
    path_b_unshared_32l_config,
    self_play_step,
)
from src.torch_hirpa.cognitive_core.eggroll import eligible_matrix_parameters
from src.torch_hirpa.cognitive_core.benchmarks import (
    build_falsification_dataset,
    decompose_hangul_jamo,
)
from src.torch_hirpa.cognitive_core.frontend import RoleTokenIDs, compute_dynamic_boundaries
from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.fractal import FractalHIRPA


def test_feed_prompt_preserves_trailing_partial_bytes() -> None:
    torch.manual_seed(0)
    config = HIRPAConfig(
        slot_dimension=16, slot_count=4, batch_size=1, vocab_size=256
    )
    model = FractalHIRPA(config, shared=True)
    embedding = TiedCharacterEmbedding(vocab_size=256, slot_dimension=16)

    prompt_full = list(b"Once upon a time there was a little girl named")
    prompt_trunc = prompt_full[:40]
    _, u0_full = feed_prompt(model, embedding, prompt_full, chunk_size=8, device=torch.device("cpu"))
    _, u0_trunc = feed_prompt(model, embedding, prompt_trunc, chunk_size=8, device=torch.device("cpu"))
    assert not torch.allclose(u0_full, u0_trunc, atol=1e-6)
    assert detokenize([65, 300, -5]) == "A\ufffd\x00"


def test_sleep_step_transposes_hebbian_into_w_v() -> None:
    config = HIRPAConfig(
        slot_dimension=4, slot_count=2, batch_size=1, use_hebbian_plasticity=True
    )
    model = BaseHIRPA(config)
    with torch.no_grad():
        model.w_v.zero_()
    slots = torch.zeros(1, 2, 4)
    hebbian = torch.zeros(1, 2, 4, 4)
    hebbian[0, 0, 1, 3] = 2.0
    hebbian[0, 1, 1, 3] = 2.0
    sleep_step(model, slots, hebbian, distill_alpha=1.0, hebbian_decay=0.5)
    assert math.isclose(model.w_v[3, 1].item(), 2.0, abs_tol=1e-6)
    assert math.isclose(model.w_v[1, 3].item(), 0.0, abs_tol=1e-6)


def test_protected_tokenizer_roundtrip_and_dynamic_boundaries() -> None:
    sample = "<data>daxil=red.<speech>안녕 한글!<answer>red<EOS>"
    tokenizer = ProtectedByteSubwordTokenizer.train_from_texts([sample] * 3, target_vocab_size=280)
    encoded = tokenizer.encode(sample)
    assert RoleTokenIDs.DATA in encoded
    assert RoleTokenIDs.SPEECH in encoded
    assert RoleTokenIDs.ANSWER in encoded
    assert RoleTokenIDs.EOS in encoded
    assert tokenizer.decode(encoded) == sample

    raw_ids = torch.tensor([ProtectedByteSubwordTokenizer().encode(sample)], dtype=torch.long)
    boundaries = compute_dynamic_boundaries(raw_ids)
    assert bool(boundaries[0, 0].item()) is True
    assert boundaries.sum().item() > 4


def test_path_a_hirpa_v2_forward_and_dual_door_override() -> None:
    torch.manual_seed(1)
    cfg = local_probe_config(
        local_mixer="deltanet",
        frontend="byte_patch",
        vocab_size=280,
        model_dimension=64,
        physical_layer_count=4,
        repeat_passes=2,
        macro_slot_count=4,
        control_bus_dimension=16,
    )
    model = HIRPAv2(cfg)
    tokens = torch.tensor(
        [[RoleTokenIDs.SPEECH, 97, 98, RoleTokenIDs.OBS, 99, 100, RoleTokenIDs.ANSWER, 101]]
    )
    logits, aux = model(tokens, return_aux=True)
    assert logits.shape == (1, 8, 280)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(aux["surprise_loss"])
    assert logits.abs().max().item() <= cfg.final_logit_softcap + 1e-4

    # Check dual-door separation: <obs> (kind=8) boosts m_copy vs <data> (kind=5) and <speech> (kind=2)
    kind_obs = torch.full((1, 4), 8, dtype=torch.long)
    kind_data = torch.full((1, 4), 5, dtype=torch.long)
    kind_speech = torch.full((1, 4), 2, dtype=torch.long)
    dummy_input = torch.randn(1, 4, 64)
    _, mw_obs, mdn_obs, mc_obs, _, _ = model._compute_control_and_gates(dummy_input, kind_obs)
    _, _mw_data, _mdn_data, mc_data, _, _ = model._compute_control_and_gates(dummy_input, kind_data)
    _, mw_sp, mdn_sp, mc_sp, _, _ = model._compute_control_and_gates(dummy_input, kind_speech)
    assert mc_obs.mean().item() > mc_sp.mean().item()
    assert mc_obs.mean().item() > mc_data.mean().item()
    assert mw_obs.mean().item() < mw_sp.mean().item()
    assert mdn_obs.mean().item() >= 0.99


def test_path_b_deltanet_and_swa_forward() -> None:
    torch.manual_seed(2)
    for mixer in ("deltanet", "swa"):
        cfg = local_probe_config(
            local_mixer=mixer,
            frontend="subword",
            vocab_size=280,
            model_dimension=64,
            physical_layer_count=4,
            repeat_passes=2,
            hyper_connection_lanes=2,
        )
        model = HybridCognitiveCore(cfg)
        tokens = torch.randint(0, 280, (2, 12))
        logits = model(tokens)
        assert logits.shape == (2, 12, 280)
        assert torch.isfinite(logits).all()
        assert logits.abs().max().item() <= cfg.final_logit_softcap + 1e-4


def test_full_preset_parameter_budgets() -> None:
    # Verify architectural scale presets instantiate cleanly on meta device.
    with torch.device("meta"):
        assert 450e6 < HIRPAv2(hirpa_v2_full_config("byte_patch")).parameter_count() < 475e6
        assert 495e6 < HIRPAv2(hirpa_v2_full_config("subword")).parameter_count() < 515e6
        assert 465e6 < HybridCognitiveCore(path_b_dn_8x4_config()).parameter_count() < 485e6
        assert 660e6 < HybridCognitiveCore(path_b_dn_12x3_config()).parameter_count() < 690e6
        assert 755e6 < HybridCognitiveCore(path_b_swa_16x2_config()).parameter_count() < 785e6
        assert 880e6 < HybridCognitiveCore(path_b_unshared_32l_config()).parameter_count() < 910e6


def test_benchmarks_and_muse_self_test() -> None:
    dataset = build_falsification_dataset(count_per_task=2, seed=7, distractor_chars=32)
    assert len(dataset) == 8
    assert decompose_hangul_jamo("한글") == "ㅎㅏㄴㄱㅡㄹ"
    report = muse_self_test()
    assert report["stage_c3_prompt_count"] == 3
    assert math.isfinite(report["mlp_cov_svd_30pct"]["relative_output_error"])


def test_hirpa_v2_pure_non_attention_preset_and_forward() -> None:
    pure_full = hirpa_v2_full_config("byte_patch", full_attention_interval=0)
    with torch.device("meta"):
        pure_model = HIRPAv2(pure_full)
        assert all(not block.is_full_attention for block in pure_model.blocks)
        assert pure_model.parameter_count() > 450e6

    cfg = local_probe_config(
        local_mixer="deltanet", frontend="byte_patch", vocab_size=280,
        model_dimension=64, physical_layer_count=4, repeat_passes=2,
        macro_slot_count=4, control_bus_dimension=16, full_attention_interval=0,
    )
    model = HIRPAv2(cfg)
    assert all(not block.is_full_attention for block in model.blocks)
    logits = model(torch.randint(0, 280, (1, 10)))
    assert logits.shape == (1, 10, 280)
    assert torch.isfinite(logits).all()


def test_option4_self_play_adapts_difficulty_and_updates_weights() -> None:
    torch.manual_seed(3)
    rng = random.Random(3)
    tokenizer = ProtectedByteSubwordTokenizer()
    cfg = local_probe_config(
        local_mixer="deltanet", frontend="byte_patch", vocab_size=tokenizer.vocab_size,
        model_dimension=64, physical_layer_count=2, repeat_passes=1,
        macro_slot_count=2, control_bus_dimension=16, full_attention_interval=0,
    )
    model = HIRPAv2(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    proposer = AdaptiveProposerState(distractor_chars=32)

    proposer.update({"nonce_retention": [1.0, 1.0, 1.0]})
    proposer.update({"nonce_retention": [1.0, 1.0, 1.0]})
    assert proposer.distractor_chars > 32
    proposer.update({"nonce_retention": [0.0, 0.0, 0.0]})
    proposer.update({"nonce_retention": [0.0, 0.0, 0.0]})
    proposer.update({"nonce_retention": [0.0, 0.0, 0.0]})
    proposer.update({"nonce_retention": [0.0, 0.0, 0.0]})
    assert proposer.distractor_chars < 48

    metrics = self_play_step(
        model, optimizer, tokenizer, proposer,
        batch_size=4, rng=rng, device=torch.device("cpu"), surprise_weight=0.01,
    )
    assert math.isfinite(metrics.loss)
    assert math.isfinite(metrics.surprise_loss)
    assert 0.0 <= metrics.exact_match <= 1.0


def test_eggroll_lite_excludes_embeddings_and_improves_toy_objective() -> None:
    torch.manual_seed(4)
    cfg = local_probe_config(
        local_mixer="swa", frontend="subword", vocab_size=280,
        model_dimension=32, physical_layer_count=2, repeat_passes=1,
        hyper_connection_lanes=1, full_attention_interval=2,
    )
    model = HybridCognitiveCore(cfg)
    assert model.embedding is not None
    eligible = dict(eligible_matrix_parameters(model))
    assert not any("embedding" in name or "lm_head" in name for name in eligible)
    emb_snapshot = model.embedding.weight.detach().clone()
    target_param_name, target_param = next(iter(eligible.items()))
    param_snapshot = target_param.detach().clone()

    def toy_fitness(candidate: torch.nn.Module) -> float:
        # Simple deterministic concave proxy over the chosen matrix norm.
        for name, param in candidate.named_parameters():
            if name == target_param_name:
                return float(-((param - 0.1).pow(2).mean().item()))
        return 0.0

    initial = toy_fitness(model)
    for step in range(10):
        metrics = eggroll_es_step(
            model, toy_fitness,
            EggrollConfig(rank=4, population_pairs=16, sigma=0.01, learning_rate=0.01, seed=step),
        )
        assert math.isfinite(metrics.base_fitness)
    assert torch.equal(model.embedding.weight, emb_snapshot)
    assert not torch.allclose(target_param, param_snapshot)
    assert toy_fitness(model) > initial


def test_gated_deltanet_chunkwise_matches_sequential_exactly() -> None:
    from src.torch_hirpa.cognitive_core.layers import GatedDeltaNetLayer

    torch.manual_seed(11)
    cfg = local_probe_config(
        local_mixer="deltanet", frontend="subword", vocab_size=280,
        model_dimension=64, physical_layer_count=1, repeat_passes=1,
    )
    layer = GatedDeltaNetLayer(cfg)
    query = torch.nn.functional.normalize(torch.randn(2, 75, 2, 32), dim=-1)
    key = torch.nn.functional.normalize(torch.randn(2, 75, 2, 32), dim=-1)
    value = torch.randn(2, 75, 2, 32)
    alpha = torch.sigmoid(torch.randn(2, 75, 2) + 1.0)
    beta = torch.sigmoid(torch.randn(2, 75, 2))
    init_state = torch.randn(2, 2, 32, 32) * 0.1

    seq_out, seq_state = layer._forward_sequential(query, key, value, alpha, beta, init_state)
    chk_out, chk_state = layer._forward_chunkwise(
        query, key, value, alpha, beta, init_state, chunk_size=32
    )
    assert (seq_out - chk_out).abs().max().item() < 1e-4
    assert (seq_state - chk_state).abs().max().item() < 1e-4

    # Backward gradient equivalence check.
    seq_loss = seq_out.pow(2).mean()
    q_chk = query.detach().requires_grad_(True)
    q_seq = query.detach().requires_grad_(True)
    o_seq, _ = layer._forward_sequential(q_seq, key, value, alpha, beta, init_state)
    o_chk, _ = layer._forward_chunkwise(q_chk, key, value, alpha, beta, init_state, chunk_size=32)
    o_seq.pow(2).mean().backward()
    o_chk.pow(2).mean().backward()
    assert (q_seq.grad - q_chk.grad).abs().max().item() < 1e-4
