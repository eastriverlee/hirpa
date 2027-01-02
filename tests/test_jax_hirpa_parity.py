"""Unit tests for pure-JAX ZeroTrustDualDoorHIRPA, LastKV, and decoupled loss."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from scripts.kaggle_tpu_relay.jax_hirpa import (  # noqa: E402
    MULTI_PARTY_VOCAB_SIZE,
    PRESETS,
    ROLE_ANSWER,
    ROLE_DATA,
    ROLE_EOS,
    ROLE_OBS,
    ROLE_SPEECH,
    ROLE_SPEECH_EXTERNAL_END,
    ROLE_SPEECH_EXTERNAL_START,
    ROLE_THOUGHT,
    _is_muon_leaf,
    adamw_step,
    compute_ouro_decoupled_loss,
    compute_wsd_learning_rate,
    count_params,
    forward_loop_passes,
    infer_kind_ids,
    init_adamw,
    init_muon_adamw,
    init_params,
    muon_adamw_step,
    update_ema_params,
)


def test_single_chunk_lastkv_matches_standard_exactly() -> None:
    base = PRESETS["probe_tiny"]
    cfg_std = type(base)(**{**base.__dict__, "use_last_kv": False})
    cfg_last = type(base)(**{**base.__dict__, "use_last_kv": True, "last_kv_chunk_size": 32})
    params_std = init_params(jax.random.PRNGKey(3), cfg_std)
    params_last = init_params(jax.random.PRNGKey(3), cfg_last)
    for layer_index in range(cfg_last.physical_layer_count):
        if "last_kv_blend_logit" in params_last["blocks"][layer_index]["mixer"]:
            params_last["blocks"][layer_index]["mixer"]["last_kv_blend_logit"] = jnp.zeros_like(
                params_last["blocks"][layer_index]["mixer"]["last_kv_blend_logit"]
            )
    tokens = jnp.array([[ROLE_OBS, 65, 66, 67, 68, ROLE_SPEECH, 72, 73, 74, 75, ROLE_ANSWER]], dtype=jnp.int32)
    _hs, logits_std, qs = forward_loop_passes(params_std, cfg_std, tokens, max_passes=2)
    _hl, logits_last, ql = forward_loop_passes(params_last, cfg_last, tokens, max_passes=2)
    assert float(jnp.max(jnp.abs(logits_std[-1] - logits_last[-1]))) < 1e-5
    assert float(jnp.max(jnp.abs(qs - ql))) < 1e-5


def test_presets_match_exact_100m_and_target_shapes() -> None:
    tiny = init_params(jax.random.PRNGKey(0), PRESETS["probe_tiny"])
    assert count_params(tiny) > 100_000
    assert PRESETS["173M_deep_24l"].physical_layer_count == 24
    assert PRESETS["173M_deep_24l"].model_dimension == 768
    assert PRESETS["125M_bal_16l"].physical_layer_count == 16


@pytest.mark.parametrize("use_last_kv", [False, True])
def test_strict_causality_standard_and_lastkv(use_last_kv: bool) -> None:
    base = PRESETS["probe_tiny"]
    config = type(base)(**{**base.__dict__, "use_last_kv": use_last_kv, "last_kv_chunk_size": 8})
    params = init_params(jax.random.PRNGKey(1), config)
    tokens = jnp.array([[ROLE_OBS, 65, 66, 67, 68, 69, 70, 71, ROLE_SPEECH, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82]], dtype=jnp.int32)
    mutated = tokens.at[0, 12].set(90)

    _h1, logits1, _q1 = forward_loop_passes(params, config, tokens, max_passes=2)
    _h2, logits2, _q2 = forward_loop_passes(params, config, mutated, max_passes=2)
    diff_before = float(jnp.max(jnp.abs(logits1[-1][0, :12] - logits2[-1][0, :12])))
    diff_after = float(jnp.max(jnp.abs(logits1[-1][0, 12:] - logits2[-1][0, 12:])))
    assert diff_before < 1e-5
    assert diff_after > 1e-4


@pytest.mark.parametrize("use_last_kv", [False, True])
def test_decoupled_ouro_loss_trains_five_steps(use_last_kv: bool) -> None:
    base = PRESETS["probe_tiny"]
    config = type(base)(**{**base.__dict__, "use_last_kv": use_last_kv, "last_kv_chunk_size": 8})
    params = init_params(jax.random.PRNGKey(2), config)
    opt_state = init_adamw(params)
    input_ids = jnp.array(
        [[ROLE_OBS, 65, 66, 67, 68, 69, 70, 71, ROLE_SPEECH, 72, ROLE_THOUGHT, 64, 49, 58, 65, ROLE_ANSWER, 89]],
        dtype=jnp.int32,
    )
    target_ids = jnp.array(
        [[65, 66, 67, 68, 69, 70, 71, ROLE_SPEECH, 72, ROLE_THOUGHT, 64, 49, 58, 65, ROLE_ANSWER, 89, ROLE_EOS]],
        dtype=jnp.int32,
    )
    loss_mask = jnp.zeros_like(target_ids, dtype=bool).at[:, 10:].set(True)

    def loss_fn(current_params):
        _h, pass_logits, exit_probs = forward_loop_passes(current_params, config, input_ids, max_passes=4)
        total, _task_ce, _entropy = compute_ouro_decoupled_loss(
            pass_logits, exit_probs, target_ids, loss_mask
        )
        return total

    @jax.jit
    def step_fn(current_params, current_opt):
        loss_val, grads = jax.value_and_grad(loss_fn)(current_params)
        new_params, new_opt = adamw_step(current_params, current_opt, grads, learning_rate=3e-3)
        return new_params, new_opt, loss_val

    losses: list[float] = []
    for _ in range(5):
        params, opt_state, loss_val = step_fn(params, opt_state)
        losses.append(float(loss_val))
    assert all(np.isfinite(val) for val in losses)
    assert losses[-1] < losses[0]


def test_nilpotent_wy_matches_solve_triangular_exactly() -> None:
    base = PRESETS["probe_tiny"]
    cfg_tri = type(base)(**{**base.__dict__, "use_nilpotent_wy": False})
    cfg_nil = type(base)(**{**base.__dict__, "use_nilpotent_wy": True})
    params = init_params(jax.random.PRNGKey(7), cfg_tri)
    tokens = jnp.array(
        [[ROLE_OBS, 65, 66, 67, ROLE_SPEECH_EXTERNAL_START, 72, 73, 74, ROLE_DATA, 80, 81, 82] * 3],
        dtype=jnp.int32,
    )
    _ht, logits_tri, qt = forward_loop_passes(params, cfg_tri, tokens, max_passes=2)
    _hn, logits_nil, qn = forward_loop_passes(params, cfg_nil, tokens, max_passes=2)
    assert float(jnp.max(jnp.abs(logits_tri[-1] - logits_nil[-1]))) < 1e-5
    assert float(jnp.max(jnp.abs(qt - qn))) < 1e-5


def test_multiparty_speech_vocab_282_zero_trust_kinds_and_bf16() -> None:
    cfg = PRESETS["probe_tiny"]
    assert cfg.vocab_size == MULTI_PARTY_VOCAB_SIZE == 282
    tokens = jnp.array(
        [[ROLE_OBS, 65, ROLE_SPEECH, 66, ROLE_SPEECH_EXTERNAL_START, 67, ROLE_SPEECH_EXTERNAL_END, 68, ROLE_ANSWER, 69]],
        dtype=jnp.int32,
    )
    kinds = np.asarray(infer_kind_ids(tokens))[0].tolist()
    assert kinds == [8, 8, 2, 2, 2, 2, 2, 2, 7, 7]

    params = init_params(jax.random.PRNGKey(9), cfg)
    pass_hiddens, pass_logits, _q = forward_loop_passes(
        params, cfg, tokens, max_passes=1, compute_dtype=jnp.bfloat16
    )
    assert pass_hiddens[0].dtype == jnp.bfloat16
    assert pass_logits[0].shape[-1] == 282
    assert bool(jnp.all(jnp.isfinite(pass_logits[0])))


def test_muon_adamw_excludes_trust_decay_and_embeddings_and_trains() -> None:
    cfg = PRESETS["probe_tiny"]
    params = init_params(jax.random.PRNGKey(11), cfg)
    p_with_path, _ = jax.tree_util.tree_flatten_with_path(params)
    muon_keys: set[str] = set()
    adamw_keys: set[str] = set()
    for path, leaf in p_with_path:
        key = str(getattr(path[-1], "key", path[-1]))
        if _is_muon_leaf(path, leaf):
            muon_keys.add(key)
        else:
            adamw_keys.add(key)

    assert "qkv_weight" in muon_keys
    assert "ffn_gate" in muon_keys
    for protected in ("embedding", "lm_head", "trust_logits", "write_gate_logits", "decay_step_raw", "conv_weight", "a_weight", "b_weight"):
        assert protected not in muon_keys
        assert protected in adamw_keys

    opt_state = init_muon_adamw(params)
    ema_params = params
    input_ids = jnp.array([[ROLE_OBS, 65, 66, 67, ROLE_SPEECH_EXTERNAL_START, 70, ROLE_ANSWER, 89]], dtype=jnp.int32)
    target_ids = jnp.array([[65, 66, 67, ROLE_SPEECH_EXTERNAL_START, 70, ROLE_ANSWER, 89, ROLE_EOS]], dtype=jnp.int32)
    loss_mask = jnp.ones_like(target_ids, dtype=bool)

    def loss_fn(current_params):
        _h, pass_logits, exit_probs = forward_loop_passes(current_params, cfg, input_ids, max_passes=2)
        total, _ce, _ent = compute_ouro_decoupled_loss(pass_logits, exit_probs, target_ids, loss_mask)
        return total

    losses: list[float] = []
    for step in range(4):
        lr_scale = compute_wsd_learning_rate(step, 10, 1.0, min_learning_rate=0.1)
        loss_val, grads = jax.value_and_grad(loss_fn)(params)
        params, opt_state = muon_adamw_step(
            params, opt_state, grads, muon_learning_rate=0.02 * lr_scale, adamw_learning_rate=3e-3 * lr_scale
        )
        ema_params = update_ema_params(ema_params, params, decay=0.9)
        losses.append(float(loss_val))

    assert all(np.isfinite(val) for val in losses)
    assert losses[-1] < losses[0]
    assert bool(jnp.all(jnp.isfinite(ema_params["embedding"])))
