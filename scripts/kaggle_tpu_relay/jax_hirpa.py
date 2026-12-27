"""Pure-JAX ZeroTrustDualDoorHIRPA with optional LastKV and Ouro depth loop.

Compiles directly to StableHLO/PJRT on Kaggle TPU v5e-8 with zero Flax/Optax
dependencies while matching `src/torch_hirpa/cognitive_core/zero_trust.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

Array = jax.Array
PyTree = Any

ROLE_PAD = 256
ROLE_EOS = 257
ROLE_NARRATION = 259
ROLE_SPEECH = 260
ROLE_THOUGHT = 261
ROLE_ACTION = 262
ROLE_DATA = 263
ROLE_SEARCH = 264
ROLE_OBS = 265
ROLE_ABSTAIN = 266
ROLE_ANSWER = 267


@dataclass(frozen=True)
class JaxHirpaConfig:
    vocab_size: int = 268
    model_dimension: int = 768
    ffn_dimension: int = 2048
    physical_layer_count: int = 24
    repeat_passes: int = 2
    mixer_loop_count: int = 2
    query_head_count: int = 12
    kv_head_count: int = 2
    head_dimension: int = 64
    deltanet_gate_rank: int = 192
    deltanet_conv_kernel: int = 4
    full_attention_interval: int = 4
    pass_lora_rank: int = 16
    kind_vocab_size: int = 9
    final_logit_softcap: float = 20.0
    rms_norm_epsilon: float = 1e-6
    initializer_std: float = 0.02
    gate_bias_init: float = -3.5
    monotone_slot_decay: bool = True
    tie_embeddings: bool = False
    chunk_size: int = 32
    use_last_kv: bool = False
    last_kv_chunk_size: int = 64


PRESETS: dict[str, JaxHirpaConfig] = {
    "probe_tiny": JaxHirpaConfig(
        model_dimension=64,
        ffn_dimension=192,
        physical_layer_count=4,
        query_head_count=2,
        kv_head_count=1,
        head_dimension=32,
        deltanet_gate_rank=16,
        pass_lora_rank=8,
        chunk_size=16,
        last_kv_chunk_size=8,
    ),
    "28M_base": JaxHirpaConfig(
        model_dimension=512,
        ffn_dimension=1536,
        physical_layer_count=8,
        query_head_count=16,
        kv_head_count=1,
        head_dimension=32,
        deltanet_gate_rank=128,
        pass_lora_rank=8,
    ),
    "125M_bal_16l": JaxHirpaConfig(
        model_dimension=768,
        ffn_dimension=2304,
        physical_layer_count=16,
        query_head_count=12,
        kv_head_count=2,
        head_dimension=64,
        deltanet_gate_rank=192,
        pass_lora_rank=16,
    ),
    "173M_deep_24l": JaxHirpaConfig(
        model_dimension=768,
        ffn_dimension=2048,
        physical_layer_count=24,
        query_head_count=12,
        kv_head_count=2,
        head_dimension=64,
        deltanet_gate_rank=192,
        pass_lora_rank=16,
    ),
    "486M_target_24l": JaxHirpaConfig(
        model_dimension=1280,
        ffn_dimension=3584,
        physical_layer_count=24,
        query_head_count=10,
        kv_head_count=2,
        head_dimension=128,
        deltanet_gate_rank=192,
        pass_lora_rank=16,
    ),
    "648M_target_32l": JaxHirpaConfig(
        model_dimension=1280,
        ffn_dimension=3584,
        physical_layer_count=32,
        query_head_count=10,
        kv_head_count=2,
        head_dimension=128,
        deltanet_gate_rank=192,
        pass_lora_rank=16,
    ),
}


def _normal(key: Array, shape: tuple[int, ...], std: float) -> Array:
    return jax.random.normal(key, shape, dtype=jnp.float32) * std


def _init_pass_lora(key: Array, dimension: int, passes: int, rank: int) -> dict[str, Array]:
    if passes <= 1 or rank <= 0:
        return {}
    return {
        "down": _normal(key, (passes, dimension, rank), 0.02),
        "up": jnp.zeros((passes, rank, dimension), dtype=jnp.float32),
    }


def _init_deltanet(key: Array, config: JaxHirpaConfig) -> dict[str, Array]:
    keys = jax.random.split(key, 6)
    head_count = config.query_head_count
    inner = head_count * config.head_dimension
    if head_count > 1:
        decay_scales = jnp.logspace(math.log10(2.0), math.log10(0.05), head_count)
    else:
        decay_scales = jnp.full((1,), 0.5, dtype=jnp.float32)
    steps = jnp.concatenate([decay_scales[:-1] - decay_scales[1:], decay_scales[-1:]])
    raw_steps = jnp.log(jnp.expm1(jnp.maximum(steps, 1e-4)))
    return {
        "qkv_weight": _normal(keys[0], (config.model_dimension, 3 * inner), config.initializer_std),
        "conv_weight": _normal(keys[1], (3 * inner, config.deltanet_conv_kernel), config.initializer_std),
        "conv_bias": jnp.zeros((3 * inner,), dtype=jnp.float32),
        "a_weight": _normal(keys[2], (config.model_dimension, head_count), config.initializer_std),
        "a_bias": jnp.zeros((head_count,), dtype=jnp.float32),
        "b_weight": _normal(keys[3], (config.model_dimension, head_count), config.initializer_std),
        "b_bias": jnp.zeros((head_count,), dtype=jnp.float32),
        "decay_step_raw": raw_steps.astype(jnp.float32),
        "z_down": _normal(keys[4], (config.model_dimension, config.deltanet_gate_rank), config.initializer_std),
        "z_up": _normal(keys[5], (config.deltanet_gate_rank, inner), config.initializer_std),
        "head_norm": jnp.ones((config.head_dimension,), dtype=jnp.float32),
        "out_weight": _normal(keys[0], (inner, config.model_dimension), config.initializer_std),
    }


def _init_attention(key: Array, config: JaxHirpaConfig) -> dict[str, Array]:
    keys = jax.random.split(key, 4)
    query_width = config.query_head_count * config.head_dimension
    kv_width = config.kv_head_count * config.head_dimension
    params: dict[str, Array] = {
        "q_weight": _normal(keys[0], (config.model_dimension, query_width), config.initializer_std),
        "k_weight": _normal(keys[1], (config.model_dimension, kv_width), config.initializer_std),
        "v_weight": _normal(keys[2], (config.model_dimension, kv_width), config.initializer_std),
        "o_weight": _normal(keys[3], (query_width, config.model_dimension), config.initializer_std),
    }
    if config.use_last_kv:
        params["last_kv_blend_logit"] = jnp.zeros((config.kv_head_count,), dtype=jnp.float32)
    return params


def init_params(key: Array, config: JaxHirpaConfig) -> dict[str, Any]:
    root_keys = jax.random.split(key, config.physical_layer_count + 3)
    blocks: list[dict[str, Any]] = []
    for layer_index in range(config.physical_layer_count):
        is_full_attention = (
            config.full_attention_interval > 0
            and (layer_index + 1) % config.full_attention_interval == 0
        )
        block_keys = jax.random.split(root_keys[layer_index], 6)
        mixer = (
            _init_attention(block_keys[0], config)
            if is_full_attention
            else _init_deltanet(block_keys[0], config)
        )
        blocks.append(
            {
                "norm_mixer": jnp.ones((config.model_dimension,), dtype=jnp.float32),
                "norm_ffn": jnp.ones((config.model_dimension,), dtype=jnp.float32),
                "mixer": mixer,
                "ffn_gate": _normal(block_keys[1], (config.model_dimension, config.ffn_dimension), config.initializer_std),
                "ffn_up": _normal(block_keys[2], (config.model_dimension, config.ffn_dimension), config.initializer_std),
                "ffn_down": _normal(block_keys[3], (config.ffn_dimension, config.model_dimension), config.initializer_std),
                "lora_mixer": _init_pass_lora(block_keys[4], config.model_dimension, config.repeat_passes, config.pass_lora_rank),
                "lora_ffn": _init_pass_lora(block_keys[5], config.model_dimension, config.repeat_passes, config.pass_lora_rank),
            }
        )
    params: dict[str, Any] = {
        "embedding": _normal(root_keys[-3], (config.vocab_size, config.model_dimension), config.initializer_std),
        "write_gate_logits": jnp.full((config.kind_vocab_size, 1), config.gate_bias_init, dtype=jnp.float32),
        "trust_logits": jnp.full((config.kind_vocab_size, 1), config.gate_bias_init, dtype=jnp.float32),
        "trust_alpha_logit": jnp.array(1.8, dtype=jnp.float32),
        "blocks": blocks,
        "final_norm": jnp.ones((config.model_dimension,), dtype=jnp.float32),
        "exit_gate_weight": jnp.zeros((config.model_dimension, 1), dtype=jnp.float32),
        "exit_gate_bias": jnp.array([-1.1], dtype=jnp.float32),
    }
    if not config.tie_embeddings:
        params["lm_head"] = _normal(root_keys[-2], (config.model_dimension, config.vocab_size), config.initializer_std)
    return params


def count_params(tree: PyTree) -> int:
    return sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(tree))


def _rmsnorm(tensor: Array, weight: Array, epsilon: float) -> Array:
    rms = jnp.sqrt(jnp.mean(jnp.square(tensor.astype(jnp.float32)), axis=-1, keepdims=True) + epsilon)
    return ((tensor.astype(jnp.float32) / rms) * weight).astype(tensor.dtype)


def _swiglu(hidden: Array, gate_weight: Array, up_weight: Array, down_weight: Array) -> Array:
    return (jax.nn.silu(hidden @ gate_weight) * (hidden @ up_weight)) @ down_weight


def _apply_pass_lora(hidden: Array, lora: dict[str, Array], pass_index: int) -> Array:
    if not lora:
        return jnp.zeros_like(hidden)
    return (hidden @ lora["down"][pass_index]) @ lora["up"][pass_index]


def _l2_normalize(tensor: Array, epsilon: float = 1e-12) -> Array:
    norm = jnp.sqrt(jnp.sum(jnp.square(tensor), axis=-1, keepdims=True))
    return tensor / jnp.maximum(norm, epsilon)


def infer_kind_ids(token_ids: Array) -> Array:
    def step(current_kind: Array, token: Array) -> tuple[Array, Array]:
        next_kind = jnp.where(token == ROLE_NARRATION, 1, current_kind)
        next_kind = jnp.where(token == ROLE_SPEECH, 2, next_kind)
        next_kind = jnp.where(token == ROLE_THOUGHT, 3, next_kind)
        next_kind = jnp.where(token == ROLE_ACTION, 4, next_kind)
        next_kind = jnp.where(token == ROLE_DATA, 5, next_kind)
        next_kind = jnp.where(token == ROLE_SEARCH, 6, next_kind)
        next_kind = jnp.where((token == ROLE_ABSTAIN) | (token == ROLE_ANSWER), 7, next_kind)
        next_kind = jnp.where(token == ROLE_OBS, 8, next_kind)
        return next_kind, next_kind

    init_kind = jnp.zeros((token_ids.shape[0],), dtype=jnp.int32)
    _, kinds = jax.lax.scan(step, init_kind, token_ids.T)
    return kinds.T


def _depthwise_causal_conv1d(
    x: Array,
    weight: Array,
    bias: Array,
    kernel: int,
    prev_tail: Array | None = None,
) -> tuple[Array, Array]:
    pad_len = kernel - 1
    if prev_tail is None:
        padded = jnp.pad(x, ((0, 0), (pad_len, 0), (0, 0)))
    else:
        padded = jnp.concatenate([prev_tail, x], axis=1)
    next_tail = padded[:, -pad_len:, :] if pad_len > 0 else padded[:, :0, :]
    acc = jnp.zeros_like(x)
    for offset in range(kernel):
        acc = acc + padded[:, offset : offset + x.shape[1], :] * weight[:, offset]
    return jax.nn.silu(acc + bias), next_tail


def _wy_chunkwise_deltanet(
    query: Array,
    key: Array,
    value: Array,
    alpha: Array,
    beta: Array,
    chunk_size: int,
    initial_state: Array | None = None,
) -> tuple[Array, Array]:
    batch_size, sequence_length, head_count, head_dim = query.shape
    remainder = sequence_length % chunk_size
    pad_length = (chunk_size - remainder) % chunk_size
    if pad_length > 0:
        query = jnp.pad(query, ((0, 0), (0, pad_length), (0, 0), (0, 0)))
        key = jnp.pad(key, ((0, 0), (0, pad_length), (0, 0), (0, 0)))
        value = jnp.pad(value, ((0, 0), (0, pad_length), (0, 0), (0, 0)))
        alpha = jnp.pad(alpha, ((0, 0), (0, pad_length), (0, 0)), constant_values=1.0)
        beta = jnp.pad(beta, ((0, 0), (0, pad_length), (0, 0)), constant_values=0.0)

    chunk_count = (sequence_length + pad_length) // chunk_size
    q_c = query.astype(jnp.float32).reshape(batch_size, chunk_count, chunk_size, head_count, head_dim).transpose(1, 0, 3, 2, 4)
    k_c = key.astype(jnp.float32).reshape(batch_size, chunk_count, chunk_size, head_count, head_dim).transpose(1, 0, 3, 2, 4)
    v_c = value.astype(jnp.float32).reshape(batch_size, chunk_count, chunk_size, head_count, head_dim).transpose(1, 0, 3, 2, 4)
    a_c = alpha.astype(jnp.float32).reshape(batch_size, chunk_count, chunk_size, head_count).transpose(1, 0, 3, 2)
    b_c = beta.astype(jnp.float32).reshape(batch_size, chunk_count, chunk_size, head_count).transpose(1, 0, 3, 2)

    strict_lower = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=bool), k=-1)
    causal_mask = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=bool), k=0)
    eye = jnp.eye(chunk_size, dtype=jnp.float32)

    if initial_state is None:
        state0 = jnp.zeros((batch_size, head_count, head_dim, head_dim), dtype=jnp.float32)
    else:
        state0 = initial_state.astype(jnp.float32)

    def scan_chunk(state: Array, inputs: tuple[Array, Array, Array, Array, Array]) -> tuple[Array, Array]:
        q_i, k_i, v_i, a_i, b_i = inputs
        log_alpha = jnp.log(jnp.maximum(a_i, 1e-6))
        cum_log = jnp.cumsum(log_alpha, axis=-1)
        prev_log = cum_log - log_alpha
        diff_prev = jnp.minimum(prev_log[..., :, None] - prev_log[..., None, :], 0.0)
        decay_prev = jnp.where(strict_lower, jnp.exp(diff_prev), 0.0)
        kk = jnp.einsum("bhid,bhjd->bhij", k_i, k_i)
        unit_lower = eye + kk * decay_prev * b_i[..., None, :]
        exp_prev = jnp.exp(prev_log)
        exp_curr = jnp.exp(cum_log)
        rhs = jnp.concatenate([v_i, k_i * exp_prev[..., None]], axis=-1)
        solved = jax.scipy.linalg.solve_triangular(unit_lower, rhs, lower=True, unit_diagonal=True)
        u_mat, w_mat = jnp.split(solved, 2, axis=-1)
        u_chunk = u_mat - jnp.einsum("bhic,bhcd->bhid", w_mat, state)

        diff_out = jnp.minimum(cum_log[..., :, None] - prev_log[..., None, :], 0.0)
        decay_out = jnp.where(causal_mask, jnp.exp(diff_out), 0.0)
        qk_causal = jnp.einsum("bhid,bhjd->bhij", q_i, k_i) * decay_out * b_i[..., None, :]
        inter = jnp.einsum("bhic,bhcd->bhid", q_i * exp_curr[..., None], state)
        intra = jnp.einsum("bhij,bhjd->bhid", qk_causal, u_chunk)

        end_log = cum_log[..., -1:]
        end_decay = jnp.exp(jnp.minimum(end_log - prev_log, 0.0)) * b_i
        k_end = k_i * end_decay[..., None]
        chunk_decay = jnp.exp(end_log)[..., None]
        next_state = chunk_decay * state + jnp.einsum("bhjc,bhjd->bhcd", k_end, u_chunk)
        return next_state, inter + intra

    final_state, stacked = jax.lax.scan(scan_chunk, state0, (q_c, k_c, v_c, a_c, b_c))
    merged = stacked.transpose(1, 0, 3, 2, 4).reshape(batch_size, sequence_length + pad_length, head_count, head_dim)
    return merged[:, :sequence_length].astype(query.dtype), final_state.astype(query.dtype)


def _deltanet_forward(
    hidden: Array,
    params: dict[str, Array],
    config: JaxHirpaConfig,
    write_modulation: Array,
    initial_state: Array | None = None,
    conv_tail: Array | None = None,
) -> tuple[Array, Array, Array]:
    batch_size, sequence_length, _ = hidden.shape
    head_count = config.query_head_count
    head_dim = config.head_dimension
    inner = head_count * head_dim

    qkv = hidden @ params["qkv_weight"]
    qkv, next_conv_tail = _depthwise_causal_conv1d(
        qkv, params["conv_weight"], params["conv_bias"], config.deltanet_conv_kernel, conv_tail
    )
    query, key, value = jnp.split(qkv, 3, axis=-1)
    query = _l2_normalize(query.reshape(batch_size, sequence_length, head_count, head_dim))
    key = _l2_normalize(key.reshape(batch_size, sequence_length, head_count, head_dim))
    value = value.reshape(batch_size, sequence_length, head_count, head_dim)

    a_logits = hidden @ params["a_weight"] + params["a_bias"]
    b_logits = hidden @ params["b_weight"] + params["b_bias"]
    decay_steps = jax.nn.softplus(params["decay_step_raw"]) + 1e-4
    decay_scales = jnp.cumsum(decay_steps[::-1])[::-1]
    log_alpha = -decay_scales.reshape(1, 1, -1) * jax.nn.softplus(a_logits)
    alpha = jnp.exp(log_alpha)
    beta = jax.nn.sigmoid(b_logits) * write_modulation

    mixed, next_state = _wy_chunkwise_deltanet(
        query, key, value, alpha, beta, config.chunk_size, initial_state=initial_state
    )
    normed = _rmsnorm(mixed, params["head_norm"], config.rms_norm_epsilon).reshape(batch_size, sequence_length, inner)
    gate = jax.nn.sigmoid((hidden @ params["z_down"]) @ params["z_up"])
    return (normed * gate) @ params["out_weight"], next_state, next_conv_tail


def _project_qkv(hidden: Array, params: dict[str, Array], config: JaxHirpaConfig) -> tuple[Array, Array, Array]:
    batch_size, sequence_length, _ = hidden.shape
    query = (hidden @ params["q_weight"]).reshape(
        batch_size, sequence_length, config.query_head_count, config.head_dimension
    ).transpose(0, 2, 1, 3)
    key = (hidden @ params["k_weight"]).reshape(
        batch_size, sequence_length, config.kv_head_count, config.head_dimension
    ).transpose(0, 2, 1, 3)
    value = (hidden @ params["v_weight"]).reshape(
        batch_size, sequence_length, config.kv_head_count, config.head_dimension
    ).transpose(0, 2, 1, 3)
    return query, key, value


def _gqa_attend(
    query: Array,
    key: Array,
    value: Array,
    attn_mask: Array,
    config: JaxHirpaConfig,
) -> Array:
    repeat = config.query_head_count // config.kv_head_count
    if repeat > 1:
        key = jnp.repeat(key, repeat, axis=1)
        value = jnp.repeat(value, repeat, axis=1)
    scale = 1.0 / math.sqrt(float(config.head_dimension))
    scores = jnp.einsum("bhqd,bhkd->bhqk", query.astype(jnp.float32), key.astype(jnp.float32)) * scale
    scores = scores + attn_mask
    weights = jax.nn.softmax(scores, axis=-1)
    attended = jnp.einsum("bhqk,bhkd->bhqd", weights, value.astype(jnp.float32))
    return attended.astype(query.dtype)


def _attention_full(
    hidden: Array,
    params: dict[str, Array],
    config: JaxHirpaConfig,
    source_log_bias: Array,
) -> Array:
    batch_size, sequence_length, _ = hidden.shape
    query, key, value = _project_qkv(hidden, params, config)
    causal = jnp.tril(jnp.ones((sequence_length, sequence_length), dtype=bool))
    base_mask = jnp.where(causal, 0.0, -1e9)[None, None, :, :]
    key_bias = source_log_bias.squeeze(-1).astype(jnp.float32)[:, None, None, :]
    attended = _gqa_attend(query, key, value, base_mask + key_bias, config)
    merged = attended.transpose(0, 2, 1, 3).reshape(
        batch_size, sequence_length, config.query_head_count * config.head_dimension
    )
    return merged @ params["o_weight"]


def _run_block_sequence(
    hidden: Array,
    block: dict[str, Any],
    is_full_attention: bool,
    config: JaxHirpaConfig,
    pass_index: int,
    write_gate: Array,
    source_log_bias: Array,
) -> Array:
    for _ in range(config.mixer_loop_count):
        normed = _rmsnorm(hidden, block["norm_mixer"], config.rms_norm_epsilon)
        if is_full_attention:
            mixed = _attention_full(normed, block["mixer"], config, source_log_bias)
        else:
            mixed, _state, _tail = _deltanet_forward(normed, block["mixer"], config, write_gate)
        hidden = hidden + (1.0 / float(config.mixer_loop_count)) * (
            mixed + _apply_pass_lora(normed, block["lora_mixer"], pass_index)
        )
    normed_ffn = _rmsnorm(hidden, block["norm_ffn"], config.rms_norm_epsilon)
    return hidden + _swiglu(
        normed_ffn, block["ffn_gate"], block["ffn_up"], block["ffn_down"]
    ) + _apply_pass_lora(normed_ffn, block["lora_ffn"], pass_index)


def _run_pass_lastkv(
    hidden_in: Array,
    params: dict[str, Any],
    config: JaxHirpaConfig,
    pass_index: int,
    write_gate: Array,
    source_log_bias: Array,
) -> Array:
    """Strictly causal chunked LastKV forward pass.

    Within each chunk, layers run local causal attention. Older chunks read
    only the final NoPE-FA layer's KV; the immediately preceding chunk blends
    layer-local and final-layer KV via a learned per-head sigmoid gate.
    """
    batch_size, sequence_length, _ = hidden_in.shape
    chunk_size = config.last_kv_chunk_size
    chunk_count = (sequence_length + chunk_size - 1) // chunk_size
    fa_indices = [
        idx
        for idx in range(config.physical_layer_count)
        if config.full_attention_interval > 0 and (idx + 1) % config.full_attention_interval == 0
    ]
    last_fa_index = fa_indices[-1]
    shared_k_chunks: list[Array] = []
    shared_v_chunks: list[Array] = []
    shared_bias_chunks: list[Array] = []
    prev_local_k: dict[int, Array] = {}
    prev_local_v: dict[int, Array] = {}
    dn_states: dict[tuple[int, int], Array] = {}
    dn_conv_tails: dict[tuple[int, int], Array] = {}
    outputs: list[Array] = []

    for chunk_index in range(chunk_count):
        start = chunk_index * chunk_size
        end = min(sequence_length, start + chunk_size)
        chunk_len = end - start
        hidden = hidden_in[:, start:end, :]
        chunk_write = write_gate[:, start:end, :]
        chunk_bias = source_log_bias[:, start:end, :]
        next_local_k: dict[int, Array] = {}
        next_local_v: dict[int, Array] = {}

        for layer_index, block in enumerate(params["blocks"]):
            is_fa = layer_index in fa_indices
            for loop_index in range(config.mixer_loop_count):
                normed = _rmsnorm(hidden, block["norm_mixer"], config.rms_norm_epsilon)
                if not is_fa:
                    state_key = (layer_index, loop_index)
                    mixed, next_state, next_tail = _deltanet_forward(
                        normed,
                        block["mixer"],
                        config,
                        chunk_write,
                        initial_state=dn_states.get(state_key),
                        conv_tail=dn_conv_tails.get(state_key),
                    )
                    dn_states[state_key] = next_state
                    dn_conv_tails[state_key] = next_tail
                else:
                    query, local_k, local_v = _project_qkv(normed, block["mixer"], config)
                    next_local_k[layer_index] = local_k
                    next_local_v[layer_index] = local_v
                    k_parts: list[Array] = []
                    v_parts: list[Array] = []
                    b_parts: list[Array] = []
                    if chunk_index >= 2:
                        k_parts.extend(shared_k_chunks[:-1])
                        v_parts.extend(shared_v_chunks[:-1])
                        b_parts.extend(shared_bias_chunks[:-1])
                    if chunk_index >= 1:
                        blend = jax.nn.sigmoid(block["mixer"]["last_kv_blend_logit"]).reshape(
                            1, config.kv_head_count, 1, 1
                        )
                        k_parts.append(blend * shared_k_chunks[-1] + (1.0 - blend) * prev_local_k[layer_index])
                        v_parts.append(blend * shared_v_chunks[-1] + (1.0 - blend) * prev_local_v[layer_index])
                        b_parts.append(shared_bias_chunks[-1])
                    k_parts.append(local_k)
                    v_parts.append(local_v)
                    b_parts.append(chunk_bias)
                    all_k = jnp.concatenate(k_parts, axis=2)
                    all_v = jnp.concatenate(v_parts, axis=2)
                    all_bias = jnp.concatenate(b_parts, axis=1).squeeze(-1).astype(jnp.float32)
                    history_len = all_k.shape[2] - chunk_len
                    hist_mask = jnp.zeros((chunk_len, history_len), dtype=bool)
                    local_causal = jnp.tril(jnp.ones((chunk_len, chunk_len), dtype=bool))
                    full_mask = jnp.concatenate([~hist_mask, local_causal], axis=1)
                    base_mask = jnp.where(full_mask, 0.0, -1e9)[None, None, :, :]
                    key_bias = all_bias[:, None, None, :]
                    attended = _gqa_attend(query, all_k, all_v, base_mask + key_bias, config)
                    merged = attended.transpose(0, 2, 1, 3).reshape(
                        batch_size, chunk_len, config.query_head_count * config.head_dimension
                    )
                    mixed = merged @ block["mixer"]["o_weight"]
                hidden = hidden + (1.0 / float(config.mixer_loop_count)) * (
                    mixed + _apply_pass_lora(normed, block["lora_mixer"], pass_index)
                )
            normed_ffn = _rmsnorm(hidden, block["norm_ffn"], config.rms_norm_epsilon)
            hidden = hidden + _swiglu(
                normed_ffn, block["ffn_gate"], block["ffn_up"], block["ffn_down"]
            ) + _apply_pass_lora(normed_ffn, block["lora_ffn"], pass_index)

        shared_k_chunks.append(next_local_k[last_fa_index])
        shared_v_chunks.append(next_local_v[last_fa_index])
        shared_bias_chunks.append(chunk_bias)
        prev_local_k = next_local_k
        prev_local_v = next_local_v
        outputs.append(hidden)

    return jnp.concatenate(outputs, axis=1)


def _stick_breaking_probs(lambdas: Array) -> Array:
    clamped = jnp.clip(lambdas.astype(jnp.float32), 1e-4, 1.0 - 1e-4)
    survival = jnp.ones_like(clamped[..., 0])
    parts: list[Array] = []
    for pass_index in range(clamped.shape[-1] - 1):
        stop_prob = survival * clamped[..., pass_index]
        parts.append(stop_prob)
        survival = survival * (1.0 - clamped[..., pass_index])
    parts.append(survival)
    return jnp.stack(parts, axis=-1)


def forward_loop_passes(
    params: dict[str, Any],
    config: JaxHirpaConfig,
    token_ids: Array,
    max_passes: int = 4,
    compute_dtype: jnp.dtype = jnp.float32,
) -> tuple[list[Array], list[Array], Array]:
    kind_ids = infer_kind_ids(token_ids)
    write_gate = jax.nn.sigmoid(params["write_gate_logits"][kind_ids]).astype(compute_dtype)
    trust_logit = params["trust_logits"][kind_ids].astype(jnp.float32)
    alpha = jax.nn.softplus(params["trust_alpha_logit"].astype(jnp.float32))
    source_log_bias = (alpha * jax.nn.log_sigmoid(trust_logit)).astype(compute_dtype)
    hidden = params["embedding"][token_ids].astype(compute_dtype)
    cap = config.final_logit_softcap

    pass_hiddens: list[Array] = []
    pass_logits: list[Array] = []
    exit_lambdas: list[Array] = []
    for pass_index in range(max_passes):
        lora_index = min(pass_index, config.repeat_passes - 1)
        if config.use_last_kv:
            hidden = _run_pass_lastkv(hidden, params, config, lora_index, write_gate, source_log_bias)
        else:
            for layer_index, block in enumerate(params["blocks"]):
                is_fa = (
                    config.full_attention_interval > 0
                    and (layer_index + 1) % config.full_attention_interval == 0
                )
                hidden = _run_block_sequence(
                    hidden, block, is_fa, config, lora_index, write_gate, source_log_bias
                )
        normed = _rmsnorm(hidden, params["final_norm"], config.rms_norm_epsilon)
        head_weight = params["embedding"].T if config.tie_embeddings else params["lm_head"]
        raw_logits = (normed @ head_weight.astype(compute_dtype)).astype(jnp.float32)
        capped = cap * jnp.tanh(raw_logits / cap) if cap > 0.0 else raw_logits
        gate_logits = (normed.astype(jnp.float32) @ params["exit_gate_weight"]) + params["exit_gate_bias"]
        exit_lambdas.append(jax.nn.sigmoid(gate_logits).squeeze(-1))
        pass_hiddens.append(normed)
        pass_logits.append(capped)
    exit_probs = _stick_breaking_probs(jnp.stack(exit_lambdas, axis=-1))
    return pass_hiddens, pass_logits, exit_probs


def split_thought_and_answer_masks(target_ids: Array, loss_mask: Array) -> tuple[Array, Array]:
    answer_marker = (target_ids == ROLE_ANSWER) & loss_mask
    has_marker = jnp.any(answer_marker, axis=1, keepdims=True)
    positions = jnp.arange(target_ids.shape[1])[None, :]
    last_marker = jnp.max(jnp.where(answer_marker, positions, -1), axis=1, keepdims=True)
    is_after = positions > last_marker
    candidate_answer = loss_mask & is_after
    has_after = jnp.any(candidate_answer, axis=1, keepdims=True)
    use_split = has_marker & has_after
    answer_mask = jnp.where(use_split, candidate_answer, loss_mask)
    thought_mask = jnp.where(use_split, loss_mask & ~is_after, jnp.zeros_like(loss_mask))
    return answer_mask, thought_mask


def compute_ouro_decoupled_loss(
    pass_logits: list[Array],
    exit_probs: Array,
    target_ids: Array,
    loss_mask: Array,
    entropy_weight: float = 0.05,
    ponder_cost_weight: float = 0.003,
    thought_loss_weight: float = 0.2,
) -> tuple[Array, Array, Array]:
    answer_mask, thought_mask = split_thought_and_answer_masks(target_ids, loss_mask)
    answer_float = answer_mask.astype(jnp.float32)
    thought_float = thought_mask.astype(jnp.float32)
    answer_counts = jnp.maximum(jnp.sum(answer_float, axis=1), 1.0)
    thought_counts = jnp.sum(thought_float, axis=1)
    has_thought = (thought_counts > 0.0).astype(jnp.float32)
    thought_denom = jnp.maximum(thought_counts, 1.0)

    per_pass_ce: list[Array] = []
    for logits in pass_logits:
        log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
        token_nll = -jnp.take_along_axis(log_probs, target_ids[..., None], axis=-1).squeeze(-1)
        answer_ce = jnp.sum(token_nll * answer_float, axis=1) / answer_counts
        thought_ce = (jnp.sum(token_nll * thought_float, axis=1) / thought_denom) * has_thought
        per_pass_ce.append(answer_ce + thought_loss_weight * thought_ce)

    stacked_ce = jnp.stack(per_pass_ce, axis=-1)
    q_mean = jnp.sum(exit_probs * answer_float[..., None], axis=1) / answer_counts[:, None]
    q_safe = jnp.maximum(q_mean, 1e-6)
    pass_count = float(len(pass_logits))
    blended = 0.5 * q_safe + (0.5 / pass_count)
    task_loss = jnp.mean(jnp.sum(blended * stacked_ce, axis=-1))
    entropy = jnp.mean(-jnp.sum(q_safe * jnp.log(q_safe), axis=-1))
    total = task_loss - entropy_weight * entropy
    if ponder_cost_weight > 0.0:
        extra = jnp.arange(len(pass_logits), dtype=jnp.float32)
        total = total + ponder_cost_weight * jnp.mean(jnp.sum(q_safe * extra, axis=-1))
    return total, jax.lax.stop_gradient(task_loss), jax.lax.stop_gradient(entropy)


def init_adamw(params: PyTree) -> dict[str, Any]:
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    return {"step": jnp.array(0, dtype=jnp.int32), "first": zeros, "second": zeros}


def adamw_step(
    params: PyTree,
    state: dict[str, Any],
    grads: PyTree,
    learning_rate: float,
    weight_decay: float = 0.01,
    beta1: float = 0.9,
    beta2: float = 0.95,
    epsilon: float = 1e-8,
    max_grad_norm: float = 1.0,
) -> tuple[PyTree, dict[str, Any]]:
    leaves = jax.tree_util.tree_leaves(grads)
    sq_norm = sum(jnp.sum(jnp.square(g.astype(jnp.float32))) for g in leaves)
    norm = jnp.sqrt(sq_norm + 1e-12)
    scale = jnp.minimum(1.0, max_grad_norm / norm)
    clipped = jax.tree_util.tree_map(lambda g: g * scale, grads)

    step = state["step"] + 1
    first = jax.tree_util.tree_map(lambda m, g: beta1 * m + (1.0 - beta1) * g, state["first"], clipped)
    second = jax.tree_util.tree_map(lambda v, g: beta2 * v + (1.0 - beta2) * (g * g), state["second"], clipped)
    bc1 = 1.0 - beta1 ** step.astype(jnp.float32)
    bc2 = 1.0 - beta2 ** step.astype(jnp.float32)

    def update_leaf(p: Array, m: Array, v: Array) -> Array:
        decay = weight_decay if p.ndim >= 2 else 0.0
        update = (m / bc1) / (jnp.sqrt(v / bc2) + epsilon)
        return p - learning_rate * (update + decay * p)

    new_params = jax.tree_util.tree_map(update_leaf, params, first, second)
    return new_params, {"step": step, "first": first, "second": second}
