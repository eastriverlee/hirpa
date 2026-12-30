"""Exact JAX mirror of ZeroTrustDualDoorHIRPA (`slot_delta_3to1`) for TPU v5e-8.

Loads and saves the identical `model.safetensors` parameter dictionary used by
`src/torch_hirpa/cognitive_core/zero_trust.py`, enabling high-throughput 8-chip
TPU Stage A1 training with zero checkpoint conversion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class SlotDeltaConfig:
    vocab_size: int = 268
    model_dimension: int = 768
    physical_layer_count: int = 16
    repeat_passes: int = 2
    mixer_loop_count: int = 2
    query_head_count: int = 24
    kv_head_count: int = 1
    head_dimension: int = 32
    full_attention_interval: int = 4
    final_logit_softcap: float = 20.0
    rms_norm_epsilon: float = 1e-6
    chunk_size: int = 32


def infer_kind_ids(token_ids: jax.Array) -> jax.Array:
    raw_kind = jnp.zeros_like(token_ids)
    raw_kind = jnp.where(token_ids == 259, 1, raw_kind)
    raw_kind = jnp.where(token_ids == 260, 2, raw_kind)
    raw_kind = jnp.where(token_ids == 261, 3, raw_kind)
    raw_kind = jnp.where(token_ids == 262, 4, raw_kind)
    raw_kind = jnp.where(token_ids == 263, 5, raw_kind)
    raw_kind = jnp.where(token_ids == 264, 6, raw_kind)
    raw_kind = jnp.where((token_ids == 266) | (token_ids == 267), 7, raw_kind)
    raw_kind = jnp.where(token_ids == 265, 8, raw_kind)
    sequence_length = token_ids.shape[1]
    if sequence_length == 0:
        return raw_kind
    positions = jnp.broadcast_to(jnp.arange(sequence_length, dtype=jnp.int32)[None, :], token_ids.shape)
    anchor_positions = jnp.where(raw_kind != 0, positions, -1)
    last_anchor_positions = jax.lax.associative_scan(jnp.maximum, anchor_positions, axis=1)
    gathered = jnp.take_along_axis(raw_kind, jnp.maximum(last_anchor_positions, 0), axis=1)
    return jnp.where(last_anchor_positions >= 0, gathered, 0)


def rms_norm(tensor: jax.Array, weight: jax.Array, epsilon: float) -> jax.Array:
    tensor_float = tensor.astype(jnp.float32)
    root_mean_square = jnp.sqrt(jnp.mean(tensor_float * tensor_float, axis=-1, keepdims=True) + epsilon)
    return (tensor_float / root_mean_square).astype(tensor.dtype) * weight.astype(tensor.dtype)


def _l2_normalize(tensor: jax.Array, epsilon: float = 1e-12) -> jax.Array:
    tensor_float = tensor.astype(jnp.float32)
    norm = jnp.maximum(jnp.linalg.norm(tensor_float, axis=-1, keepdims=True), epsilon)
    return (tensor_float / norm).astype(tensor.dtype)


def _causal_depthwise_conv4(sequence: jax.Array, weight: jax.Array, bias: jax.Array) -> jax.Array:
    kernel_size = weight.shape[2]
    padded = jnp.pad(sequence, ((0, 0), (kernel_size - 1, 0), (0, 0)))
    sequence_length = sequence.shape[1]
    accumulator = jnp.zeros_like(sequence)
    for offset in range(kernel_size):
        slice_window = padded[:, offset : offset + sequence_length, :]
        accumulator = accumulator + slice_window * weight[:, 0, offset].astype(sequence.dtype)[None, None, :]
    return accumulator + bias.astype(sequence.dtype)[None, None, :]


def _chunked_gated_deltanet(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    alpha: jax.Array,
    beta: jax.Array,
    chunk_size: int,
) -> jax.Array:
    batch_size, sequence_length, head_count, head_dimension = query.shape
    remainder = sequence_length % chunk_size
    pad_length = (chunk_size - remainder) % chunk_size

    q_float = query.astype(jnp.float32)
    k_float = key.astype(jnp.float32)
    v_float = value.astype(jnp.float32)
    a_float = alpha.astype(jnp.float32)
    b_float = beta.astype(jnp.float32)
    if pad_length > 0:
        q_float = jnp.pad(q_float, ((0, 0), (0, pad_length), (0, 0), (0, 0)))
        k_float = jnp.pad(k_float, ((0, 0), (0, pad_length), (0, 0), (0, 0)))
        v_float = jnp.pad(v_float, ((0, 0), (0, pad_length), (0, 0), (0, 0)))
        a_float = jnp.pad(a_float, ((0, 0), (0, pad_length), (0, 0)), constant_values=1.0)
        b_float = jnp.pad(b_float, ((0, 0), (0, pad_length), (0, 0)), constant_values=0.0)

    chunk_count = (sequence_length + pad_length) // chunk_size
    q_chunks = q_float.reshape(batch_size, chunk_count, chunk_size, head_count, head_dimension).transpose(1, 0, 3, 2, 4)
    k_chunks = k_float.reshape(batch_size, chunk_count, chunk_size, head_count, head_dimension).transpose(1, 0, 3, 2, 4)
    v_chunks = v_float.reshape(batch_size, chunk_count, chunk_size, head_count, head_dimension).transpose(1, 0, 3, 2, 4)
    a_chunks = a_float.reshape(batch_size, chunk_count, chunk_size, head_count).transpose(1, 0, 3, 2)
    b_chunks = b_float.reshape(batch_size, chunk_count, chunk_size, head_count).transpose(1, 0, 3, 2)

    log_alpha = jnp.log(jnp.maximum(a_chunks, 1e-6))
    cumulative_log_alpha = jnp.cumsum(log_alpha, axis=-1)
    previous_log_alpha = cumulative_log_alpha - log_alpha

    strict_lower = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=bool), k=-1)
    causal_mask = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=bool), k=0)

    diff_previous = jnp.minimum(previous_log_alpha[..., :, None] - previous_log_alpha[..., None, :], 0.0)
    decay_previous = jnp.where(strict_lower, jnp.exp(diff_previous), 0.0)
    key_gram = jnp.einsum("cbhid,cbhjd->cbhij", k_chunks, k_chunks)
    unit_lower = jnp.eye(chunk_size, dtype=jnp.float32) + key_gram * decay_previous * b_chunks[..., None, :]

    exp_previous = jnp.exp(previous_log_alpha)
    exp_current = jnp.exp(cumulative_log_alpha)
    right_side = jnp.concatenate([v_chunks, k_chunks * exp_previous[..., None]], axis=-1)
    solved = jax.scipy.linalg.solve_triangular(unit_lower, right_side, lower=True, unit_diagonal=True)
    pseudo_values = solved[..., :head_dimension]
    decay_weights = solved[..., head_dimension:]

    diff_output = jnp.minimum(cumulative_log_alpha[..., :, None] - previous_log_alpha[..., None, :], 0.0)
    decay_output = jnp.where(causal_mask, jnp.exp(diff_output), 0.0)
    qk_causal = jnp.einsum("cbhid,cbhjd->cbhij", q_chunks, k_chunks) * decay_output * b_chunks[..., None, :]

    end_log_alpha = cumulative_log_alpha[..., -1:]
    end_decay = jnp.exp(jnp.minimum(end_log_alpha - previous_log_alpha, 0.0)) * b_chunks
    key_end = k_chunks * end_decay[..., None]
    chunk_decay = jnp.exp(end_log_alpha)[..., None]

    initial_state = jnp.zeros((batch_size, head_count, head_dimension, head_dimension), dtype=jnp.float32)

    def scan_chunk(state: jax.Array, inputs: tuple[jax.Array, ...]) -> tuple[jax.Array, jax.Array]:
        q_chunk, exp_current_chunk, qk_chunk, u_chunk_raw, w_chunk, k_end_chunk, decay_chunk = inputs
        corrected_values = u_chunk_raw - jnp.einsum("bhcd,bhde->bhce", w_chunk, state)
        inter = jnp.einsum("bhcd,bhde->bhce", q_chunk * exp_current_chunk[..., None], state)
        intra = jnp.einsum("bhij,bhjd->bhid", qk_chunk, corrected_values)
        next_state = decay_chunk * state + jnp.einsum("bhci,bhcj->bhij", k_end_chunk, corrected_values)
        return next_state, inter + intra

    scan_inputs = (q_chunks, exp_current, qk_causal, pseudo_values, decay_weights, key_end, chunk_decay)
    _final_state, chunk_outputs = jax.lax.scan(scan_chunk, initial_state, scan_inputs)
    merged = chunk_outputs.transpose(1, 0, 3, 2, 4).reshape(
        batch_size, chunk_count * chunk_size, head_count, head_dimension
    )
    return merged[:, :sequence_length, :, :].astype(query.dtype)


def _deltanet_layer(
    hidden: jax.Array,
    params: dict[str, jax.Array],
    prefix: str,
    write_gate: jax.Array,
    config: SlotDeltaConfig,
) -> jax.Array:
    batch_size, sequence_length, _ = hidden.shape
    dtype = hidden.dtype
    inner_dimension = config.query_head_count * config.head_dimension
    qkv = hidden @ params[f"{prefix}.qkv_proj.weight"].astype(dtype).T
    qkv = jax.nn.silu(
        _causal_depthwise_conv4(qkv, params[f"{prefix}.conv.weight"], params[f"{prefix}.conv.bias"])
    )
    query, key, value = jnp.split(qkv, 3, axis=-1)
    query = _l2_normalize(query.reshape(batch_size, sequence_length, config.query_head_count, config.head_dimension))
    key = _l2_normalize(key.reshape(batch_size, sequence_length, config.query_head_count, config.head_dimension))
    value = value.reshape(batch_size, sequence_length, config.query_head_count, config.head_dimension)

    a_logits = (
        hidden @ params[f"{prefix}.a_proj.weight"].astype(dtype).T
        + params[f"{prefix}.a_proj.bias"].astype(dtype)
    )
    b_logits = (
        hidden @ params[f"{prefix}.b_proj.weight"].astype(dtype).T
        + params[f"{prefix}.b_proj.bias"].astype(dtype)
    )
    decay_steps = jax.nn.softplus(params[f"{prefix}.decay_step_raw"].astype(jnp.float32)) + 1e-4
    decay_scales = jnp.flip(jnp.cumsum(jnp.flip(decay_steps, axis=0), axis=0), axis=0)
    log_alpha = -decay_scales[None, None, :] * jax.nn.softplus(a_logits.astype(jnp.float32))
    alpha = jnp.exp(log_alpha)
    beta = jax.nn.sigmoid(b_logits.astype(jnp.float32)) * write_gate.astype(jnp.float32)

    mixed = _chunked_gated_deltanet(query, key, value, alpha, beta, config.chunk_size)
    normed = rms_norm(mixed, params[f"{prefix}.head_norm.weight"], config.rms_norm_epsilon)
    normed = normed.reshape(batch_size, sequence_length, inner_dimension)
    gate = jax.nn.sigmoid(
        (hidden @ params[f"{prefix}.z_down.weight"].astype(dtype).T)
        @ params[f"{prefix}.z_up.weight"].astype(dtype).T
    )
    return (normed * gate) @ params[f"{prefix}.out_proj.weight"].astype(dtype).T


def _full_attention_layer(
    hidden: jax.Array,
    params: dict[str, jax.Array],
    prefix: str,
    source_log_bias: jax.Array,
    config: SlotDeltaConfig,
) -> jax.Array:
    batch_size, sequence_length, _ = hidden.shape
    dtype = hidden.dtype
    query = (hidden @ params[f"{prefix}.q_proj.weight"].astype(dtype).T).reshape(
        batch_size, sequence_length, config.query_head_count, config.head_dimension
    ).transpose(0, 2, 1, 3)
    key = (hidden @ params[f"{prefix}.k_proj.weight"].astype(dtype).T).reshape(
        batch_size, sequence_length, config.kv_head_count, config.head_dimension
    ).transpose(0, 2, 1, 3)
    value = (hidden @ params[f"{prefix}.v_proj.weight"].astype(dtype).T).reshape(
        batch_size, sequence_length, config.kv_head_count, config.head_dimension
    ).transpose(0, 2, 1, 3)
    group_repeat = config.query_head_count // config.kv_head_count
    if group_repeat > 1:
        key = jnp.repeat(key, group_repeat, axis=1)
        value = jnp.repeat(value, group_repeat, axis=1)

    scale = 1.0 / math.sqrt(float(config.head_dimension))
    scores = jnp.einsum("bhtd,bhsd->bhts", query.astype(jnp.float32), key.astype(jnp.float32)) * scale
    causal = jnp.tril(jnp.ones((sequence_length, sequence_length), dtype=bool))
    key_bias = source_log_bias[:, None, None, :, 0].astype(jnp.float32)
    masked_scores = jnp.where(causal[None, None, :, :], scores + key_bias, -1e9)
    attention_weights = jax.nn.softmax(masked_scores, axis=-1).astype(dtype)
    attended = jnp.einsum("bhts,bhsd->bhtd", attention_weights, value)
    merged = attended.transpose(0, 2, 1, 3).reshape(
        batch_size, sequence_length, config.query_head_count * config.head_dimension
    )
    return merged @ params[f"{prefix}.o_proj.weight"].astype(dtype).T


def _pass_lora(hidden: jax.Array, params: dict[str, jax.Array], prefix: str, pass_index: int) -> jax.Array:
    dtype = hidden.dtype
    down = params[f"{prefix}.down_weights"][pass_index].astype(dtype)
    up = params[f"{prefix}.up_weights"][pass_index].astype(dtype)
    return (hidden @ down) @ up


def _dense_swiglu(hidden: jax.Array, params: dict[str, jax.Array], prefix: str) -> jax.Array:
    dtype = hidden.dtype
    gate = jax.nn.silu(hidden @ params[f"{prefix}.gate_proj.weight"].astype(dtype).T)
    up = hidden @ params[f"{prefix}.up_proj.weight"].astype(dtype).T
    return (gate * up) @ params[f"{prefix}.down_proj.weight"].astype(dtype).T


def forward_slot_delta(
    params: dict[str, jax.Array],
    token_ids: jax.Array,
    config: SlotDeltaConfig,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    use_remat: bool = False,
) -> jax.Array:
    kind_ids = infer_kind_ids(token_ids)
    write_gate = jax.nn.sigmoid(params["write_gate_logits"][kind_ids].astype(jnp.float32))
    trust_logit = params["trust_logits"][kind_ids].astype(jnp.float32)
    trust_alpha = jax.nn.softplus(params["trust_alpha_logit"].astype(jnp.float32))
    source_log_bias = trust_alpha * jax.nn.log_sigmoid(trust_logit)

    hidden = params["embedding.weight"][token_ids].astype(compute_dtype)
    loop_scale = 1.0 / float(config.mixer_loop_count)

    def run_block(
        block_hidden: jax.Array,
        block_params: dict[str, jax.Array],
        block_write_gate: jax.Array,
        block_source_log_bias: jax.Array,
        layer_index: int,
        pass_index: int,
    ) -> jax.Array:
        block_prefix = f"blocks.{layer_index}"
        is_full_attention = (
            config.full_attention_interval > 0
            and (layer_index + 1) % config.full_attention_interval == 0
        )
        for _ in range(config.mixer_loop_count):
            normed = rms_norm(
                block_hidden,
                block_params[f"{block_prefix}.norm_mixer.weight"],
                config.rms_norm_epsilon,
            )
            if is_full_attention:
                mixed = _full_attention_layer(
                    normed, block_params, f"{block_prefix}.mixer", block_source_log_bias, config
                )
            else:
                mixed = _deltanet_layer(
                    normed, block_params, f"{block_prefix}.mixer", block_write_gate, config
                )
            lora_delta = _pass_lora(
                normed, block_params, f"{block_prefix}.pass_lora_mixer", pass_index
            )
            block_hidden = block_hidden + loop_scale * (mixed + lora_delta)

        normed_ffn = rms_norm(
            block_hidden, block_params[f"{block_prefix}.norm_ffn.weight"], config.rms_norm_epsilon
        )
        ffn_delta = _dense_swiglu(normed_ffn, block_params, f"{block_prefix}.ffn")
        lora_ffn = _pass_lora(
            normed_ffn, block_params, f"{block_prefix}.pass_lora_ffn", pass_index
        )
        return block_hidden + ffn_delta + lora_ffn

    block_runner = jax.checkpoint(run_block, static_argnums=(4, 5)) if use_remat else run_block

    for pass_index in range(config.repeat_passes):
        for layer_index in range(config.physical_layer_count):
            hidden = block_runner(hidden, params, write_gate, source_log_bias, layer_index, pass_index)

    final_hidden = rms_norm(hidden, params["final_norm.weight"], config.rms_norm_epsilon)
    raw_logits = final_hidden @ params["lm_head.weight"].astype(compute_dtype).T
    raw_float = raw_logits.astype(jnp.float32)
    if config.final_logit_softcap > 0.0:
        return config.final_logit_softcap * jnp.tanh(raw_float / config.final_logit_softcap)
    return raw_float
