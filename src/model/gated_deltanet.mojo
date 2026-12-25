"""Exact single-step Gated DeltaNet recurrent kernel for Mojo inference.

Matches `src/torch_hirpa/cognitive_core/layers.py::GatedDeltaNetLayer`:
    predicted_v = state^T @ k
    error_v     = v - predicted_v
    state       = alpha * (state + beta * outer(k, error_v))
    output      = state^T @ q

Uses LayoutTensor views (`Float1D`, `Float2D`) from `src.tensor` and replaces
HIRPA's un-erased additive Hebbian outer product with exact delta-rule overwrite
in O(head_dim^2) constant state per head.
"""

from std.math import exp, log, sqrt

from src.tensor import Float1D, Float2D, Float3D, _allocate_zeros, _as_1d, _as_2d, _sigmoid


def _safe_softplus(value: Float32) -> Float32:
    # Avoid log1p because Mojo's GPU path hits XPC_ERROR_CONNECTION_INTERRUPTED.
    if value > Float32(20.0):
        return value
    return log(Float32(1.0) + exp(value))


def compute_monotone_decay_rates(
    decay_step_raw: Float1D,
    decay_rates: Float1D,
    head_count: Int,
    epsilon: Float32 = Float32(1e-4),
):
    var running: Float32 = 0.0
    for reverse_offset in range(head_count):
        var slot_index = head_count - 1 - reverse_offset
        running = running + _safe_softplus(decay_step_raw[slot_index][0]) + epsilon
        decay_rates[slot_index] = running


def reset_shallow_slot_states(
    slot_states: Float3D,
    shallow_count: Int,
    head_dimension: Int,
):
    for slot_index in range(shallow_count):
        for key_index in range(head_dimension):
            for value_index in range(head_dimension):
                slot_states[slot_index, key_index, value_index] = Float32(0.0)


def l2_normalize_vector(vector: Float1D, dimension: Int, epsilon: Float32 = Float32(1e-12)):
    var sum_squares: Float32 = 0.0
    for index in range(dimension):
        var value = vector[index][0]
        sum_squares = sum_squares + value * value
    var norm = sqrt(sum_squares)
    if norm < epsilon:
        norm = epsilon
    var inverse = Float32(1.0) / norm
    for index in range(dimension):
        vector[index] = vector[index][0] * inverse


def gated_deltanet_step(
    state: Float2D,
    query: Float1D,
    key: Float1D,
    value: Float1D,
    alpha: Float32,
    beta: Float32,
    output: Float1D,
    head_dimension: Int,
):
    var error_storage = _allocate_zeros(head_dimension)
    var error = _as_1d(error_storage, head_dimension)

    for value_index in range(head_dimension):
        var predicted: Float32 = 0.0
        for key_index in range(head_dimension):
            predicted = predicted + state[key_index, value_index][0] * key[key_index][0]
        error[value_index] = value[value_index][0] - predicted

    for key_index in range(head_dimension):
        var scaled_key = beta * key[key_index][0]
        for value_index in range(head_dimension):
            var updated = state[key_index, value_index][0] + scaled_key * error[value_index][0]
            state[key_index, value_index] = alpha * updated

    for value_index in range(head_dimension):
        var read_accumulator: Float32 = 0.0
        for key_index in range(head_dimension):
            read_accumulator = (
                read_accumulator + state[key_index, value_index][0] * query[key_index][0]
            )
        output[value_index] = read_accumulator

    error_storage.free()


def slot_delta_step(
    slot_states: Float3D,
    query: Float2D,
    key: Float2D,
    value: Float2D,
    a_logits: Float1D,
    decay_rates: Float1D,
    b_logits: Float1D,
    write_modulation: Float32,
    output: Float2D,
    head_count: Int,
    head_dimension: Int,
):
    var slot_q_storage = _allocate_zeros(head_dimension)
    var slot_k_storage = _allocate_zeros(head_dimension)
    var slot_v_storage = _allocate_zeros(head_dimension)
    var slot_out_storage = _allocate_zeros(head_dimension)
    var slot_q = _as_1d(slot_q_storage, head_dimension)
    var slot_k = _as_1d(slot_k_storage, head_dimension)
    var slot_v = _as_1d(slot_v_storage, head_dimension)
    var slot_out = _as_1d(slot_out_storage, head_dimension)
    var state_storage = _allocate_zeros(head_dimension * head_dimension)
    var state_view = _as_2d(state_storage, head_dimension, head_dimension)

    for slot_index in range(head_count):
        var log_alpha = -decay_rates[slot_index][0] * _safe_softplus(a_logits[slot_index][0])
        var alpha = exp(log_alpha)
        var beta = _sigmoid(b_logits[slot_index][0]) * write_modulation

        for dim_index in range(head_dimension):
            slot_q[dim_index] = query[slot_index, dim_index][0]
            slot_k[dim_index] = key[slot_index, dim_index][0]
            slot_v[dim_index] = value[slot_index, dim_index][0]

        for key_index in range(head_dimension):
            for value_index in range(head_dimension):
                state_view[key_index, value_index] = slot_states[
                    slot_index, key_index, value_index
                ][0]

        gated_deltanet_step(
            state_view, slot_q, slot_k, slot_v, alpha, beta, slot_out, head_dimension
        )

        for key_index in range(head_dimension):
            for value_index in range(head_dimension):
                slot_states[slot_index, key_index, value_index] = state_view[
                    key_index, value_index
                ][0]
        for dim_index in range(head_dimension):
            output[slot_index, dim_index] = slot_out[dim_index][0]

    slot_q_storage.free()
    slot_k_storage.free()
    slot_v_storage.free()
    slot_out_storage.free()
    state_storage.free()
