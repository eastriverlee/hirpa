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

from std.math import sqrt

from src.tensor import Float1D, Float2D, _allocate_zeros, _as_1d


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
