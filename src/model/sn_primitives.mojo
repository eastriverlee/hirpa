"""Causal EMA scan and surprisal chunk-closing primitives for SN-HIRPA in Mojo.

Matches `src/torch_hirpa/cognitive_core/sn_hirpa.py` (`_compute_close_mask`)
and `src/torch_hirpa/cognitive_core/hnet.py` (`parallel_causal_ema`) in O(T)
time and O(1) auxiliary state per sequence.
"""

from std.math import max, sqrt

from src.tensor import Float1D


def causal_ema_scalar(
    values: Float1D,
    probs: Float1D,
    output: Float1D,
    length: Int,
):
    var state: Float32 = 0.0
    for index in range(length):
        var prob = probs[index][0]
        if prob < Float32(0.0):
            prob = Float32(0.0)
        elif prob > Float32(1.0):
            prob = Float32(1.0)
        state = prob * values[index][0] + (Float32(1.0) - prob) * state
        output[index] = state


def compute_surprisal_close_mask(
    surprisal: Float1D,
    is_role_boundary: Float1D,
    valid_mask: Float1D,
    close_output: Float1D,
    length: Int,
    max_chunk_len: Int = 8,
    margin: Float32 = Float32(0.5),
    ema_prob: Float32 = Float32(0.1),
):
    if length <= 0:
        return
    close_output[0] = Float32(0.0)
    var mean_state: Float32 = 0.0
    var variance_state: Float32 = 0.0
    var previous_mean: Float32 = 3.0
    var previous_std: Float32 = 1.0

    for index in range(1, length):
        var current = surprisal[index][0]
        var threshold = previous_mean + margin * max(previous_std, Float32(0.25))
        var spiked = current > threshold
        var fallback = (index % max_chunk_len) == 0
        var role_flush = is_role_boundary[index][0] > Float32(0.5)
        var is_valid = valid_mask[index][0] > Float32(0.5)
        if is_valid and (spiked or fallback or role_flush):
            close_output[index] = Float32(1.0)
        else:
            close_output[index] = Float32(0.0)

        mean_state = ema_prob * current + (Float32(1.0) - ema_prob) * mean_state
        var delta = current - mean_state
        variance_state = (
            ema_prob * (delta * delta) + (Float32(1.0) - ema_prob) * variance_state
        )
        previous_mean = mean_state
        var clamped_variance = max(variance_state, Float32(1e-4))
        previous_std = sqrt(clamped_variance)
