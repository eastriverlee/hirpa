from std.collections import List
from std.math import exp, log


comptime DefaultChunkSize = 32


def _safe_log_alpha(alpha: Float32) -> Float32:
    var clamped = alpha if alpha > Float32(1e-6) else Float32(1e-6)
    return log(clamped)


def _clamp_non_positive(value: Float32) -> Float32:
    return value if value < Float32(0.0) else Float32(0.0)


def _load_chunk_window(
    query: List[Float32],
    key: List[Float32],
    value: List[Float32],
    alpha: List[Float32],
    beta: List[Float32],
    start: Int,
    sequence_length: Int,
    head_dimension: Int,
    chunk_size: Int,
    mut chunk_query: List[Float32],
    mut chunk_key: List[Float32],
    mut chunk_value: List[Float32],
    mut chunk_beta: List[Float32],
    mut previous_log_decay: List[Float32],
    mut cumulative_log_decay: List[Float32],
):
    var running_log: Float32 = 0.0
    for row in range(chunk_size):
        var step_index = start + row
        var alpha_value: Float32 = 1.0
        var beta_value: Float32 = 0.0
        if step_index < sequence_length:
            alpha_value = alpha[step_index]
            beta_value = beta[step_index]
            for dim in range(head_dimension):
                chunk_query[row * head_dimension + dim] = query[step_index * head_dimension + dim]
                chunk_key[row * head_dimension + dim] = key[step_index * head_dimension + dim]
                chunk_value[row * head_dimension + dim] = value[step_index * head_dimension + dim]
        else:
            for dim in range(head_dimension):
                chunk_query[row * head_dimension + dim] = Float32(0.0)
                chunk_key[row * head_dimension + dim] = Float32(0.0)
                chunk_value[row * head_dimension + dim] = Float32(0.0)
        chunk_beta[row] = beta_value
        previous_log_decay[row] = running_log
        running_log = running_log + _safe_log_alpha(alpha_value)
        cumulative_log_decay[row] = running_log


def _solve_wy_factors(
    chunk_key: List[Float32],
    chunk_value: List[Float32],
    chunk_beta: List[Float32],
    previous_log_decay: List[Float32],
    head_dimension: Int,
    chunk_size: Int,
    mut unit_lower: List[Float32],
    mut pseudo_value: List[Float32],
    mut decay_weight: List[Float32],
):
    for row in range(chunk_size):
        for col in range(chunk_size):
            if col == row:
                unit_lower[row * chunk_size + col] = Float32(1.0)
            elif col < row:
                var dot: Float32 = 0.0
                for dim in range(head_dimension):
                    dot += chunk_key[row * head_dimension + dim] * chunk_key[col * head_dimension + dim]
                var decay = exp(_clamp_non_positive(previous_log_decay[row] - previous_log_decay[col]))
                unit_lower[row * chunk_size + col] = dot * decay * chunk_beta[col]
            else:
                unit_lower[row * chunk_size + col] = Float32(0.0)

    for row in range(chunk_size):
        var decay_scale = exp(previous_log_decay[row])
        for dim in range(head_dimension):
            var right_value = chunk_value[row * head_dimension + dim]
            var right_weight = chunk_key[row * head_dimension + dim] * decay_scale
            for col in range(row):
                var factor = unit_lower[row * chunk_size + col]
                right_value -= factor * pseudo_value[col * head_dimension + dim]
                right_weight -= factor * decay_weight[col * head_dimension + dim]
            pseudo_value[row * head_dimension + dim] = right_value
            decay_weight[row * head_dimension + dim] = right_weight


def chunkwise_gated_deltanet_head[chunk_size: Int = DefaultChunkSize](
    query: List[Float32],
    key: List[Float32],
    value: List[Float32],
    alpha: List[Float32],
    beta: List[Float32],
    sequence_length: Int,
    head_dimension: Int,
    mut output: List[Float32],
    mut final_state: List[Float32],
):
    comptime assert chunk_size > 0, "chunk_size must be positive"
    var chunk_count = (sequence_length + chunk_size - 1) // chunk_size
    var state_elements = head_dimension * head_dimension

    for index in range(state_elements):
        final_state[index] = Float32(0.0)

    var chunk_query = List[Float32](length=chunk_size * head_dimension, fill=Float32(0.0))
    var chunk_key = List[Float32](length=chunk_size * head_dimension, fill=Float32(0.0))
    var chunk_value = List[Float32](length=chunk_size * head_dimension, fill=Float32(0.0))
    var chunk_beta = List[Float32](length=chunk_size, fill=Float32(0.0))
    var previous_log_decay = List[Float32](length=chunk_size, fill=Float32(0.0))
    var cumulative_log_decay = List[Float32](length=chunk_size, fill=Float32(0.0))
    var unit_lower = List[Float32](length=chunk_size * chunk_size, fill=Float32(0.0))
    var pseudo_value = List[Float32](length=chunk_size * head_dimension, fill=Float32(0.0))
    var decay_weight = List[Float32](length=chunk_size * head_dimension, fill=Float32(0.0))
    var corrected_value = List[Float32](length=chunk_size * head_dimension, fill=Float32(0.0))
    var causal_scores = List[Float32](length=chunk_size * chunk_size, fill=Float32(0.0))
    var next_state = List[Float32](length=state_elements, fill=Float32(0.0))

    for chunk_index in range(chunk_count):
        var start = chunk_index * chunk_size
        _load_chunk_window(
            query,
            key,
            value,
            alpha,
            beta,
            start,
            sequence_length,
            head_dimension,
            chunk_size,
            chunk_query,
            chunk_key,
            chunk_value,
            chunk_beta,
            previous_log_decay,
            cumulative_log_decay,
        )
        _solve_wy_factors(
            chunk_key,
            chunk_value,
            chunk_beta,
            previous_log_decay,
            head_dimension,
            chunk_size,
            unit_lower,
            pseudo_value,
            decay_weight,
        )

        for row in range(chunk_size):
            for value_dim in range(head_dimension):
                var state_projection: Float32 = 0.0
                for key_dim in range(head_dimension):
                    state_projection += (
                        decay_weight[row * head_dimension + key_dim]
                        * final_state[key_dim * head_dimension + value_dim]
                    )
                corrected_value[row * head_dimension + value_dim] = (
                    pseudo_value[row * head_dimension + value_dim] - state_projection
                )

        for row in range(chunk_size):
            for col in range(chunk_size):
                if col <= row:
                    var dot: Float32 = 0.0
                    for dim in range(head_dimension):
                        dot += (
                            chunk_query[row * head_dimension + dim]
                            * chunk_key[col * head_dimension + dim]
                        )
                    var decay = exp(
                        _clamp_non_positive(cumulative_log_decay[row] - previous_log_decay[col])
                    )
                    causal_scores[row * chunk_size + col] = dot * decay * chunk_beta[col]
                else:
                    causal_scores[row * chunk_size + col] = Float32(0.0)

        for row in range(chunk_size):
            var step_index = start + row
            if step_index < sequence_length:
                var step_decay = exp(cumulative_log_decay[row])
                for value_dim in range(head_dimension):
                    var inter_chunk: Float32 = 0.0
                    for key_dim in range(head_dimension):
                        inter_chunk += (
                            chunk_query[row * head_dimension + key_dim]
                            * step_decay
                            * final_state[key_dim * head_dimension + value_dim]
                        )
                    var intra_chunk: Float32 = 0.0
                    for col in range(row + 1):
                        intra_chunk += (
                            causal_scores[row * chunk_size + col]
                            * corrected_value[col * head_dimension + value_dim]
                        )
                    output[step_index * head_dimension + value_dim] = inter_chunk + intra_chunk

        var end_log_decay = cumulative_log_decay[chunk_size - 1]
        var chunk_decay = exp(end_log_decay)
        for key_dim in range(head_dimension):
            for value_dim in range(head_dimension):
                var accumulator = chunk_decay * final_state[key_dim * head_dimension + value_dim]
                for col in range(chunk_size):
                    var end_weight = (
                        exp(_clamp_non_positive(end_log_decay - previous_log_decay[col]))
                        * chunk_beta[col]
                    )
                    accumulator += (
                        chunk_key[col * head_dimension + key_dim]
                        * end_weight
                        * corrected_value[col * head_dimension + value_dim]
                    )
                next_state[key_dim * head_dimension + value_dim] = accumulator
        for index in range(state_elements):
            final_state[index] = next_state[index]
