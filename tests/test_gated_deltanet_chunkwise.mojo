from std.collections import List
from std.testing import TestSuite, assert_true

from src.model.gated_deltanet_chunkwise import chunkwise_gated_deltanet_head


def _build_normalized_inputs(
    sequence_length: Int,
    head_dimension: Int,
    mut query: List[Float32],
    mut key: List[Float32],
    mut value: List[Float32],
    mut alpha: List[Float32],
    mut beta: List[Float32],
):
    for step_index in range(sequence_length):
        alpha[step_index] = Float32(0.75 + 0.2 * Float64((step_index * 7) % 11) / 10.0)
        beta[step_index] = Float32(0.15 + 0.7 * Float64((step_index * 5) % 13) / 12.0)
        var query_norm_squared: Float32 = 0.0
        var key_norm_squared: Float32 = 0.0
        for dim in range(head_dimension):
            var query_val = Float32(((step_index * 13 + dim * 7) % 19) - 9) / Float32(9.0)
            var key_val = Float32(((step_index * 11 + dim * 5) % 17) - 8) / Float32(8.0)
            var value_val = Float32(((step_index * 3 + dim * 9) % 23) - 11) / Float32(11.0)
            query[step_index * head_dimension + dim] = query_val
            key[step_index * head_dimension + dim] = key_val
            value[step_index * head_dimension + dim] = value_val
            query_norm_squared += query_val * query_val
            key_norm_squared += key_val * key_val
        var query_inv = Float32(1.0) / query_norm_squared.__pow__(Float32(0.5))
        var key_inv = Float32(1.0) / key_norm_squared.__pow__(Float32(0.5))
        for dim in range(head_dimension):
            query[step_index * head_dimension + dim] *= query_inv
            key[step_index * head_dimension + dim] *= key_inv


def test_chunkwise_matches_sequential_across_partial_chunk() raises:
    comptime sequence_length = 50
    comptime head_dimension = 16
    var query = List[Float32](length=sequence_length * head_dimension, fill=Float32(0.0))
    var key = List[Float32](length=sequence_length * head_dimension, fill=Float32(0.0))
    var value = List[Float32](length=sequence_length * head_dimension, fill=Float32(0.0))
    var alpha = List[Float32](length=sequence_length, fill=Float32(0.0))
    var beta = List[Float32](length=sequence_length, fill=Float32(0.0))
    _build_normalized_inputs(sequence_length, head_dimension, query, key, value, alpha, beta)

    var chunk_output = List[Float32](length=sequence_length * head_dimension, fill=Float32(0.0))
    var chunk_state = List[Float32](length=head_dimension * head_dimension, fill=Float32(0.0))
    chunkwise_gated_deltanet_head[chunk_size=32](
        query, key, value, alpha, beta, sequence_length, head_dimension, chunk_output, chunk_state
    )

    var sequential_state = List[Float32](length=head_dimension * head_dimension, fill=Float32(0.0))
    var delta = List[Float32](length=head_dimension, fill=Float32(0.0))
    var max_output_diff: Float32 = 0.0
    for step_index in range(sequence_length):
        for value_dim in range(head_dimension):
            var predicted: Float32 = 0.0
            for key_dim in range(head_dimension):
                predicted += (
                    sequential_state[key_dim * head_dimension + value_dim]
                    * key[step_index * head_dimension + key_dim]
                )
            delta[value_dim] = value[step_index * head_dimension + value_dim] - predicted
        for key_dim in range(head_dimension):
            for value_dim in range(head_dimension):
                var index = key_dim * head_dimension + value_dim
                var updated = (
                    sequential_state[index]
                    + beta[step_index] * key[step_index * head_dimension + key_dim] * delta[value_dim]
                )
                sequential_state[index] = alpha[step_index] * updated
        for value_dim in range(head_dimension):
            var read_val: Float32 = 0.0
            for key_dim in range(head_dimension):
                read_val += (
                    sequential_state[key_dim * head_dimension + value_dim]
                    * query[step_index * head_dimension + key_dim]
                )
            var diff = read_val - chunk_output[step_index * head_dimension + value_dim]
            if diff < Float32(0.0):
                diff = -diff
            if diff > max_output_diff:
                max_output_diff = diff

    var max_state_diff: Float32 = 0.0
    for index in range(head_dimension * head_dimension):
        var diff = sequential_state[index] - chunk_state[index]
        if diff < Float32(0.0):
            diff = -diff
        if diff > max_state_diff:
            max_state_diff = diff

    assert_true(max_output_diff < Float32(1e-5))
    assert_true(max_state_diff < Float32(1e-5))


def main() raises:
    var suite = TestSuite()
    suite.test[test_chunkwise_matches_sequential_across_partial_chunk]()
    suite^.run()
