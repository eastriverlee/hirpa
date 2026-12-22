"""Unit tests for Mojo GatedDeltaNet single-step delta-rule kernel."""

from std.testing import TestSuite, assert_true

from src.model.gated_deltanet import gated_deltanet_step, l2_normalize_vector
from src.tensor import _allocate_zeros, _as_1d, _as_2d


def _abs(value: Float32) -> Float32:
    return value if value >= Float32(0.0) else -value


def test_delta_rule_exact_write_and_overwrite() raises:
    comptime Dim = 2
    var state_storage = _allocate_zeros(Dim * Dim)
    var query_storage = _allocate_zeros(Dim)
    var key_storage = _allocate_zeros(Dim)
    var value_storage = _allocate_zeros(Dim)
    var output_storage = _allocate_zeros(Dim)

    var state = _as_2d(state_storage, Dim, Dim)
    var query = _as_1d(query_storage, Dim)
    var key = _as_1d(key_storage, Dim)
    var value = _as_1d(value_storage, Dim)
    var output = _as_1d(output_storage, Dim)

    key[0] = Float32(1.0)
    key[1] = Float32(0.0)
    query[0] = Float32(1.0)
    query[1] = Float32(0.0)
    value[0] = Float32(3.0)
    value[1] = Float32(-2.0)

    gated_deltanet_step(
        state, query, key, value, Float32(1.0), Float32(1.0), output, Dim
    )
    assert_true(_abs(output[0][0] - Float32(3.0)) < Float32(1e-6))
    assert_true(_abs(output[1][0] - Float32(-2.0)) < Float32(1e-6))

    value[0] = Float32(-5.0)
    value[1] = Float32(7.0)
    gated_deltanet_step(
        state, query, key, value, Float32(1.0), Float32(1.0), output, Dim
    )
    assert_true(_abs(output[0][0] - Float32(-5.0)) < Float32(1e-6))
    assert_true(_abs(output[1][0] - Float32(7.0)) < Float32(1e-6))

    state_storage.free()
    query_storage.free()
    key_storage.free()
    value_storage.free()
    output_storage.free()


def test_delta_rule_matches_analytical_decay_and_partial_beta() raises:
    comptime Dim = 2
    var state_storage = _allocate_zeros(Dim * Dim)
    var query_storage = _allocate_zeros(Dim)
    var key_storage = _allocate_zeros(Dim)
    var value_storage = _allocate_zeros(Dim)
    var output_storage = _allocate_zeros(Dim)

    var state = _as_2d(state_storage, Dim, Dim)
    var query = _as_1d(query_storage, Dim)
    var key = _as_1d(key_storage, Dim)
    var value = _as_1d(value_storage, Dim)
    var output = _as_1d(output_storage, Dim)

    key[0] = Float32(3.0)
    key[1] = Float32(4.0)
    l2_normalize_vector(key, Dim)
    query[0] = key[0][0]
    query[1] = key[1][0]
    value[0] = Float32(10.0)
    value[1] = Float32(0.0)

    # First write with alpha=0.8, beta=0.5: state^T k = 0.8 * 0.5 * 10 = 4.0
    gated_deltanet_step(
        state, query, key, value, Float32(0.8), Float32(0.5), output, Dim
    )
    assert_true(_abs(output[0][0] - Float32(4.0)) < Float32(1e-5))
    assert_true(_abs(output[1][0]) < Float32(1e-5))

    # Second step with beta=0.0 only decays: 0.5 * 4.0 = 2.0
    gated_deltanet_step(
        state, query, key, value, Float32(0.5), Float32(0.0), output, Dim
    )
    assert_true(_abs(output[0][0] - Float32(2.0)) < Float32(1e-5))

    state_storage.free()
    query_storage.free()
    key_storage.free()
    value_storage.free()
    output_storage.free()


def main() raises:
    var suite = TestSuite()
    suite.test[test_delta_rule_exact_write_and_overwrite]()
    suite.test[test_delta_rule_matches_analytical_decay_and_partial_beta]()
    suite^.run()
