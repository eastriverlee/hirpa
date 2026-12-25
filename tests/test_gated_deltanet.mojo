"""Unit tests for Mojo GatedDeltaNet single-step delta-rule kernel."""

from std.testing import TestSuite, assert_true

from src.model.gated_deltanet import (
    compute_monotone_decay_rates,
    gated_deltanet_step,
    l2_normalize_vector,
    reset_shallow_slot_states,
    slot_delta_step,
)
from src.tensor import _allocate_zeros, _as_1d, _as_2d, _as_3d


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


def test_monotone_slot_delta_hierarchy_and_sleep_reset() raises:
    comptime HeadCount = 4
    comptime Dim = 2
    var raw_storage = _allocate_zeros(HeadCount)
    var rates_storage = _allocate_zeros(HeadCount)
    var raw = _as_1d(raw_storage, HeadCount)
    var rates = _as_1d(rates_storage, HeadCount)
    raw[0] = Float32(0.5)
    raw[1] = Float32(-0.2)
    raw[2] = Float32(0.1)
    raw[3] = Float32(-3.0)
    compute_monotone_decay_rates(raw, rates, HeadCount)
    for index in range(HeadCount - 1):
        assert_true(rates[index][0] > rates[index + 1][0])

    var states_storage = _allocate_zeros(HeadCount * Dim * Dim)
    var query_storage = _allocate_zeros(HeadCount * Dim)
    var key_storage = _allocate_zeros(HeadCount * Dim)
    var value_storage = _allocate_zeros(HeadCount * Dim)
    var a_storage = _allocate_zeros(HeadCount)
    var b_storage = _allocate_zeros(HeadCount)
    var out_storage = _allocate_zeros(HeadCount * Dim)
    var states = _as_3d(states_storage, HeadCount, Dim, Dim)
    var query = _as_2d(query_storage, HeadCount, Dim)
    var key = _as_2d(key_storage, HeadCount, Dim)
    var value = _as_2d(value_storage, HeadCount, Dim)
    var a_logits = _as_1d(a_storage, HeadCount)
    var b_logits = _as_1d(b_storage, HeadCount)
    var output = _as_2d(out_storage, HeadCount, Dim)

    for slot_index in range(HeadCount):
        query[slot_index, 0] = Float32(1.0)
        key[slot_index, 0] = Float32(1.0)
        value[slot_index, 0] = Float32(10.0)
        a_logits[slot_index] = Float32(0.5)
        b_logits[slot_index] = Float32(10.0)

    slot_delta_step(
        states, query, key, value, a_logits, rates, b_logits, Float32(1.0), output, HeadCount, Dim
    )
    assert_true(output[0, 0][0] < output[HeadCount - 1, 0][0])

    # Blocked Zero-Trust write freezes memory update and leaves only monotone decay.
    var prev_deep = output[HeadCount - 1, 0][0]
    slot_delta_step(
        states, query, key, value, a_logits, rates, b_logits, Float32(0.0), output, HeadCount, Dim
    )
    assert_true(output[HeadCount - 1, 0][0] <= prev_deep)
    assert_true(output[0, 0][0] < output[HeadCount - 1, 0][0])

    reset_shallow_slot_states(states, 2, Dim)
    assert_true(_abs(states[0, 0, 0][0]) < Float32(1e-7))
    assert_true(_abs(states[1, 0, 0][0]) < Float32(1e-7))
    assert_true(_abs(states[HeadCount - 1, 0, 0][0]) > Float32(1e-4))

    raw_storage.free()
    rates_storage.free()
    states_storage.free()
    query_storage.free()
    key_storage.free()
    value_storage.free()
    a_storage.free()
    b_storage.free()
    out_storage.free()


def main() raises:
    var suite = TestSuite()
    suite.test[test_delta_rule_exact_write_and_overwrite]()
    suite.test[test_delta_rule_matches_analytical_decay_and_partial_beta]()
    suite.test[test_monotone_slot_delta_hierarchy_and_sleep_reset]()
    suite^.run()
