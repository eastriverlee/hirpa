"""Tests verifying Mojo SN-HIRPA causal EMA and surprisal chunk-closing parity."""

from std.testing import TestSuite, assert_equal, assert_true

from src.model.sn_primitives import causal_ema_scalar, compute_surprisal_close_mask
from src.tensor import _allocate_zeros, _as_1d


def _approx_equal(actual: Float32, expected: Float32, tolerance: Float32 = Float32(1e-5)) -> Bool:
    var diff = actual - expected
    if diff < Float32(0.0):
        diff = -diff
    return diff <= tolerance


def test_causal_ema_scalar_exact() raises:
    comptime length = 4
    var values_storage = _allocate_zeros(length)
    var probs_storage = _allocate_zeros(length)
    var output_storage = _allocate_zeros(length)
    var values = _as_1d(values_storage, length)
    var probs = _as_1d(probs_storage, length)
    var output = _as_1d(output_storage, length)

    values[0] = Float32(10.0)
    values[1] = Float32(0.0)
    values[2] = Float32(4.0)
    values[3] = Float32(8.0)

    probs[0] = Float32(0.5)
    probs[1] = Float32(0.5)
    probs[2] = Float32(1.0)
    probs[3] = Float32(0.25)

    causal_ema_scalar(values, probs, output, length)

    assert_true(_approx_equal(output[0][0], Float32(5.0)))
    assert_true(_approx_equal(output[1][0], Float32(2.5)))
    assert_true(_approx_equal(output[2][0], Float32(4.0)))
    assert_true(_approx_equal(output[3][0], Float32(5.0)))

    values_storage.free()
    probs_storage.free()
    output_storage.free()


def test_surprisal_close_mask_handles_spike_role_fallback_and_pad() raises:
    comptime length = 10
    var surprisal_storage = _allocate_zeros(length)
    var role_storage = _allocate_zeros(length)
    var valid_storage = _allocate_zeros(length)
    var close_storage = _allocate_zeros(length)
    var surprisal = _as_1d(surprisal_storage, length)
    var role = _as_1d(role_storage, length)
    var valid = _as_1d(valid_storage, length)
    var close_out = _as_1d(close_storage, length)

    for index in range(length):
        valid[index] = Float32(1.0)
        surprisal[index] = Float32(0.2)

    surprisal[2] = Float32(6.0)
    role[5] = Float32(1.0)
    valid[8] = Float32(0.0)

    compute_surprisal_close_mask(surprisal, role, valid, close_out, length, max_chunk_len=8)

    assert_equal(close_out[0][0], Float32(0.0))
    assert_equal(close_out[1][0], Float32(0.0))
    assert_equal(close_out[2][0], Float32(1.0))
    assert_equal(close_out[5][0], Float32(1.0))
    assert_equal(close_out[8][0], Float32(0.0))

    surprisal_storage.free()
    role_storage.free()
    valid_storage.free()
    close_storage.free()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
