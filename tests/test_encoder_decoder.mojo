"""Mojo TestSuite for encoder_decoder bridges (M3b)."""

from std.algorithm.functional import IndexList
from std.math import isnan, isinf
from std.memory import alloc
from std.random import seed
from std.testing import TestSuite, assert_true

from src.tensor import (
    Float2D,
    FloatStorage,
    Runtime2D,
    Layout2D,
    _as_2d,
    _allocate_zeros,
)
from src.model.encoder_decoder import mean_pool_encode
from src.model.signals.text import TextEncoder


fn _all_finite(storage: FloatStorage, count: Int) -> Bool:
    for i in range(count):
        var value = storage[i]
        if isnan(value) or isinf(value):
            return False
    return True


fn _has_any_nonzero(storage: FloatStorage, count: Int) -> Bool:
    for i in range(count):
        if storage[i] != Float32(0.0):
            return True
    return False


def test_mean_pool_encode_hello_produces_finite_v_0() raises:
    var d = 8
    seed(0)
    var encoder = TextEncoder(1024, d, Float32(0.02))

    var text = String("hello")
    var token_count = encoder.token_count(text)
    var char_embedding_storage = _allocate_zeros(token_count * d)
    encoder.encode(text, char_embedding_storage)
    var char_embeddings = _as_2d(char_embedding_storage, token_count, d)

    var v_0_storage = _allocate_zeros(1 * d)
    mean_pool_encode(
        char_embeddings,
        _as_2d(v_0_storage, 1, d),
        token_count,
        d,
    )

    assert_true(_all_finite(v_0_storage, d))
    assert_true(_has_any_nonzero(v_0_storage, d))

    v_0_storage.free()
    char_embedding_storage.free()


def test_mean_pool_encode_matches_manual_average() raises:
    """v_0_out[0, k] must equal the arithmetic mean of char_embeddings[:, k]."""
    var d = 4
    seed(1)
    var encoder = TextEncoder(1024, d, Float32(0.02))

    var text = String("ab")
    var token_count = encoder.token_count(text)
    var char_embedding_storage = _allocate_zeros(token_count * d)
    encoder.encode(text, char_embedding_storage)

    var v_0_storage = _allocate_zeros(1 * d)
    mean_pool_encode(
        _as_2d(char_embedding_storage, token_count, d),
        _as_2d(v_0_storage, 1, d),
        token_count,
        d,
    )

    # Compare pooled value to hand-computed (a + b) / 2 via raw storage
    for k in range(d):
        var a_value = char_embedding_storage[0 * d + k]
        var b_value = char_embedding_storage[1 * d + k]
        var expected = (a_value + b_value) / Float32(2.0)
        var got = v_0_storage[k]
        var difference = got - expected
        var magnitude = difference if difference >= Float32(0.0) else -difference
        assert_true(magnitude < Float32(1e-6))

    v_0_storage.free()
    char_embedding_storage.free()


def test_mean_pool_encode_single_token_passes_through() raises:
    """A one-token input should yield v_0 == that token's embedding exactly."""
    var d = 4
    seed(2)
    var encoder = TextEncoder(1024, d, Float32(0.02))

    var text = String("a")
    var token_count = encoder.token_count(text)
    var char_embedding_storage = _allocate_zeros(token_count * d)
    encoder.encode(text, char_embedding_storage)

    var v_0_storage = _allocate_zeros(1 * d)
    mean_pool_encode(
        _as_2d(char_embedding_storage, token_count, d),
        _as_2d(v_0_storage, 1, d),
        token_count,
        d,
    )

    for k in range(d):
        var difference = v_0_storage[k] - char_embedding_storage[k]
        var magnitude = difference if difference >= Float32(0.0) else -difference
        assert_true(magnitude < Float32(1e-6))

    v_0_storage.free()
    char_embedding_storage.free()


def main() raises:
    var suite = TestSuite()
    suite.test[test_mean_pool_encode_hello_produces_finite_v_0]()
    suite.test[test_mean_pool_encode_matches_manual_average]()
    suite.test[test_mean_pool_encode_single_token_passes_through]()
    suite^.run()
