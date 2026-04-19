"""Mojo TestSuite for halt head + text decoder (M3c)."""

from std.algorithm.functional import IndexList
from std.math import isnan, isinf
from std.memory import alloc
from std.random import seed
from std.testing import TestSuite, assert_true

from src.tensor import (
    Float1D,
    Float2D,
    FloatStorage,
    Runtime1D,
    Runtime2D,
    Layout1D,
    Layout2D,
    _allocate_zeros,
    _as_1d,
    _as_2d,
)
from src.model.memory_array import (
    DefaultGate,
    DefaultPath,
    DefaultRead,
    HIRPA,
    NoOpPlasticity,
)
from src.model.signals.text import TextEncoder


def test_halt_probability_defaults_to_half_with_zero_weight() raises:
    """w_halt is zero-init, so σ(0·u_0 + α·(1-m)) with m=1 or α=0 → σ(0) = 0.5."""
    var d = 8
    var N = 4
    var batch = 1
    seed(0)
    var model = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )

    var u_0_storage = _allocate_zeros(batch * d)
    for k in range(batch * d):
        u_0_storage[k] = Float32(0.3)

    var modulation_storage = _allocate_zeros(batch)
    modulation_storage[0] = Float32(1.0)

    var p_halt = model.compute_halt_probability(
        _as_2d(u_0_storage, batch, d),
        _as_1d(modulation_storage, batch),
        alpha=Float32(0.001),
    )

    var difference = p_halt - Float32(0.5)
    var magnitude = difference if difference >= Float32(0.0) else -difference
    assert_true(magnitude < Float32(1e-5))

    u_0_storage.free()
    modulation_storage.free()


def test_halt_probability_bounded_to_unit_interval() raises:
    var d = 8
    var N = 4
    var batch = 1
    seed(1)
    var model = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )

    var u_0_storage = _allocate_zeros(batch * d)
    var modulation_storage = _allocate_zeros(batch)

    for k in range(batch * d):
        u_0_storage[k] = Float32(100.0)   # extreme u_0
    modulation_storage[0] = Float32(0.0)

    var p_halt_high = model.compute_halt_probability(
        _as_2d(u_0_storage, batch, d),
        _as_1d(modulation_storage, batch),
        alpha=Float32(1.0),
    )
    assert_true(p_halt_high >= Float32(0.0))
    assert_true(p_halt_high <= Float32(1.0))

    for k in range(batch * d):
        u_0_storage[k] = Float32(-100.0)
    var p_halt_low = model.compute_halt_probability(
        _as_2d(u_0_storage, batch, d),
        _as_1d(modulation_storage, batch),
        alpha=Float32(1.0),
    )
    assert_true(p_halt_low >= Float32(0.0))
    assert_true(p_halt_low <= Float32(1.0))

    u_0_storage.free()
    modulation_storage.free()


def test_halt_probability_modulation_penalty_raises_p_when_m_low() raises:
    """α·(1 - m^t) penalty term: low m → higher logit → higher p_halt."""
    var d = 8
    var N = 4
    var batch = 1
    seed(2)
    var model = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )

    var u_0_storage = _allocate_zeros(batch * d)
    var modulation_storage = _allocate_zeros(batch)

    modulation_storage[0] = Float32(1.0)
    var p_with_full_modulation = model.compute_halt_probability(
        _as_2d(u_0_storage, batch, d),
        _as_1d(modulation_storage, batch),
        alpha=Float32(5.0),
    )

    modulation_storage[0] = Float32(0.0)
    var p_with_zero_modulation = model.compute_halt_probability(
        _as_2d(u_0_storage, batch, d),
        _as_1d(modulation_storage, batch),
        alpha=Float32(5.0),
    )

    assert_true(p_with_zero_modulation > p_with_full_modulation)

    u_0_storage.free()
    modulation_storage.free()


def test_decode_recovers_exact_embedding_row() raises:
    """Passing embedding[K] as u_0 should decode back to token K (tied-embedding
    consistency check)."""
    var d = 16
    var vocab_size = 1024
    seed(3)
    var encoder = TextEncoder(vocab_size, d, Float32(0.05))

    var embedding = encoder.embedding_table()
    var test_tokens = [97, 98, 132, 200, 500]   # 'a', 'b', <narration>, plus two arbitrary

    var u_0_storage = _allocate_zeros(1 * d)
    for target_token in test_tokens:
        for k in range(d):
            u_0_storage[k] = embedding[target_token, k][0]
        var decoded = encoder.decode_next_token(_as_2d(u_0_storage, 1, d))
        assert_true(decoded == target_token)

    u_0_storage.free()


def test_decode_returns_valid_token_id() raises:
    var d = 8
    var vocab_size = 256
    seed(4)
    var encoder = TextEncoder(vocab_size, d, Float32(0.02))

    var u_0_storage = _allocate_zeros(1 * d)
    for k in range(d):
        u_0_storage[k] = Float32(0.1) * Float32(k)

    var decoded = encoder.decode_next_token(_as_2d(u_0_storage, 1, d))
    assert_true(decoded >= 0)
    assert_true(decoded < vocab_size)

    u_0_storage.free()


def main() raises:
    var suite = TestSuite()
    suite.test[test_halt_probability_defaults_to_half_with_zero_weight]()
    suite.test[test_halt_probability_bounded_to_unit_interval]()
    suite.test[test_halt_probability_modulation_penalty_raises_p_when_m_low]()
    suite.test[test_decode_recovers_exact_embedding_row]()
    suite.test[test_decode_returns_valid_token_id]()
    suite^.run()
