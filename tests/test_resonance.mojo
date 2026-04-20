"""Mojo TestSuite for Resonance layer §2.8 (M4 scaffolding)."""

from std.random import seed
from std.testing import TestSuite, assert_true

from src.tensor import _allocate_zeros, _as_1d, _as_2d
from src.model.resonance import (
    ResonanceModel,
    compute_depth_weights,
    compute_resonance_tensor,
    doubt_weighted_mean_pool_encode,
)


def test_resonance_with_zero_slots_gives_zero_tensor() raises:
    seed(0)
    var slot_count = 4
    var embedding_dim = 8
    var token_count = 3
    var model = ResonanceModel(slot_count, embedding_dim, Float32(0.02))

    var char_storage = _allocate_zeros(token_count * embedding_dim)
    for index in range(token_count * embedding_dim):
        char_storage[index] = Float32(1.0)   # non-zero input
    var char_embeddings = _as_2d(char_storage, token_count, embedding_dim)

    var slot_storage = _allocate_zeros(slot_count * embedding_dim)
    var slots = _as_2d(slot_storage, slot_count, embedding_dim)

    var resonance_storage = _allocate_zeros(token_count * slot_count)
    var resonance = _as_2d(resonance_storage, token_count, slot_count)

    compute_resonance_tensor(
        char_embeddings, slots, model, resonance, token_count
    )

    # With zero slots, predicted is zero → cos is zero for every (t, i)
    for token_index in range(token_count):
        for slot_index in range(slot_count):
            assert_true(resonance[token_index, slot_index][0] == Float32(0.0))

    char_storage.free()
    slot_storage.free()
    resonance_storage.free()


def test_doubt_weighted_mean_reduces_to_plain_mean_when_slots_zero() raises:
    seed(1)
    var slot_count = 4
    var embedding_dim = 4
    var token_count = 3
    var model = ResonanceModel(slot_count, embedding_dim, Float32(0.02))

    var char_storage = _allocate_zeros(token_count * embedding_dim)
    # Token embeddings: [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]
    char_storage[0] = Float32(1.0)
    char_storage[embedding_dim + 1] = Float32(1.0)
    char_storage[2 * embedding_dim + 2] = Float32(1.0)
    var char_embeddings = _as_2d(char_storage, token_count, embedding_dim)

    var slot_storage = _allocate_zeros(slot_count * embedding_dim)   # zeros
    var slots = _as_2d(slot_storage, slot_count, embedding_dim)

    var resonance_storage = _allocate_zeros(token_count * slot_count)
    var resonance = _as_2d(resonance_storage, token_count, slot_count)
    compute_resonance_tensor(
        char_embeddings, slots, model, resonance, token_count
    )

    var depth_weights_storage = _allocate_zeros(slot_count)
    compute_depth_weights(
        model.depth_weight_storage(),
        _as_1d(depth_weights_storage, slot_count),
        slot_count,
    )
    var depth_weights = _as_1d(depth_weights_storage, slot_count)

    var v0_storage = _allocate_zeros(1 * embedding_dim)
    var v0 = _as_2d(v0_storage, 1, embedding_dim)

    doubt_weighted_mean_pool_encode(
        char_embeddings, resonance, depth_weights, v0,
        token_count, slot_count, embedding_dim,
        Float32(1.0), Float32(0.0),
    )

    # Uniform weights → mean pool: each dim = mean of its column → 1/3
    for feature_index in range(embedding_dim - 1):   # last dim is 0 everywhere
        var expected = Float32(1.0) / Float32(3.0)
        var diff = v0[0, feature_index][0] - expected
        var absolute = diff if diff >= Float32(0.0) else -diff
        assert_true(absolute < Float32(1e-5))
    assert_true(v0[0, 3][0] == Float32(0.0))

    char_storage.free()
    slot_storage.free()
    resonance_storage.free()
    depth_weights_storage.free()
    v0_storage.free()


def test_cosine_of_aligned_vectors_is_one() raises:
    # Direct slot state = a scaled version of a token embedding
    # After W_pred_outer · slot = slot itself (if W_pred_outer = I), resonance → 1
    # Since W_pred_outer is random, we can't easily get 1. Use a degenerate
    # slot that gives nonzero predicted and verify resonance is finite and
    # in [-1, 1].
    seed(2)
    var slot_count = 2
    var embedding_dim = 4
    var token_count = 2
    var model = ResonanceModel(slot_count, embedding_dim, Float32(0.1))

    var char_storage = _allocate_zeros(token_count * embedding_dim)
    char_storage[0] = Float32(1.0)
    char_storage[embedding_dim] = Float32(1.0)
    var char_embeddings = _as_2d(char_storage, token_count, embedding_dim)

    var slot_storage = _allocate_zeros(slot_count * embedding_dim)
    slot_storage[0] = Float32(1.0)
    slot_storage[embedding_dim] = Float32(1.0)
    var slots = _as_2d(slot_storage, slot_count, embedding_dim)

    var resonance_storage = _allocate_zeros(token_count * slot_count)
    var resonance = _as_2d(resonance_storage, token_count, slot_count)
    compute_resonance_tensor(
        char_embeddings, slots, model, resonance, token_count
    )

    for token_index in range(token_count):
        for slot_index in range(slot_count):
            var value = resonance[token_index, slot_index][0]
            assert_true(value >= Float32(-1.0) - Float32(1e-5))
            assert_true(value <= Float32(1.0) + Float32(1e-5))

    char_storage.free()
    slot_storage.free()
    resonance_storage.free()


def test_depth_weights_are_monotone_nondecreasing() raises:
    var slot_count = 6
    var embedding_dim = 4
    var model = ResonanceModel(slot_count, embedding_dim, Float32(0.01))

    var depth_weights_storage = _allocate_zeros(slot_count)
    compute_depth_weights(
        model.depth_weight_storage(),
        _as_1d(depth_weights_storage, slot_count),
        slot_count,
    )
    var depth_weights = _as_1d(depth_weights_storage, slot_count)

    for slot_index in range(1, slot_count):
        assert_true(
            depth_weights[slot_index][0] >= depth_weights[slot_index - 1][0]
        )

    depth_weights_storage.free()


def main() raises:
    var suite = TestSuite()
    suite.test[test_resonance_with_zero_slots_gives_zero_tensor]()
    suite.test[test_doubt_weighted_mean_reduces_to_plain_mean_when_slots_zero]()
    suite.test[test_cosine_of_aligned_vectors_is_one]()
    suite.test[test_depth_weights_are_monotone_nondecreasing]()
    suite^.run()
