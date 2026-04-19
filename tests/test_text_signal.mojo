"""Mojo TestSuite for TextSignal + TextEncoder (M3a)."""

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
from src.model.contracts import (
    KindSpeech,
    KindNarration,
    NoSubject,
)
from src.model.signals.text import TextEncoder, TextSignal, TokenUNK


fn _all_finite_2d(tensor: Float2D, rows: Int, cols: Int) -> Bool:
    for r in range(rows):
        for c in range(cols):
            var value = tensor[r, c][0]
            if isnan(value) or isinf(value):
                return False
    return True


def test_text_signal_basic_accessors() raises:
    var signal = TextSignal(KindSpeech, 1, String("hello"))
    assert_true(signal.kind() == KindSpeech)
    assert_true(signal.subject_id() == 1)
    assert_true(signal.text() == String("hello"))


def test_text_signal_narration_has_no_subject() raises:
    var signal = TextSignal(KindNarration, NoSubject, String("The door opened."))
    assert_true(signal.kind() == KindNarration)
    assert_true(signal.subject_id() == NoSubject)


def test_text_encoder_ascii_produces_per_char_embeddings() raises:
    var vocab_size = 1024
    var d = 16
    seed(0)
    var encoder = TextEncoder(vocab_size, d, Float32(0.02))

    var text = String("hello")
    var token_count = encoder.token_count(text)
    var output_storage = _allocate_zeros(token_count * d)
    encoder.encode(text, output_storage)
    var embeddings = _as_2d(output_storage, token_count, d)

    assert_true(token_count == 5)
    assert_true(_all_finite_2d(embeddings, token_count, d))
    output_storage.free()


def test_text_encoder_ascii_identity_mapping() raises:
    var vocab_size = 1024
    var d = 8
    seed(1)
    var encoder = TextEncoder(vocab_size, d, Float32(0.02))

    # "abba" — chars 0 and 3 are 'a', chars 1 and 2 are 'b'
    var text = String("abba")
    var token_count = encoder.token_count(text)
    var output_storage = _allocate_zeros(token_count * d)
    encoder.encode(text, output_storage)

    # compare via raw storage indices (decoupled from LayoutTensor)
    # row 0 ('a') equals row 3 ('a')
    for k in range(d):
        var v0 = output_storage[0 * d + k]
        var v3 = output_storage[3 * d + k]
        var diff = v0 - v3
        var magnitude = diff if diff >= Float32(0.0) else -diff
        assert_true(magnitude < Float32(1e-6))

    # row 1 ('b') equals row 2 ('b')
    for k in range(d):
        var v1 = output_storage[1 * d + k]
        var v2 = output_storage[2 * d + k]
        var diff = v1 - v2
        var magnitude = diff if diff >= Float32(0.0) else -diff
        assert_true(magnitude < Float32(1e-6))

    # row 0 ('a') differs from row 1 ('b')
    var any_difference = False
    for k in range(d):
        var diff = output_storage[0 * d + k] - output_storage[1 * d + k]
        var magnitude = diff if diff >= Float32(0.0) else -diff
        if magnitude > Float32(1e-6):
            any_difference = True
            break
    assert_true(any_difference)

    output_storage.free()


def test_text_encoder_unregistered_non_ascii_maps_to_unk() raises:
    var vocab_size = 1024
    var d = 8
    seed(2)
    var encoder = TextEncoder(vocab_size, d, Float32(0.02))

    var text = String("안녕")
    var token_count = encoder.token_count(text)
    var output_storage = _allocate_zeros(token_count * d)
    encoder.encode(text, output_storage)

    var embedding = encoder.embedding_table()
    for row in range(token_count):
        for k in range(d):
            var got = output_storage[row * d + k]
            var expected = embedding[TokenUNK, k][0]
            var diff = got - expected
            var magnitude = diff if diff >= Float32(0.0) else -diff
            assert_true(magnitude < Float32(1e-6))

    output_storage.free()


def test_text_encoder_registered_non_ascii_uses_distinct_token() raises:
    var vocab_size = 2048
    var d = 8
    seed(3)
    var encoder = TextEncoder(vocab_size, d, Float32(0.02))

    encoder.register_corpus_text(String("안녕"))
    assert_true(encoder.tokenizer_vocab_size() == 1024 + 2)

    var text = String("안녕")
    var token_count = encoder.token_count(text)
    var output_storage = _allocate_zeros(token_count * d)
    encoder.encode(text, output_storage)

    var embedding = encoder.embedding_table()
    var at_least_one_row_differs_from_unk = False
    for row in range(token_count):
        for k in range(d):
            var got = output_storage[row * d + k]
            var unk_value = embedding[TokenUNK, k][0]
            var diff = got - unk_value
            var magnitude = diff if diff >= Float32(0.0) else -diff
            if magnitude > Float32(1e-6):
                at_least_one_row_differs_from_unk = True
    assert_true(at_least_one_row_differs_from_unk)

    output_storage.free()


def main() raises:
    var suite = TestSuite()
    suite.test[test_text_signal_basic_accessors]()
    suite.test[test_text_signal_narration_has_no_subject]()
    suite.test[test_text_encoder_ascii_produces_per_char_embeddings]()
    suite.test[test_text_encoder_ascii_identity_mapping]()
    suite.test[test_text_encoder_unregistered_non_ascii_maps_to_unk]()
    suite.test[test_text_encoder_registered_non_ascii_uses_distinct_token]()
    suite^.run()
