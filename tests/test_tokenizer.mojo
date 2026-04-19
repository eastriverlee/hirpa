"""Mojo TestSuite for GraphemeTokenizer (M4a)."""

from std.testing import TestSuite, assert_true

from src.data.tokenizer import (
    GraphemeTokenizer,
    NonAsciiIDStart,
    TokenUNK,
)


def test_ascii_identity() raises:
    var tokenizer = GraphemeTokenizer()
    var token_ids = List[Int]()
    tokenizer.encode(String("hello"), token_ids)
    assert_true(len(token_ids) == 5)
    assert_true(token_ids[0] == 104)  # 'h'
    assert_true(token_ids[1] == 101)  # 'e'
    assert_true(token_ids[2] == 108)  # 'l'
    assert_true(token_ids[3] == 108)  # 'l'
    assert_true(token_ids[4] == 111)  # 'o'


def test_ascii_vocab_size_unchanged_when_only_ascii_seen() raises:
    var tokenizer = GraphemeTokenizer()
    tokenizer.build_from_text(String("hello world"))
    assert_true(tokenizer.vocab_size() == NonAsciiIDStart)


def test_korean_registers_non_ascii_codepoints() raises:
    var tokenizer = GraphemeTokenizer()
    tokenizer.build_from_text(String("안녕"))

    # 안 (U+C548) and 녕 (U+B155) are registered → 2 non-ASCII entries
    assert_true(tokenizer.vocab_size() == NonAsciiIDStart + 2)

    var token_ids = List[Int]()
    tokenizer.encode(String("안녕"), token_ids)
    assert_true(len(token_ids) == 2)
    assert_true(token_ids[0] == NonAsciiIDStart)       # first non-ASCII assigned
    assert_true(token_ids[1] == NonAsciiIDStart + 1)   # second


def test_encoding_is_stable_across_repeated_calls() raises:
    var tokenizer = GraphemeTokenizer()
    tokenizer.build_from_text(String("안녕하세요"))

    var first_pass = List[Int]()
    tokenizer.encode(String("안녕"), first_pass)

    var second_pass = List[Int]()
    tokenizer.encode(String("안녕"), second_pass)

    assert_true(len(first_pass) == len(second_pass))
    for i in range(len(first_pass)):
        assert_true(first_pass[i] == second_pass[i])


def test_unknown_non_ascii_falls_back_to_unk() raises:
    var tokenizer = GraphemeTokenizer()
    tokenizer.build_from_text(String("abc"))

    var token_ids = List[Int]()
    tokenizer.encode(String("a안"), token_ids)
    assert_true(len(token_ids) == 2)
    assert_true(token_ids[0] == 97)          # 'a' ASCII identity
    assert_true(token_ids[1] == TokenUNK)    # 안 not in vocab yet


def test_mixed_multilingual_encoding() raises:
    var tokenizer = GraphemeTokenizer()
    tokenizer.build_from_text(String("한你ñ"))
    # 한 (U+D55C), 你 (U+4F60), ñ (U+00F1) — 3 non-ASCII codepoints
    assert_true(tokenizer.vocab_size() == NonAsciiIDStart + 3)

    var token_ids = List[Int]()
    tokenizer.encode(String("ab한"), token_ids)
    assert_true(len(token_ids) == 3)
    assert_true(token_ids[0] == 97)   # 'a'
    assert_true(token_ids[1] == 98)   # 'b'
    assert_true(token_ids[2] >= NonAsciiIDStart)


def test_codepoint_round_trip_through_token_id() raises:
    var tokenizer = GraphemeTokenizer()
    tokenizer.build_from_text(String("한"))

    var token_ids = List[Int]()
    tokenizer.encode(String("한"), token_ids)
    var recovered_codepoint = tokenizer.codepoint_for_token(token_ids[0])
    assert_true(recovered_codepoint == 0xD55C)


def test_token_count_matches_encoded_length() raises:
    var tokenizer = GraphemeTokenizer()
    tokenizer.build_from_text(String("hello 안녕 Привет"))

    var text = String("hello 안녕")
    var expected = tokenizer.token_count(text)

    var token_ids = List[Int]()
    tokenizer.encode(text, token_ids)
    assert_true(len(token_ids) == expected)


def main() raises:
    var suite = TestSuite()
    suite.test[test_ascii_identity]()
    suite.test[test_ascii_vocab_size_unchanged_when_only_ascii_seen]()
    suite.test[test_korean_registers_non_ascii_codepoints]()
    suite.test[test_encoding_is_stable_across_repeated_calls]()
    suite.test[test_unknown_non_ascii_falls_back_to_unk]()
    suite.test[test_mixed_multilingual_encoding]()
    suite.test[test_codepoint_round_trip_through_token_id]()
    suite.test[test_token_count_matches_encoded_length]()
    suite^.run()
