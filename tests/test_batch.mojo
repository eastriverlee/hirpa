"""Mojo TestSuite for tokenized-batch construction (M4b)."""

from std.random import seed
from std.testing import TestSuite, assert_true

from src.data.batch import (
    TokenizedExample,
    build_tokenized_batch,
    tokenize_verifiable_example,
)
from src.data.tokenizer import GraphemeTokenizer, NonAsciiIDStart
from src.data.verifiable_tasks import (
    VerifiableExample,
    default_ascii_word_bank,
    default_korean_word_bank,
    generate_char_count_example,
    generate_random_example,
    generate_random_korean_example,
)


def test_tokenize_ascii_example_preserves_byte_count() raises:
    var tokenizer = GraphemeTokenizer()
    var example = VerifiableExample(String("hi"), String("ok"))
    var tokenized = tokenize_verifiable_example(tokenizer, example)
    assert_true(len(tokenized.question_token_ids) == 2)
    assert_true(len(tokenized.answer_token_ids) == 2)
    assert_true(tokenized.question_token_ids[0] == 104)
    assert_true(tokenized.question_token_ids[1] == 105)
    assert_true(tokenized.answer_token_ids[0] == 111)
    assert_true(tokenized.answer_token_ids[1] == 107)


def test_ascii_only_batch_stays_in_identity_range() raises:
    seed(0)
    var tokenizer = GraphemeTokenizer()
    var word_bank = default_ascii_word_bank()
    var batch = build_tokenized_batch(tokenizer, word_bank, 8)

    assert_true(len(batch) == 8)
    for example_index in range(len(batch)):
        var example = batch[example_index].copy()
        for token_index in range(len(example.question_token_ids)):
            assert_true(example.question_token_ids[token_index] < 128)
        for token_index in range(len(example.answer_token_ids)):
            assert_true(example.answer_token_ids[token_index] < 128)


def test_ascii_only_batch_does_not_grow_vocab() raises:
    seed(1)
    var tokenizer = GraphemeTokenizer()
    var word_bank = default_ascii_word_bank()
    var _batch = build_tokenized_batch(tokenizer, word_bank, 16)
    assert_true(tokenizer.vocab_size() == NonAsciiIDStart)


def test_non_ascii_example_registers_codepoints_before_encoding() raises:
    var tokenizer = GraphemeTokenizer()
    tokenizer.build_from_text(String("안녕"))
    var example = VerifiableExample(String("안녕"), String("hi"))
    var tokenized = tokenize_verifiable_example(tokenizer, example)
    assert_true(len(tokenized.question_token_ids) == 2)
    assert_true(tokenized.question_token_ids[0] >= NonAsciiIDStart)
    assert_true(tokenized.question_token_ids[1] >= NonAsciiIDStart)
    assert_true(tokenized.answer_token_ids[0] == 104)
    assert_true(tokenized.answer_token_ids[1] == 105)


def test_batch_examples_have_nonempty_sequences() raises:
    seed(2)
    var tokenizer = GraphemeTokenizer()
    var word_bank = default_ascii_word_bank()
    var batch = build_tokenized_batch(tokenizer, word_bank, 4)
    for example_index in range(len(batch)):
        var example = batch[example_index].copy()
        assert_true(len(example.question_token_ids) > 0)
        assert_true(len(example.answer_token_ids) > 0)


def test_generated_char_count_answer_tokenizes_to_digits() raises:
    seed(3)
    var tokenizer = GraphemeTokenizer()
    var word_bank = default_ascii_word_bank()
    var example = generate_char_count_example(word_bank)
    var tokenized = tokenize_verifiable_example(tokenizer, example)
    for token_index in range(len(tokenized.answer_token_ids)):
        var token_id = tokenized.answer_token_ids[token_index]
        assert_true(token_id >= Int(ord("0")))
        assert_true(token_id <= Int(ord("9")))


def test_korean_batch_registers_non_ascii_ids() raises:
    seed(4)
    var tokenizer = GraphemeTokenizer()
    var korean_bank = default_korean_word_bank()
    var example = generate_random_korean_example(korean_bank)
    tokenizer.build_from_text(example.question)
    tokenizer.build_from_text(example.answer)
    var tokenized = tokenize_verifiable_example(tokenizer, example)

    var sees_non_ascii_in_question = False
    for token_index in range(len(tokenized.question_token_ids)):
        if tokenized.question_token_ids[token_index] >= NonAsciiIDStart:
            sees_non_ascii_in_question = True
    assert_true(sees_non_ascii_in_question)


def test_mixed_language_batch_generates_without_error() raises:
    seed(5)
    var tokenizer = GraphemeTokenizer()
    var ascii_bank = default_ascii_word_bank()
    var korean_bank = default_korean_word_bank()

    var total_tokens = 0
    for iteration_index in range(64):
        var use_korean = (iteration_index % 2) == 0
        var example = (
            generate_random_korean_example(korean_bank) if use_korean
            else generate_random_example(ascii_bank)
        )
        tokenizer.build_from_text(example.question)
        tokenizer.build_from_text(example.answer)
        var tokenized = tokenize_verifiable_example(tokenizer, example)
        total_tokens += len(tokenized.question_token_ids)
        total_tokens += len(tokenized.answer_token_ids)
    assert_true(total_tokens > 64)


def test_scale_ten_thousand_ascii_examples_run_fast() raises:
    seed(6)
    var word_bank = default_ascii_word_bank()
    var total_length = 0
    for _ in range(10000):
        var example = generate_random_example(word_bank)
        total_length += len(example.question.as_bytes())
        total_length += len(example.answer.as_bytes())
    assert_true(total_length > 10000)


def main() raises:
    var suite = TestSuite()
    suite.test[test_tokenize_ascii_example_preserves_byte_count]()
    suite.test[test_ascii_only_batch_stays_in_identity_range]()
    suite.test[test_ascii_only_batch_does_not_grow_vocab]()
    suite.test[test_non_ascii_example_registers_codepoints_before_encoding]()
    suite.test[test_batch_examples_have_nonempty_sequences]()
    suite.test[test_generated_char_count_answer_tokenizes_to_digits]()
    suite.test[test_korean_batch_registers_non_ascii_ids]()
    suite.test[test_mixed_language_batch_generates_without_error]()
    suite.test[test_scale_ten_thousand_ascii_examples_run_fast]()
    suite^.run()
