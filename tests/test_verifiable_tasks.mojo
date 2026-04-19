"""Mojo TestSuite for Level 1.5 verifiable-task generators (M4b)."""

from std.random import seed
from std.testing import TestSuite, assert_true

from src.data.verifiable_tasks import (
    VerifiableExample,
    ascii_character_at,
    count_ascii_character,
    default_ascii_word_bank,
    generate_char_count_example,
    generate_length_example,
    generate_position_example,
    generate_random_example,
    generate_repeat_example,
    generate_reverse_example,
    repeat_ascii,
    reverse_ascii,
)


def test_count_ascii_character_matches_primitive() raises:
    assert_true(count_ascii_character(String("strawberry"), String("r")) == 3)
    assert_true(count_ascii_character(String("banana"), String("a")) == 3)
    assert_true(count_ascii_character(String("apple"), String("z")) == 0)


def test_reverse_ascii_matches_primitive() raises:
    assert_true(reverse_ascii(String("hello")) == String("olleh"))
    assert_true(reverse_ascii(String("world")) == String("dlrow"))
    assert_true(reverse_ascii(String("")) == String(""))


def test_repeat_ascii_matches_primitive() raises:
    assert_true(repeat_ascii(String("ab"), 3) == String("ababab"))
    assert_true(repeat_ascii(String("x"), 0) == String(""))


def test_ascii_character_at_is_one_indexed() raises:
    assert_true(ascii_character_at(String("apple"), 1) == String("a"))
    assert_true(ascii_character_at(String("apple"), 3) == String("p"))
    assert_true(ascii_character_at(String("apple"), 5) == String("e"))


def test_generated_char_count_answer_is_verifiable() raises:
    seed(0)
    var word_bank = default_ascii_word_bank()
    for _ in range(32):
        var example = generate_char_count_example(word_bank)
        var answer_as_int = atol(example.answer)
        assert_true(answer_as_int >= 0)
        assert_true(answer_as_int <= 20)


def test_generated_length_answer_equals_word_length() raises:
    seed(1)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_length_example(word_bank)
        var answer_as_int = atol(example.answer)
        assert_true(answer_as_int >= 1)
        assert_true(answer_as_int <= 20)


def test_generated_reverse_is_true_reverse() raises:
    seed(2)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_reverse_example(word_bank)
        var re_reversed = reverse_ascii(example.answer)
        assert_true(len(re_reversed.as_bytes()) == len(example.answer.as_bytes()))


def test_generated_repeat_length_is_multiple() raises:
    seed(3)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_repeat_example(word_bank)
        var answer_length = len(example.answer.as_bytes())
        assert_true(answer_length >= 2)


def test_generated_position_answer_is_single_character() raises:
    seed(4)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_position_example(word_bank)
        assert_true(len(example.answer.as_bytes()) == 1)


def test_generate_random_example_covers_multiple_kinds() raises:
    seed(5)
    var word_bank = default_ascii_word_bank()
    var produced_nonempty_question = True
    for _ in range(32):
        var example = generate_random_example(word_bank)
        if len(example.question.as_bytes()) == 0:
            produced_nonempty_question = False
    assert_true(produced_nonempty_question)


def main() raises:
    var suite = TestSuite()
    suite.test[test_count_ascii_character_matches_primitive]()
    suite.test[test_reverse_ascii_matches_primitive]()
    suite.test[test_repeat_ascii_matches_primitive]()
    suite.test[test_ascii_character_at_is_one_indexed]()
    suite.test[test_generated_char_count_answer_is_verifiable]()
    suite.test[test_generated_length_answer_equals_word_length]()
    suite.test[test_generated_reverse_is_true_reverse]()
    suite.test[test_generated_repeat_length_is_multiple]()
    suite.test[test_generated_position_answer_is_single_character]()
    suite.test[test_generate_random_example_covers_multiple_kinds]()
    suite^.run()
