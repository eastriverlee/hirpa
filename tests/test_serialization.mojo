"""Mojo TestSuite for TokenizedExample serialization (M4)."""

from std.random import seed
from std.testing import TestSuite, assert_true

from src.data.batch import TokenizedExample, build_tokenized_batch
from src.data.serialization import (
    deserialize_tokenized_example,
    read_tokenized_examples_from_tsv,
    serialize_tokenized_example,
    write_tokenized_examples_to_tsv,
)
from src.data.tokenizer import GraphemeTokenizer
from src.data.verifiable_tasks import default_ascii_word_bank


def test_serialize_then_deserialize_roundtrip() raises:
    var question_ids = List[Int]()
    question_ids.append(104)
    question_ids.append(105)
    var answer_ids = List[Int]()
    answer_ids.append(111)
    answer_ids.append(107)
    var original = TokenizedExample(question_ids^, answer_ids^)
    var line = serialize_tokenized_example(original)
    var parsed = deserialize_tokenized_example(line)
    assert_true(len(parsed.question_token_ids) == 2)
    assert_true(parsed.question_token_ids[0] == 104)
    assert_true(parsed.question_token_ids[1] == 105)
    assert_true(len(parsed.answer_token_ids) == 2)
    assert_true(parsed.answer_token_ids[0] == 111)
    assert_true(parsed.answer_token_ids[1] == 107)


def test_serialize_format_is_tab_separated_commas() raises:
    var question_ids = List[Int]()
    question_ids.append(1)
    question_ids.append(2)
    question_ids.append(3)
    var answer_ids = List[Int]()
    answer_ids.append(42)
    var example = TokenizedExample(question_ids^, answer_ids^)
    assert_true(serialize_tokenized_example(example) == String("1,2,3\t42"))


def test_deserialize_malformed_raises() raises:
    var raised = False
    try:
        var _e = deserialize_tokenized_example(String("no tab here"))
    except Error:
        raised = True
    assert_true(raised)


def test_file_roundtrip_preserves_all_examples() raises:
    seed(0)
    var tokenizer = GraphemeTokenizer()
    var word_bank = default_ascii_word_bank()
    var original_batch = build_tokenized_batch(tokenizer, word_bank, 8)
    var temp_path = String("/tmp/test_tokenized_batch_roundtrip.tsv")
    write_tokenized_examples_to_tsv(original_batch, temp_path)
    var reloaded = read_tokenized_examples_from_tsv(temp_path)
    assert_true(len(reloaded) == len(original_batch))
    for example_index in range(len(original_batch)):
        var orig = original_batch[example_index].copy()
        var back = reloaded[example_index].copy()
        assert_true(len(orig.question_token_ids) == len(back.question_token_ids))
        for token_index in range(len(orig.question_token_ids)):
            assert_true(
                orig.question_token_ids[token_index]
                == back.question_token_ids[token_index]
            )
        assert_true(len(orig.answer_token_ids) == len(back.answer_token_ids))
        for token_index in range(len(orig.answer_token_ids)):
            assert_true(
                orig.answer_token_ids[token_index]
                == back.answer_token_ids[token_index]
            )


def test_file_skips_comment_lines() raises:
    var temp_path = String("/tmp/test_tokenized_comments.tsv")
    with open(temp_path, "w") as file_handle:
        file_handle.write("# header comment\n")
        file_handle.write("1,2\t3\n")
        file_handle.write("# another\n")
        file_handle.write("4\t5,6\n")
    var loaded = read_tokenized_examples_from_tsv(temp_path)
    assert_true(len(loaded) == 2)


def main() raises:
    var suite = TestSuite()
    suite.test[test_serialize_then_deserialize_roundtrip]()
    suite.test[test_serialize_format_is_tab_separated_commas]()
    suite.test[test_deserialize_malformed_raises]()
    suite.test[test_file_roundtrip_preserves_all_examples]()
    suite.test[test_file_skips_comment_lines]()
    suite^.run()
