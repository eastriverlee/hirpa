"""Mojo TestSuite for batch iteration utilities (M4)."""

from std.random import seed
from std.testing import TestSuite, assert_true

from src.data.batch import TokenizedExample, build_tokenized_batch
from src.data.batch_iterator import (
    partition_into_fixed_batches,
    shuffle_tokenized_examples_in_place,
)
from src.data.tokenizer import GraphemeTokenizer
from src.data.verifiable_tasks import default_ascii_word_bank


def _build_batch(example_count: Int) raises -> List[TokenizedExample]:
    var tokenizer = GraphemeTokenizer()
    var word_bank = default_ascii_word_bank()
    return build_tokenized_batch(tokenizer, word_bank, example_count)


def test_shuffle_preserves_length_and_elements() raises:
    seed(0)
    var examples = _build_batch(16)
    var original_first_lengths = List[Int]()
    for example_index in range(len(examples)):
        original_first_lengths.append(len(examples[example_index].question_token_ids))
    shuffle_tokenized_examples_in_place(examples)
    assert_true(len(examples) == 16)
    var total_lengths_after = 0
    for example_index in range(len(examples)):
        total_lengths_after += len(examples[example_index].question_token_ids)
    var total_lengths_before = 0
    for lengths_index in range(len(original_first_lengths)):
        total_lengths_before += original_first_lengths[lengths_index]
    # Same questions, just reordered → total length preserved
    assert_true(total_lengths_after == total_lengths_before)


def test_shuffle_actually_reorders_some_elements() raises:
    seed(1)
    var examples = _build_batch(32)
    var original_firsts = List[Int]()
    for example_index in range(len(examples)):
        original_firsts.append(examples[example_index].question_token_ids[0])
    shuffle_tokenized_examples_in_place(examples)
    var any_differed = False
    for example_index in range(len(examples)):
        if examples[example_index].question_token_ids[0] != original_firsts[example_index]:
            any_differed = True
    assert_true(any_differed)


def test_partition_into_fixed_batches_drops_partial_by_default() raises:
    seed(2)
    var examples = _build_batch(10)  # 10 examples with batch_size 4 → 2 full batches, 2 leftover
    var batches = partition_into_fixed_batches(examples, 4, False)
    assert_true(len(batches) == 2)
    assert_true(len(batches[0]) == 4)
    assert_true(len(batches[1]) == 4)


def test_partition_into_fixed_batches_keeps_partial_when_asked() raises:
    seed(3)
    var examples = _build_batch(10)
    var batches = partition_into_fixed_batches(examples, 4, True)
    assert_true(len(batches) == 3)
    assert_true(len(batches[0]) == 4)
    assert_true(len(batches[1]) == 4)
    assert_true(len(batches[2]) == 2)


def test_partition_even_split_produces_exact_batches() raises:
    seed(4)
    var examples = _build_batch(16)
    var batches = partition_into_fixed_batches(examples, 4, False)
    assert_true(len(batches) == 4)
    for batch_index in range(len(batches)):
        assert_true(len(batches[batch_index]) == 4)


def test_partition_rejects_non_positive_batch_size() raises:
    seed(5)
    var examples = _build_batch(4)
    var raised = False
    try:
        var _b = partition_into_fixed_batches(examples, 0, False)
    except Error:
        raised = True
    assert_true(raised)


def main() raises:
    var suite = TestSuite()
    suite.test[test_shuffle_preserves_length_and_elements]()
    suite.test[test_shuffle_actually_reorders_some_elements]()
    suite.test[test_partition_into_fixed_batches_drops_partial_by_default]()
    suite.test[test_partition_into_fixed_batches_keeps_partial_when_asked]()
    suite.test[test_partition_even_split_produces_exact_batches]()
    suite.test[test_partition_rejects_non_positive_batch_size]()
    suite^.run()
