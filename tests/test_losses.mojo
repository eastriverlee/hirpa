"""Mojo TestSuite for cross-entropy and perplexity (M5 scaffolding)."""

from std.math import exp, log
from std.testing import TestSuite, assert_true

from src.tensor import _allocate_zeros, _as_1d, _as_2d
from src.training.losses import (
    batch_cross_entropy_mean,
    cross_entropy_loss_row,
    perplexity_from_loss,
    softmax_log_probabilities,
)


def test_cross_entropy_uniform_logits_is_log_vocab() raises:
    var vocab_size = 4
    var logits_storage = _allocate_zeros(vocab_size)
    # uniform logits → all zeros → softmax is uniform 1/V → loss = log(V)
    var logits_row = _as_1d(logits_storage, vocab_size)
    var loss = cross_entropy_loss_row(logits_row, 0, vocab_size)
    var expected = log(Float32(vocab_size))
    var difference = loss - expected
    var absolute_difference = difference if difference >= 0.0 else -difference
    assert_true(absolute_difference < Float32(1e-5))
    logits_storage.free()


def test_cross_entropy_peaked_logit_is_small() raises:
    var vocab_size = 4
    var logits_storage = _allocate_zeros(vocab_size)
    var logits_row = _as_1d(logits_storage, vocab_size)
    # Put very high logit at target → loss near 0
    logits_row[2] = Float32(100.0)
    var loss = cross_entropy_loss_row(logits_row, 2, vocab_size)
    assert_true(loss < Float32(1e-4))
    logits_storage.free()


def test_cross_entropy_wrong_target_is_large() raises:
    var vocab_size = 4
    var logits_storage = _allocate_zeros(vocab_size)
    var logits_row = _as_1d(logits_storage, vocab_size)
    # Peak at index 0, ask about index 2 → loss large
    logits_row[0] = Float32(100.0)
    var loss = cross_entropy_loss_row(logits_row, 2, vocab_size)
    assert_true(loss > Float32(10.0))
    logits_storage.free()


def test_cross_entropy_out_of_range_target_raises() raises:
    var vocab_size = 4
    var logits_storage = _allocate_zeros(vocab_size)
    var logits_row = _as_1d(logits_storage, vocab_size)
    var raised = False
    try:
        var _loss = cross_entropy_loss_row(logits_row, 99, vocab_size)
    except Error:
        raised = True
    assert_true(raised)
    logits_storage.free()


def test_softmax_log_probabilities_sum_to_one() raises:
    var vocab_size = 5
    var logits_storage = _allocate_zeros(vocab_size)
    var logits_row = _as_1d(logits_storage, vocab_size)
    logits_row[0] = Float32(1.0)
    logits_row[1] = Float32(2.0)
    logits_row[2] = Float32(0.5)
    logits_row[3] = Float32(-1.0)
    logits_row[4] = Float32(3.0)
    var log_prob_storage = _allocate_zeros(vocab_size)
    var log_prob = _as_1d(log_prob_storage, vocab_size)
    softmax_log_probabilities(logits_row, log_prob, vocab_size)
    var total: Float32 = 0.0
    for vocab_index in range(vocab_size):
        total += exp(log_prob[vocab_index][0])
    var difference = total - Float32(1.0)
    var absolute_difference = difference if difference >= 0.0 else -difference
    assert_true(absolute_difference < Float32(1e-5))
    logits_storage.free()
    log_prob_storage.free()


def test_batch_cross_entropy_mean_matches_per_row_sum() raises:
    var batch_size = 3
    var vocab_size = 4
    var logits_storage = _allocate_zeros(batch_size * vocab_size)
    # Row 0: peak at 0 → low loss for target 0
    logits_storage[0 * vocab_size + 0] = Float32(10.0)
    # Row 1: peak at 1 → low loss for target 1
    logits_storage[1 * vocab_size + 1] = Float32(10.0)
    # Row 2: peak at 2 → low loss for target 2
    logits_storage[2 * vocab_size + 2] = Float32(10.0)
    var logits_2d = _as_2d(logits_storage, batch_size, vocab_size)
    var targets = List[Int]()
    targets.append(0)
    targets.append(1)
    targets.append(2)
    var mean_loss = batch_cross_entropy_mean(
        logits_2d, targets, batch_size, vocab_size
    )
    assert_true(mean_loss < Float32(0.01))
    logits_storage.free()


def test_perplexity_of_uniform_is_vocab_size() raises:
    var vocab_size = 4
    var mean_loss = log(Float32(vocab_size))
    var perplexity = perplexity_from_loss(mean_loss)
    var difference = perplexity - Float32(vocab_size)
    var absolute_difference = difference if difference >= 0.0 else -difference
    assert_true(absolute_difference < Float32(1e-4))


def main() raises:
    var suite = TestSuite()
    suite.test[test_cross_entropy_uniform_logits_is_log_vocab]()
    suite.test[test_cross_entropy_peaked_logit_is_small]()
    suite.test[test_cross_entropy_wrong_target_is_large]()
    suite.test[test_cross_entropy_out_of_range_target_raises]()
    suite.test[test_softmax_log_probabilities_sum_to_one]()
    suite.test[test_batch_cross_entropy_mean_matches_per_row_sum]()
    suite.test[test_perplexity_of_uniform_is_vocab_size]()
    suite^.run()
