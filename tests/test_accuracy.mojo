"""Mojo TestSuite for eval accuracy harness."""

from std.testing import TestSuite, assert_true

from src.data.verifiable_tasks import VerifiableExample
from src.eval.accuracy import (
    accuracy_breakdown_by_key,
    exact_match_accuracy,
    loose_match_accuracy,
)


def _make_example(question: String, answer: String) raises -> VerifiableExample:
    return VerifiableExample(question, answer)


def test_exact_match_all_correct() raises:
    var examples = List[VerifiableExample]()
    examples.append(_make_example(String("q1"), String("a")))
    examples.append(_make_example(String("q2"), String("b")))
    examples.append(_make_example(String("q3"), String("c")))
    var predictions = List[String]()
    predictions.append(String("a"))
    predictions.append(String("b"))
    predictions.append(String("c"))
    var accuracy = exact_match_accuracy(examples, predictions)
    assert_true(accuracy == Float32(1.0))


def test_exact_match_half_correct() raises:
    var examples = List[VerifiableExample]()
    examples.append(_make_example(String("q1"), String("a")))
    examples.append(_make_example(String("q2"), String("b")))
    var predictions = List[String]()
    predictions.append(String("a"))
    predictions.append(String("wrong"))
    var accuracy = exact_match_accuracy(examples, predictions)
    assert_true(accuracy == Float32(0.5))


def test_exact_match_empty_returns_zero() raises:
    var examples = List[VerifiableExample]()
    var predictions = List[String]()
    var accuracy = exact_match_accuracy(examples, predictions)
    assert_true(accuracy == Float32(0.0))


def test_exact_match_length_mismatch_raises() raises:
    var examples = List[VerifiableExample]()
    examples.append(_make_example(String("q1"), String("a")))
    var predictions = List[String]()
    var raised = False
    try:
        var _a = exact_match_accuracy(examples, predictions)
    except Error:
        raised = True
    assert_true(raised)


def test_loose_match_tolerates_whitespace_and_case() raises:
    var examples = List[VerifiableExample]()
    examples.append(_make_example(String("q1"), String("Yes")))
    examples.append(_make_example(String("q2"), String("answer")))
    var predictions = List[String]()
    predictions.append(String("  yes "))
    predictions.append(String("ANSWER\n"))
    var accuracy = loose_match_accuracy(examples, predictions)
    assert_true(accuracy == Float32(1.0))


def test_accuracy_breakdown_by_task_name() raises:
    var examples = List[VerifiableExample]()
    examples.append(_make_example(String("q1"), String("a")))
    examples.append(_make_example(String("q2"), String("b")))
    examples.append(_make_example(String("q3"), String("c")))
    examples.append(_make_example(String("q4"), String("d")))
    var predictions = List[String]()
    predictions.append(String("a"))      # correct
    predictions.append(String("wrong"))  # incorrect
    predictions.append(String("c"))      # correct
    predictions.append(String("d"))      # correct
    var keys = List[String]()
    keys.append(String("addition"))
    keys.append(String("addition"))
    keys.append(String("digit_sum"))
    keys.append(String("digit_sum"))
    var groups = accuracy_breakdown_by_key(examples, predictions, keys)
    assert_true(len(groups) == 2)
    var saw_addition = False
    var saw_digit_sum = False
    for index in range(len(groups)):
        var entry = groups[index].copy()
        if entry.group_key == String("addition"):
            assert_true(entry.total == 2)
            assert_true(entry.correct == 1)
            assert_true(entry.fraction() == Float32(0.5))
            saw_addition = True
        elif entry.group_key == String("digit_sum"):
            assert_true(entry.total == 2)
            assert_true(entry.correct == 2)
            assert_true(entry.fraction() == Float32(1.0))
            saw_digit_sum = True
    assert_true(saw_addition)
    assert_true(saw_digit_sum)


def test_accuracy_breakdown_length_mismatch_raises() raises:
    var examples = List[VerifiableExample]()
    examples.append(_make_example(String("q1"), String("a")))
    var predictions = List[String]()
    predictions.append(String("a"))
    var keys = List[String]()
    var raised = False
    try:
        var _g = accuracy_breakdown_by_key(examples, predictions, keys)
    except Error:
        raised = True
    assert_true(raised)


def main() raises:
    var suite = TestSuite()
    suite.test[test_exact_match_all_correct]()
    suite.test[test_exact_match_half_correct]()
    suite.test[test_exact_match_empty_returns_zero]()
    suite.test[test_exact_match_length_mismatch_raises]()
    suite.test[test_loose_match_tolerates_whitespace_and_case]()
    suite.test[test_accuracy_breakdown_by_task_name]()
    suite.test[test_accuracy_breakdown_length_mismatch_raises]()
    suite^.run()
