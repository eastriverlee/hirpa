"""Mojo TestSuite for arithmetic primitives (M4b)."""

from std.testing import TestSuite, assert_true

from src.data.arithmetic import (
    add,
    count_digits,
    is_number_palindrome,
    max_digit,
    min_digit,
    multiply,
    reverse_digits_string,
    sorted_digits_ascending_string,
    subtract,
    sum_of_digits,
)


def test_sum_of_digits_basic() raises:
    assert_true(sum_of_digits(123) == 6)
    assert_true(sum_of_digits(0) == 0)
    assert_true(sum_of_digits(9999) == 36)
    assert_true(sum_of_digits(7) == 7)


def test_count_digits_basic() raises:
    assert_true(count_digits(0) == 1)
    assert_true(count_digits(7) == 1)
    assert_true(count_digits(42) == 2)
    assert_true(count_digits(12345) == 5)


def test_reverse_digits_string() raises:
    assert_true(reverse_digits_string(0) == String("0"))
    assert_true(reverse_digits_string(123) == String("321"))
    assert_true(reverse_digits_string(100) == String("001"))
    assert_true(reverse_digits_string(12345) == String("54321"))


def test_sorted_digits_ascending_string() raises:
    assert_true(sorted_digits_ascending_string(0) == String("0"))
    assert_true(sorted_digits_ascending_string(321) == String("123"))
    assert_true(sorted_digits_ascending_string(9521) == String("1259"))


def test_max_and_min_digit() raises:
    assert_true(max_digit(0) == 0)
    assert_true(max_digit(149) == 9)
    assert_true(max_digit(321) == 3)
    assert_true(min_digit(149) == 1)
    assert_true(min_digit(321) == 1)
    assert_true(min_digit(987) == 7)


def test_is_number_palindrome() raises:
    assert_true(is_number_palindrome(0))
    assert_true(is_number_palindrome(7))
    assert_true(is_number_palindrome(121))
    assert_true(is_number_palindrome(12321))
    assert_true(not is_number_palindrome(123))
    assert_true(not is_number_palindrome(-121))


def test_add_subtract_multiply() raises:
    assert_true(add(7, 5) == 12)
    assert_true(subtract(10, 3) == 7)
    assert_true(multiply(6, 8) == 48)
    assert_true(add(-5, 12) == 7)


def test_reverse_negative_raises() raises:
    var raised = False
    try:
        var _s = reverse_digits_string(-5)
    except Error:
        raised = True
    assert_true(raised)


def main() raises:
    var suite = TestSuite()
    suite.test[test_sum_of_digits_basic]()
    suite.test[test_count_digits_basic]()
    suite.test[test_reverse_digits_string]()
    suite.test[test_sorted_digits_ascending_string]()
    suite.test[test_max_and_min_digit]()
    suite.test[test_is_number_palindrome]()
    suite.test[test_add_subtract_multiply]()
    suite.test[test_reverse_negative_raises]()
    suite^.run()
