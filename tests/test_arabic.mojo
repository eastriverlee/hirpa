"""Mojo TestSuite for Arabic script primitives (M4b)."""

from std.testing import TestSuite, assert_true

from src.data.arabic import (
    count_arabic_harakat,
    count_arabic_letters,
    is_arabic_harakat,
    is_arabic_letter,
    strip_arabic_harakat,
)


def test_arabic_letter_range_detection() raises:
    assert_true(is_arabic_letter(0x0621))      # ء hamza
    assert_true(is_arabic_letter(0x0628))      # ب ba
    assert_true(is_arabic_letter(0x064A))      # ي ya — last
    assert_true(not is_arabic_letter(0x064B))  # fatha — harakat
    assert_true(not is_arabic_letter(0x0041))  # A


def test_arabic_harakat_range_detection() raises:
    assert_true(is_arabic_harakat(0x064B))     # ً fathatan
    assert_true(is_arabic_harakat(0x064E))     # َ fatha
    assert_true(is_arabic_harakat(0x0650))     # ِ kasra
    assert_true(is_arabic_harakat(0x0652))     # ْ sukun — last
    assert_true(not is_arabic_harakat(0x0628)) # ب — letter
    assert_true(not is_arabic_harakat(0x0041)) # A


def test_count_arabic_letters_in_word() raises:
    # مرحبا (marhaba) = م ر ح ب ا → 5 letters
    assert_true(count_arabic_letters(String("مرحبا")) == 5)
    # كتاب (kitab) = ك ت ا ب → 4 letters
    assert_true(count_arabic_letters(String("كتاب")) == 4)


def test_count_arabic_letters_ignores_harakat() raises:
    # مَرْحَبًا — same 5 letters with 4 harakat marks
    assert_true(count_arabic_letters(String("مَرْحَبًا")) == 5)


def test_count_arabic_harakat_in_word() raises:
    # مَرْحَبًا — fatha, sukun, fatha, fathatan = 4 harakat
    assert_true(count_arabic_harakat(String("مَرْحَبًا")) == 4)
    # Bare word has 0 harakat
    assert_true(count_arabic_harakat(String("مرحبا")) == 0)


def test_strip_harakat_removes_only_diacritics() raises:
    assert_true(strip_arabic_harakat(String("مَرْحَبًا")) == String("مرحبا"))
    assert_true(strip_arabic_harakat(String("كِتَابٌ")) == String("كتاب"))


def test_strip_harakat_on_bare_word_is_identity() raises:
    assert_true(strip_arabic_harakat(String("مرحبا")) == String("مرحبا"))


def test_non_arabic_chars_stay_unchanged_through_strip() raises:
    assert_true(strip_arabic_harakat(String("Hello مَرْحَبًا!")) == String("Hello مرحبا!"))


def main() raises:
    var suite = TestSuite()
    suite.test[test_arabic_letter_range_detection]()
    suite.test[test_arabic_harakat_range_detection]()
    suite.test[test_count_arabic_letters_in_word]()
    suite.test[test_count_arabic_letters_ignores_harakat]()
    suite.test[test_count_arabic_harakat_in_word]()
    suite.test[test_strip_harakat_removes_only_diacritics]()
    suite.test[test_strip_harakat_on_bare_word_is_identity]()
    suite.test[test_non_arabic_chars_stay_unchanged_through_strip]()
    suite^.run()
