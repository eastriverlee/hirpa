"""Mojo TestSuite for Latin diacritic primitives (M4b)."""

from std.testing import TestSuite, assert_true

from src.data.latin_diacritics import (
    count_diacritics,
    has_diacritic,
    strip_diacritic_codepoint,
    strip_diacritics,
)


def test_strip_single_codepoint_lowercase_vowels() raises:
    assert_true(strip_diacritic_codepoint(0x00E0) == String("a"))  # à
    assert_true(strip_diacritic_codepoint(0x00E9) == String("e"))  # é
    assert_true(strip_diacritic_codepoint(0x00EF) == String("i"))  # ï
    assert_true(strip_diacritic_codepoint(0x00F6) == String("o"))  # ö
    assert_true(strip_diacritic_codepoint(0x00FC) == String("u"))  # ü


def test_strip_multichar_expansions() raises:
    assert_true(strip_diacritic_codepoint(0x00DF) == String("ss"))  # ß
    assert_true(strip_diacritic_codepoint(0x00E6) == String("ae"))  # æ
    assert_true(strip_diacritic_codepoint(0x0153) == String("oe"))  # œ


def test_strip_uppercase_variants() raises:
    assert_true(strip_diacritic_codepoint(0x00C0) == String("A"))   # À
    assert_true(strip_diacritic_codepoint(0x00C7) == String("C"))   # Ç
    assert_true(strip_diacritic_codepoint(0x00D6) == String("O"))   # Ö
    assert_true(strip_diacritic_codepoint(0x00D1) == String("N"))   # Ñ
    assert_true(strip_diacritic_codepoint(0x0152) == String("OE"))  # Œ
    assert_true(strip_diacritic_codepoint(0x0178) == String("Y"))   # Ÿ


def test_non_diacritic_codepoint_is_unchanged() raises:
    assert_true(strip_diacritic_codepoint(0x0061) == String("a"))
    assert_true(strip_diacritic_codepoint(0x00D7) == String(chr(0x00D7)))  # × stays


def test_has_diacritic_detection() raises:
    assert_true(has_diacritic(0x00E9))   # é
    assert_true(has_diacritic(0x00DF))   # ß
    assert_true(has_diacritic(0x0153))   # œ
    assert_true(has_diacritic(0x0178))   # Ÿ
    assert_true(not has_diacritic(0x0041))   # A
    assert_true(not has_diacritic(0x00D7))   # × — multiplication sign
    assert_true(not has_diacritic(0x00F7))   # ÷ — division sign


def test_strip_whole_word() raises:
    assert_true(strip_diacritics(String("café")) == String("cafe"))
    assert_true(strip_diacritics(String("niño")) == String("nino"))
    assert_true(strip_diacritics(String("über")) == String("uber"))
    assert_true(strip_diacritics(String("straße")) == String("strasse"))
    assert_true(strip_diacritics(String("œuvre")) == String("oeuvre"))
    assert_true(strip_diacritics(String("garçon")) == String("garcon"))


def test_ascii_word_passes_through_unchanged() raises:
    assert_true(strip_diacritics(String("hello")) == String("hello"))


def test_count_diacritics_in_word() raises:
    assert_true(count_diacritics(String("café")) == 1)
    assert_true(count_diacritics(String("naïve")) == 1)
    assert_true(count_diacritics(String("être")) == 1)
    assert_true(count_diacritics(String("hello")) == 0)
    assert_true(count_diacritics(String("Ñoño")) == 2)


def main() raises:
    var suite = TestSuite()
    suite.test[test_strip_single_codepoint_lowercase_vowels]()
    suite.test[test_strip_multichar_expansions]()
    suite.test[test_strip_uppercase_variants]()
    suite.test[test_non_diacritic_codepoint_is_unchanged]()
    suite.test[test_has_diacritic_detection]()
    suite.test[test_strip_whole_word]()
    suite.test[test_ascii_word_passes_through_unchanged]()
    suite.test[test_count_diacritics_in_word]()
    suite^.run()
