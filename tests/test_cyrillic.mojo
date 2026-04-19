"""Mojo TestSuite for Cyrillic / Russian primitives (M4b)."""

from std.testing import TestSuite, assert_true

from src.data.cyrillic import (
    convert_cyrillic_to_lowercase,
    convert_cyrillic_to_uppercase,
    count_russian_vowels,
    cyrillic_to_lowercase_codepoint,
    cyrillic_to_uppercase_codepoint,
    is_cyrillic_letter,
    is_cyrillic_lowercase,
    is_cyrillic_uppercase,
    is_russian_vowel,
)


def test_cyrillic_range_detection() raises:
    assert_true(is_cyrillic_uppercase(0x0410))      # А
    assert_true(is_cyrillic_uppercase(0x042F))      # Я
    assert_true(is_cyrillic_uppercase(0x0401))      # Ё — special case
    assert_true(is_cyrillic_lowercase(0x0430))      # а
    assert_true(is_cyrillic_lowercase(0x044F))      # я
    assert_true(is_cyrillic_lowercase(0x0451))      # ё — special case
    assert_true(not is_cyrillic_letter(0x0041))     # A — Latin
    assert_true(not is_cyrillic_letter(0xC548))     # 안 — Hangul


def test_case_conversion_roundtrip_through_block() raises:
    for uppercase_codepoint in range(0x0410, 0x0430):
        var lowercase_codepoint = cyrillic_to_lowercase_codepoint(uppercase_codepoint)
        var back = cyrillic_to_uppercase_codepoint(lowercase_codepoint)
        assert_true(back == uppercase_codepoint)


def test_case_conversion_yo_letter() raises:
    assert_true(cyrillic_to_lowercase_codepoint(0x0401) == 0x0451)
    assert_true(cyrillic_to_uppercase_codepoint(0x0451) == 0x0401)


def test_russian_vowel_detection() raises:
    assert_true(is_russian_vowel(0x0430))   # а
    assert_true(is_russian_vowel(0x0435))   # е
    assert_true(is_russian_vowel(0x0451))   # ё
    assert_true(is_russian_vowel(0x0438))   # и
    assert_true(is_russian_vowel(0x043E))   # о
    assert_true(is_russian_vowel(0x0443))   # у
    assert_true(is_russian_vowel(0x0410))   # А — uppercase
    assert_true(is_russian_vowel(0x0401))   # Ё — uppercase special
    assert_true(not is_russian_vowel(0x0431))   # б — consonant
    assert_true(not is_russian_vowel(0x044A))   # ъ — hard sign
    assert_true(not is_russian_vowel(0x044C))   # ь — soft sign


def test_count_russian_vowels_in_word() raises:
    # "привет" = п р и в е т → и, е = 2 vowels
    assert_true(count_russian_vowels(String("привет")) == 2)
    # "мир" = м и р → и = 1 vowel
    assert_true(count_russian_vowels(String("мир")) == 1)
    # "ёлка" = ё л к а → ё, а = 2 vowels
    assert_true(count_russian_vowels(String("ёлка")) == 2)


def test_convert_to_uppercase() raises:
    assert_true(
        convert_cyrillic_to_uppercase(String("привет")) == String("ПРИВЕТ")
    )
    assert_true(
        convert_cyrillic_to_uppercase(String("ёлка")) == String("ЁЛКА")
    )


def test_convert_to_lowercase() raises:
    assert_true(
        convert_cyrillic_to_lowercase(String("МИР")) == String("мир")
    )
    assert_true(
        convert_cyrillic_to_lowercase(String("ЁЛКА")) == String("ёлка")
    )


def test_non_cyrillic_chars_stay_unchanged() raises:
    assert_true(
        convert_cyrillic_to_uppercase(String("abc123!")) == String("abc123!")
    )


def main() raises:
    var suite = TestSuite()
    suite.test[test_cyrillic_range_detection]()
    suite.test[test_case_conversion_roundtrip_through_block]()
    suite.test[test_case_conversion_yo_letter]()
    suite.test[test_russian_vowel_detection]()
    suite.test[test_count_russian_vowels_in_word]()
    suite.test[test_convert_to_uppercase]()
    suite.test[test_convert_to_lowercase]()
    suite.test[test_non_cyrillic_chars_stay_unchanged]()
    suite^.run()
