"""Mojo TestSuite for Devanagari / Hindi primitives (M4b)."""

from std.testing import TestSuite, assert_true

from src.data.devanagari import (
    attach_matra_to_consonant,
    count_devanagari_letters,
    count_devanagari_matras,
    extract_base_consonant,
    is_devanagari_consonant,
    is_devanagari_independent_vowel,
    is_devanagari_letter,
    is_devanagari_matra,
    strip_devanagari_matras,
)


def test_devanagari_independent_vowel_range() raises:
    assert_true(is_devanagari_independent_vowel(0x0905))    # अ
    assert_true(is_devanagari_independent_vowel(0x0906))    # आ
    assert_true(is_devanagari_independent_vowel(0x0914))    # औ — last
    assert_true(not is_devanagari_independent_vowel(0x0915)) # क — consonant
    assert_true(not is_devanagari_independent_vowel(0x0041)) # A


def test_devanagari_consonant_range() raises:
    assert_true(is_devanagari_consonant(0x0915))     # क
    assert_true(is_devanagari_consonant(0x0928))     # न
    assert_true(is_devanagari_consonant(0x0939))     # ह — last
    assert_true(not is_devanagari_consonant(0x0905)) # अ — vowel
    assert_true(not is_devanagari_consonant(0x093E)) # ा — matra


def test_devanagari_letter_union() raises:
    assert_true(is_devanagari_letter(0x0915))   # क — consonant
    assert_true(is_devanagari_letter(0x0905))   # अ — vowel
    assert_true(not is_devanagari_letter(0x093E)) # ा — matra


def test_devanagari_matra_range() raises:
    assert_true(is_devanagari_matra(0x093E))    # ा
    assert_true(is_devanagari_matra(0x0940))    # ी
    assert_true(is_devanagari_matra(0x094C))    # ौ — last
    assert_true(not is_devanagari_matra(0x0915)) # क — consonant
    assert_true(not is_devanagari_matra(0x094D)) # ् — virama (not matra)


def test_count_devanagari_letters_in_word() raises:
    # नमस्ते = न(consonant) + म(consonant) + स(consonant) + ् (virama, skipped) + त(consonant) + े(matra, skipped)
    # Letters: न, म, स, त = 4
    assert_true(count_devanagari_letters(String("नमस्ते")) == 4)
    # घर = घ + र → 2 consonants
    assert_true(count_devanagari_letters(String("घर")) == 2)
    # पानी = प + ा(matra) + न + ी(matra) → 2 consonants
    assert_true(count_devanagari_letters(String("पानी")) == 2)


def test_count_devanagari_matras_in_word() raises:
    # नमस्ते has 1 matra (े)
    assert_true(count_devanagari_matras(String("नमस्ते")) == 1)
    # पानी has 2 matras (ा, ी)
    assert_true(count_devanagari_matras(String("पानी")) == 2)
    # घर has no matras
    assert_true(count_devanagari_matras(String("घर")) == 0)


def test_strip_matras_removes_only_matras() raises:
    # पानी → पन (both matras removed)
    assert_true(strip_devanagari_matras(String("पानी")) == String("पन"))


def test_non_devanagari_chars_stay_unchanged() raises:
    assert_true(
        strip_devanagari_matras(String("Hello पानी")) == String("Hello पन")
    )


def test_attach_matra_produces_syllable() raises:
    # क (0x0915) + ा (0x093E) = का (ka)
    assert_true(
        attach_matra_to_consonant(0x0915, 0x093E) == String("का")
    )
    # न (0x0928) + ी (0x0940) = नी (nī)
    assert_true(
        attach_matra_to_consonant(0x0928, 0x0940) == String("नी")
    )
    # क (0x0915) + ु (0x0941) = कु (ku)
    assert_true(
        attach_matra_to_consonant(0x0915, 0x0941) == String("कु")
    )


def test_attach_matra_rejects_invalid_inputs() raises:
    # Non-consonant base
    var raised_first = False
    try:
        var _syllable = attach_matra_to_consonant(0x0041, 0x093E)  # A + ा
    except Error:
        raised_first = True
    assert_true(raised_first)
    # Non-matra second argument
    var raised_second = False
    try:
        var _syllable = attach_matra_to_consonant(0x0915, 0x0915)  # क + क
    except Error:
        raised_second = True
    assert_true(raised_second)


def test_extract_base_consonant_from_syllable() raises:
    # का → क
    assert_true(extract_base_consonant(String("का")) == 0x0915)
    # नी → न
    assert_true(extract_base_consonant(String("नी")) == 0x0928)
    # ह (bare consonant, no matra)
    assert_true(extract_base_consonant(String("ह")) == 0x0939)


def main() raises:
    var suite = TestSuite()
    suite.test[test_devanagari_independent_vowel_range]()
    suite.test[test_devanagari_consonant_range]()
    suite.test[test_devanagari_letter_union]()
    suite.test[test_devanagari_matra_range]()
    suite.test[test_count_devanagari_letters_in_word]()
    suite.test[test_count_devanagari_matras_in_word]()
    suite.test[test_strip_matras_removes_only_matras]()
    suite.test[test_non_devanagari_chars_stay_unchanged]()
    suite.test[test_attach_matra_produces_syllable]()
    suite.test[test_attach_matra_rejects_invalid_inputs]()
    suite.test[test_extract_base_consonant_from_syllable]()
    suite^.run()
