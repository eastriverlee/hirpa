"""Mojo TestSuite for French elision rules (M4c)."""

from std.random import seed
from std.testing import TestSuite, assert_true

from src.data.slot_filling_fr import (
    default_french_noun_bank,
    default_french_short_word_bank,
    elide_short_word,
    generate_french_elided_phrase,
    starts_with_french_vowel,
)


def test_starts_with_vowel_basic() raises:
    assert_true(starts_with_french_vowel(String("arbre")))
    assert_true(starts_with_french_vowel(String("école")))
    assert_true(starts_with_french_vowel(String("idée")))
    assert_true(starts_with_french_vowel(String("oiseau")))
    assert_true(starts_with_french_vowel(String("université")))
    assert_true(not starts_with_french_vowel(String("chat")))
    assert_true(not starts_with_french_vowel(String("table")))
    assert_true(not starts_with_french_vowel(String("jardin")))


def test_starts_with_vowel_uppercase() raises:
    assert_true(starts_with_french_vowel(String("Arbre")))
    assert_true(starts_with_french_vowel(String("École")))


def test_starts_with_vowel_empty() raises:
    assert_true(not starts_with_french_vowel(String("")))


def test_elision_drops_final_vowel_before_vowel_word() raises:
    assert_true(elide_short_word(String("le"), String("arbre")) == String("l'arbre"))
    assert_true(elide_short_word(String("la"), String("amie")) == String("l'amie"))
    assert_true(elide_short_word(String("je"), String("aime")) == String("j'aime"))
    assert_true(elide_short_word(String("ne"), String("est")) == String("n'est"))
    assert_true(elide_short_word(String("que"), String("il")) == String("qu'il"))


def test_elision_does_not_fire_before_consonant_word() raises:
    assert_true(elide_short_word(String("le"), String("chat")) == String("le chat"))
    assert_true(elide_short_word(String("la"), String("table")) == String("la table"))
    assert_true(
        elide_short_word(String("que"), String("jardin"))
        == String("que jardin")
    )


def test_elision_keeps_accented_vowels_triggering() raises:
    assert_true(elide_short_word(String("le"), String("élève")) == String("l'élève"))
    assert_true(elide_short_word(String("la"), String("école")) == String("l'école"))


def test_generated_phrase_is_nonempty() raises:
    seed(0)
    var short_words = default_french_short_word_bank()
    var nouns = default_french_noun_bank()
    for _ in range(32):
        var phrase = generate_french_elided_phrase(short_words, nouns)
        assert_true(len(phrase.as_bytes()) > 0)


def test_default_noun_bank_has_both_classes() raises:
    var nouns = default_french_noun_bank()
    var saw_vowel_initial = False
    var saw_consonant_initial = False
    for noun_index in range(len(nouns)):
        var noun = String(nouns[noun_index])
        if starts_with_french_vowel(noun):
            saw_vowel_initial = True
        else:
            saw_consonant_initial = True
    assert_true(saw_vowel_initial)
    assert_true(saw_consonant_initial)


def main() raises:
    var suite = TestSuite()
    suite.test[test_starts_with_vowel_basic]()
    suite.test[test_starts_with_vowel_uppercase]()
    suite.test[test_starts_with_vowel_empty]()
    suite.test[test_elision_drops_final_vowel_before_vowel_word]()
    suite.test[test_elision_does_not_fire_before_consonant_word]()
    suite.test[test_elision_keeps_accented_vowels_triggering]()
    suite.test[test_generated_phrase_is_nonempty]()
    suite.test[test_default_noun_bank_has_both_classes]()
    suite^.run()
