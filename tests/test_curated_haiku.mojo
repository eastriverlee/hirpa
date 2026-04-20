"""Mojo TestSuite for curated public-domain haiku bank (M4)."""

from std.testing import TestSuite, assert_true

from src.data.curated_haiku import (
    CuratedHaiku,
    default_public_domain_haiku_bank,
)
from src.data.kana import count_japanese_morae


def test_haiku_bank_is_nonempty() raises:
    var bank = default_public_domain_haiku_bank()
    assert_true(len(bank) >= 10)


def test_haiku_line_morae_annotations_are_positive() raises:
    var bank = default_public_domain_haiku_bank()
    for haiku_index in range(len(bank)):
        var haiku = bank[haiku_index].copy()
        assert_true(haiku.line1_morae > 0)
        assert_true(haiku.line2_morae > 0)
        assert_true(haiku.line3_morae > 0)
        assert_true(len(haiku.full_text.as_bytes()) > 0)
        assert_true(len(haiku.author.as_bytes()) > 0)


def test_haiku_bank_has_both_traditional_and_jiamari() raises:
    var bank = default_public_domain_haiku_bank()
    var saw_traditional = False
    var saw_jiamari = False
    for haiku_index in range(len(bank)):
        var haiku = bank[haiku_index].copy()
        if haiku.is_traditional_five_seven_five():
            saw_traditional = True
        else:
            saw_jiamari = True
    assert_true(saw_traditional)
    assert_true(saw_jiamari)


def test_haiku_full_text_matches_three_line_concatenation() raises:
    var bank = default_public_domain_haiku_bank()
    for haiku_index in range(len(bank)):
        var haiku = bank[haiku_index].copy()
        var reconstructed = (
            haiku.line1 + String("\n") + haiku.line2 + String("\n") + haiku.line3
        )
        assert_true(reconstructed == haiku.full_text)


def test_authors_are_public_domain_masters() raises:
    var bank = default_public_domain_haiku_bank()
    for haiku_index in range(len(bank)):
        var haiku = bank[haiku_index].copy()
        var is_basho = haiku.author == String("松尾芭蕉")
        var is_issa = haiku.author == String("小林一茶")
        var is_buson = haiku.author == String("与謝蕪村")
        assert_true(is_basho or is_issa or is_buson)


def test_furu_ike_ya_has_known_pattern() raises:
    # 古池や (Bashō, ca. 1686) — canonical 5-7-5
    var bank = default_public_domain_haiku_bank()
    var found = False
    for haiku_index in range(len(bank)):
        var haiku = bank[haiku_index].copy()
        if haiku.line1 == String("古池や"):
            assert_true(haiku.line1_morae == 5)
            assert_true(haiku.line2_morae == 7)
            assert_true(haiku.line3_morae == 5)
            assert_true(haiku.author == String("松尾芭蕉"))
            found = True
    assert_true(found)


def test_furigana_is_populated_for_every_entry() raises:
    var bank = default_public_domain_haiku_bank()
    for haiku_index in range(len(bank)):
        var haiku = bank[haiku_index].copy()
        assert_true(len(haiku.line1_furigana.as_bytes()) > 0)
        assert_true(len(haiku.line2_furigana.as_bytes()) > 0)
        assert_true(len(haiku.line3_furigana.as_bytes()) > 0)


def test_furigana_mora_count_matches_pre_annotation() raises:
    var bank = default_public_domain_haiku_bank()
    for haiku_index in range(len(bank)):
        var haiku = bank[haiku_index].copy()
        assert_true(
            count_japanese_morae(haiku.line1_furigana) == haiku.line1_morae
        )
        assert_true(
            count_japanese_morae(haiku.line2_furigana) == haiku.line2_morae
        )
        assert_true(
            count_japanese_morae(haiku.line3_furigana) == haiku.line3_morae
        )


def test_full_furigana_joins_three_lines() raises:
    var bank = default_public_domain_haiku_bank()
    for haiku_index in range(len(bank)):
        var haiku = bank[haiku_index].copy()
        var full = haiku.full_furigana()
        var expected = (
            haiku.line1_furigana + String("\n")
            + haiku.line2_furigana + String("\n")
            + haiku.line3_furigana
        )
        assert_true(full == expected)


def test_suzume_no_ko_is_jiamari() raises:
    # 雀の子 (Issa) — famous 5-8-7 jiamari
    var bank = default_public_domain_haiku_bank()
    var found = False
    for haiku_index in range(len(bank)):
        var haiku = bank[haiku_index].copy()
        if haiku.line1 == String("雀の子"):
            assert_true(not haiku.is_traditional_five_seven_five())
            assert_true(haiku.line1_morae == 5)
            assert_true(haiku.line2_morae == 8)
            assert_true(haiku.line3_morae == 7)
            found = True
    assert_true(found)


def main() raises:
    var suite = TestSuite()
    suite.test[test_haiku_bank_is_nonempty]()
    suite.test[test_haiku_line_morae_annotations_are_positive]()
    suite.test[test_haiku_bank_has_both_traditional_and_jiamari]()
    suite.test[test_haiku_full_text_matches_three_line_concatenation]()
    suite.test[test_authors_are_public_domain_masters]()
    suite.test[test_furu_ike_ya_has_known_pattern]()
    suite.test[test_furigana_is_populated_for_every_entry]()
    suite.test[test_furigana_mora_count_matches_pre_annotation]()
    suite.test[test_full_furigana_joins_three_lines]()
    suite.test[test_suzume_no_ko_is_jiamari]()
    suite^.run()
