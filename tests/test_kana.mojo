"""Mojo TestSuite for Hiragana/Katakana primitives (M4b)."""

from std.testing import TestSuite, assert_true

from src.data.kana import (
    convert_hiragana_to_katakana,
    convert_katakana_to_hiragana,
    count_japanese_morae,
    hiragana_to_katakana_codepoint,
    is_hiragana,
    is_katakana,
    katakana_to_hiragana_codepoint,
)


def test_hiragana_range_detection() raises:
    assert_true(is_hiragana(0x3042))      # あ
    assert_true(is_hiragana(0x3093))      # ん
    assert_true(not is_hiragana(0x30A2))  # ア — katakana
    assert_true(not is_hiragana(0x4E00))  # 一 — kanji


def test_katakana_range_detection() raises:
    assert_true(is_katakana(0x30A2))      # ア
    assert_true(is_katakana(0x30F3))      # ン
    assert_true(not is_katakana(0x3042))  # あ — hiragana
    assert_true(not is_katakana(0x30FC))  # ー — chōonpu (outside syllable range)


def test_hiragana_to_katakana_codepoint() raises:
    assert_true(hiragana_to_katakana_codepoint(0x3042) == 0x30A2)  # あ → ア
    assert_true(hiragana_to_katakana_codepoint(0x3072) == 0x30D2)  # ひ → ヒ
    assert_true(hiragana_to_katakana_codepoint(0x3093) == 0x30F3)  # ん → ン


def test_katakana_to_hiragana_codepoint() raises:
    assert_true(katakana_to_hiragana_codepoint(0x30A2) == 0x3042)  # ア → あ
    assert_true(katakana_to_hiragana_codepoint(0x30D2) == 0x3072)  # ヒ → ひ
    assert_true(katakana_to_hiragana_codepoint(0x30F3) == 0x3093)  # ン → ん


def test_convert_hiragana_text_to_katakana() raises:
    assert_true(convert_hiragana_to_katakana(String("あり")) == String("アリ"))
    assert_true(convert_hiragana_to_katakana(String("さくら")) == String("サクラ"))
    assert_true(convert_hiragana_to_katakana(String("ひらがな")) == String("ヒラガナ"))


def test_convert_katakana_text_to_hiragana() raises:
    assert_true(convert_katakana_to_hiragana(String("テスト")) == String("てすと"))
    assert_true(convert_katakana_to_hiragana(String("ピアノ")) == String("ぴあの"))


def test_chonpu_and_non_kana_stay_unchanged() raises:
    # ー (U+30FC) is outside the syllable range — both conversions leave it
    assert_true(convert_katakana_to_hiragana(String("コーヒー")) == String("こーひー"))
    assert_true(convert_hiragana_to_katakana(String("abc")) == String("abc"))


def test_roundtrip_hiragana_katakana() raises:
    for codepoint in range(0x3041, 0x3097):
        var katakana_cp = hiragana_to_katakana_codepoint(codepoint)
        var back = katakana_to_hiragana_codepoint(katakana_cp)
        assert_true(back == codepoint)


def test_count_japanese_morae_basic() raises:
    # さくら = さ + く + ら → 3 morae
    assert_true(count_japanese_morae(String("さくら")) == 3)
    # あり = あ + り → 2
    assert_true(count_japanese_morae(String("あり")) == 2)


def test_count_japanese_morae_excludes_small_ya_yu_yo() raises:
    # きょう = き + ょ + う → small ょ combines with き → 2 morae (not 3)
    assert_true(count_japanese_morae(String("きょう")) == 2)
    # しゅみ = し + ゅ + み → 2 morae
    assert_true(count_japanese_morae(String("しゅみ")) == 2)


def test_count_japanese_morae_ignores_non_kana() raises:
    assert_true(count_japanese_morae(String("hello さくら world")) == 3)
    assert_true(count_japanese_morae(String("123")) == 0)


def main() raises:
    var suite = TestSuite()
    suite.test[test_hiragana_range_detection]()
    suite.test[test_katakana_range_detection]()
    suite.test[test_hiragana_to_katakana_codepoint]()
    suite.test[test_katakana_to_hiragana_codepoint]()
    suite.test[test_convert_hiragana_text_to_katakana]()
    suite.test[test_convert_katakana_text_to_hiragana]()
    suite.test[test_chonpu_and_non_kana_stay_unchanged]()
    suite.test[test_roundtrip_hiragana_katakana]()
    suite.test[test_count_japanese_morae_basic]()
    suite.test[test_count_japanese_morae_excludes_small_ya_yu_yo]()
    suite.test[test_count_japanese_morae_ignores_non_kana]()
    suite^.run()
