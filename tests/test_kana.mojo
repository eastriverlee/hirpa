"""Mojo TestSuite for Hiragana/Katakana primitives (M4b)."""

from std.testing import TestSuite, assert_true

from src.data.kana import (
    add_dakuten_codepoint,
    add_handakuten_codepoint,
    can_take_dakuten,
    can_take_handakuten,
    convert_hiragana_to_katakana,
    convert_katakana_to_hiragana,
    count_japanese_morae,
    has_dakuten,
    has_handakuten,
    hiragana_to_katakana_codepoint,
    is_hiragana,
    is_katakana,
    katakana_to_hiragana_codepoint,
    remove_dakuten_codepoint,
    remove_handakuten_codepoint,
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


def test_can_take_dakuten_hiragana() raises:
    assert_true(can_take_dakuten(0x304B))   # か
    assert_true(can_take_dakuten(0x3053))   # こ
    assert_true(can_take_dakuten(0x3064))   # つ
    assert_true(can_take_dakuten(0x306F))   # は
    assert_true(not can_take_dakuten(0x3042))   # あ
    assert_true(not can_take_dakuten(0x304C))   # が — already voiced


def test_can_take_dakuten_katakana() raises:
    assert_true(can_take_dakuten(0x30AB))   # カ
    assert_true(can_take_dakuten(0x30CF))   # ハ


def test_can_take_handakuten_is_h_row_only() raises:
    assert_true(can_take_handakuten(0x306F))   # は
    assert_true(can_take_handakuten(0x3072))   # ひ
    assert_true(not can_take_handakuten(0x304B))   # か
    assert_true(not can_take_handakuten(0x3055))   # さ


def test_add_dakuten_transforms_correctly() raises:
    assert_true(add_dakuten_codepoint(0x304B) == 0x304C)   # か → が
    assert_true(add_dakuten_codepoint(0x3053) == 0x3054)   # こ → ご
    assert_true(add_dakuten_codepoint(0x3057) == 0x3058)   # し → じ
    assert_true(add_dakuten_codepoint(0x3064) == 0x3065)   # つ → づ
    assert_true(add_dakuten_codepoint(0x306F) == 0x3070)   # は → ば


def test_add_handakuten_transforms_correctly() raises:
    assert_true(add_handakuten_codepoint(0x306F) == 0x3071)   # は → ぱ
    assert_true(add_handakuten_codepoint(0x3072) == 0x3074)   # ひ → ぴ
    assert_true(add_handakuten_codepoint(0x3075) == 0x3077)   # ふ → ぷ
    assert_true(add_handakuten_codepoint(0x3078) == 0x307A)   # へ → ぺ
    assert_true(add_handakuten_codepoint(0x307B) == 0x307D)   # ほ → ぽ


def test_add_dakuten_raises_for_invalid_input() raises:
    var raised = False
    try:
        var _c = add_dakuten_codepoint(0x3042)  # あ, no dakuten
    except Error:
        raised = True
    assert_true(raised)


def test_has_dakuten_detection() raises:
    assert_true(has_dakuten(0x304C))   # が
    assert_true(has_dakuten(0x3070))   # ば
    assert_true(not has_dakuten(0x304B))  # か
    assert_true(not has_dakuten(0x3071))  # ぱ — handakuten, not dakuten


def test_has_handakuten_detection() raises:
    assert_true(has_handakuten(0x3071))   # ぱ
    assert_true(has_handakuten(0x3074))   # ぴ
    assert_true(not has_handakuten(0x3070))  # ば — dakuten
    assert_true(not has_handakuten(0x306F))  # は


def test_remove_dakuten_roundtrip() raises:
    var bases = List[Int]()
    bases.append(0x304B)
    bases.append(0x3053)
    bases.append(0x3057)
    bases.append(0x3064)
    bases.append(0x306F)
    for base_index in range(len(bases)):
        var voiced = add_dakuten_codepoint(bases[base_index])
        var restored = remove_dakuten_codepoint(voiced)
        assert_true(restored == bases[base_index])


def test_remove_handakuten_roundtrip() raises:
    var bases = List[Int]()
    bases.append(0x306F)
    bases.append(0x3072)
    bases.append(0x3075)
    bases.append(0x3078)
    bases.append(0x307B)
    for base_index in range(len(bases)):
        var p_voiced = add_handakuten_codepoint(bases[base_index])
        var restored = remove_handakuten_codepoint(p_voiced)
        assert_true(restored == bases[base_index])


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
    suite.test[test_can_take_dakuten_hiragana]()
    suite.test[test_can_take_dakuten_katakana]()
    suite.test[test_can_take_handakuten_is_h_row_only]()
    suite.test[test_add_dakuten_transforms_correctly]()
    suite.test[test_add_handakuten_transforms_correctly]()
    suite.test[test_add_dakuten_raises_for_invalid_input]()
    suite.test[test_has_dakuten_detection]()
    suite.test[test_has_handakuten_detection]()
    suite.test[test_remove_dakuten_roundtrip]()
    suite.test[test_remove_handakuten_roundtrip]()
    suite^.run()
