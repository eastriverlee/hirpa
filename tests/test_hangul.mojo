"""Mojo TestSuite for Hangul decompose/compose primitives (M4b)."""

from std.testing import TestSuite, assert_true

from src.data.hangul import (
    HangulSyllableEnd,
    HangulSyllableStart,
    choseong_compatibility_codepoint,
    compose_hangul_syllable,
    count_hangul_syllables,
    decompose_hangul_syllable,
    has_batchim,
    is_hangul_syllable,
    jongseong_compatibility_codepoint,
    jungseong_compatibility_codepoint,
)


def test_syllable_range_detection() raises:
    assert_true(is_hangul_syllable(0xAC00))      # 가 — first
    assert_true(is_hangul_syllable(0xD7A3))      # 힣 — last
    assert_true(is_hangul_syllable(0xC548))      # 안
    assert_true(not is_hangul_syllable(0x3131))  # ㄱ HCJ — not a syllable
    assert_true(not is_hangul_syllable(0x0041))  # A — ASCII
    assert_true(not is_hangul_syllable(0x4E2D))  # 中 — CJK


def test_decompose_first_and_last_syllables() raises:
    var ga = decompose_hangul_syllable(0xAC00)       # 가
    assert_true(ga.choseong_index == 0)
    assert_true(ga.jungseong_index == 0)
    assert_true(ga.jongseong_index == 0)

    var hih = decompose_hangul_syllable(0xD7A3)      # 힣
    assert_true(hih.choseong_index == 18)
    assert_true(hih.jungseong_index == 20)
    assert_true(hih.jongseong_index == 27)


def test_decompose_known_syllables() raises:
    # 안 = ㅇ + ㅏ + ㄴ
    var an = decompose_hangul_syllable(0xC548)
    assert_true(an.choseong_index == 11)   # ㅇ
    assert_true(an.jungseong_index == 0)   # ㅏ
    assert_true(an.jongseong_index == 4)   # ㄴ

    # 녕 = ㄴ + ㅕ + ㅇ
    var nyeong = decompose_hangul_syllable(0xB155)
    assert_true(nyeong.choseong_index == 2)    # ㄴ
    assert_true(nyeong.jungseong_index == 6)   # ㅕ
    assert_true(nyeong.jongseong_index == 21)  # ㅇ


def test_compose_roundtrip() raises:
    for syllable_codepoint in range(HangulSyllableStart, HangulSyllableEnd + 1):
        var indices = decompose_hangul_syllable(syllable_codepoint)
        var recomposed = compose_hangul_syllable(
            indices.choseong_index,
            indices.jungseong_index,
            indices.jongseong_index,
        )
        assert_true(recomposed == syllable_codepoint)


def test_has_batchim() raises:
    assert_true(has_batchim(0xC548))         # 안 has ㄴ
    assert_true(has_batchim(0xB155))         # 녕 has ㅇ
    assert_true(not has_batchim(0xAC00))     # 가 has no batchim
    assert_true(not has_batchim(0xB098))     # 나 has no batchim


def test_choseong_codepoint_table() raises:
    assert_true(choseong_compatibility_codepoint(0) == 0x3131)   # ㄱ
    assert_true(choseong_compatibility_codepoint(11) == 0x3147)  # ㅇ
    assert_true(choseong_compatibility_codepoint(18) == 0x314E)  # ㅎ


def test_jungseong_is_contiguous() raises:
    assert_true(jungseong_compatibility_codepoint(0) == 0x314F)   # ㅏ
    assert_true(jungseong_compatibility_codepoint(20) == 0x3163)  # ㅣ


def test_jongseong_codepoint_table() raises:
    assert_true(jongseong_compatibility_codepoint(1) == 0x3131)   # ㄱ
    assert_true(jongseong_compatibility_codepoint(4) == 0x3134)   # ㄴ
    assert_true(jongseong_compatibility_codepoint(21) == 0x3147)  # ㅇ
    assert_true(jongseong_compatibility_codepoint(27) == 0x314E)  # ㅎ


def test_count_hangul_syllables() raises:
    assert_true(count_hangul_syllables(String("안녕")) == 2)
    assert_true(count_hangul_syllables(String("안녕하세요")) == 5)
    assert_true(count_hangul_syllables(String("Hello 안녕 world")) == 2)
    assert_true(count_hangul_syllables(String("hello")) == 0)


def main() raises:
    var suite = TestSuite()
    suite.test[test_syllable_range_detection]()
    suite.test[test_decompose_first_and_last_syllables]()
    suite.test[test_decompose_known_syllables]()
    suite.test[test_compose_roundtrip]()
    suite.test[test_has_batchim]()
    suite.test[test_choseong_codepoint_table]()
    suite.test[test_jungseong_is_contiguous]()
    suite.test[test_jongseong_codepoint_table]()
    suite.test[test_count_hangul_syllables]()
    suite^.run()
