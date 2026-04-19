"""Mojo TestSuite for CJK Unified Ideographs primitives (M4b)."""

from std.testing import TestSuite, assert_true

from src.data.cjk import (
    contains_cjk_ideograph,
    count_cjk_ideographs,
    extract_cjk_ideographs,
    is_cjk_ideograph,
)


def test_cjk_range_detection() raises:
    assert_true(is_cjk_ideograph(0x4E00))      # 一 — first
    assert_true(is_cjk_ideograph(0x9FFF))      # last
    assert_true(is_cjk_ideograph(0x4F60))      # 你
    assert_true(is_cjk_ideograph(0x597D))      # 好
    assert_true(not is_cjk_ideograph(0x0041))  # A
    assert_true(not is_cjk_ideograph(0xC548))  # 안 — Hangul
    assert_true(not is_cjk_ideograph(0x3042))  # あ — Hiragana


def test_contains_cjk_ideograph() raises:
    assert_true(contains_cjk_ideograph(String("你好")))
    assert_true(contains_cjk_ideograph(String("Hello 世界!")))
    assert_true(not contains_cjk_ideograph(String("hello")))
    assert_true(not contains_cjk_ideograph(String("안녕")))


def test_count_cjk_ideographs_in_pure_chinese() raises:
    assert_true(count_cjk_ideographs(String("你好")) == 2)
    assert_true(count_cjk_ideographs(String("世界")) == 2)
    assert_true(count_cjk_ideographs(String("学生老师")) == 4)


def test_count_cjk_ideographs_in_mixed_text() raises:
    assert_true(count_cjk_ideographs(String("Hello 世界!")) == 2)
    assert_true(count_cjk_ideographs(String("I like 水 and 火")) == 2)
    assert_true(count_cjk_ideographs(String("no CJK here")) == 0)


def test_extract_cjk_ideographs() raises:
    assert_true(extract_cjk_ideographs(String("Hello 世界!")) == String("世界"))
    assert_true(extract_cjk_ideographs(String("学生 and 老师")) == String("学生老师"))
    assert_true(extract_cjk_ideographs(String("no CJK")) == String(""))


def main() raises:
    var suite = TestSuite()
    suite.test[test_cjk_range_detection]()
    suite.test[test_contains_cjk_ideograph]()
    suite.test[test_count_cjk_ideographs_in_pure_chinese]()
    suite.test[test_count_cjk_ideographs_in_mixed_text]()
    suite.test[test_extract_cjk_ideographs]()
    suite^.run()
