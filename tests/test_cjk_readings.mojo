"""Mojo TestSuite for CJK readings loader (M4)."""

from std.testing import TestSuite, assert_true

from std.random import seed

from src.data.cjk_readings import (
    CjkReading,
    default_cjk_readings_table,
)
from src.data.verifiable_tasks import (
    generate_kanji_hangul_reading_example,
    generate_kanji_japanese_reading_example,
    generate_kanji_mandarin_reading_example,
    generate_kanji_stroke_count_example,
)


def test_table_has_jis_x_0208_size() raises:
    var table = default_cjk_readings_table()
    # JIS X 0208 has 6,355 or 6,356 kanji depending on edition
    assert_true(table.size() >= 6000)
    assert_true(table.size() <= 7000)


def test_month_kanji_has_expected_readings() raises:
    # 月 (U+6708): on-yomi ゲツ/ガツ/ガチ, kun-yomi つき, pinyin yuè, hangul 월
    var table = default_cjk_readings_table()
    assert_true(table.contains(0x6708))
    var entry = table.lookup(0x6708)
    assert_true(entry.codepoint == 0x6708)
    assert_true(entry.mandarin == String("yuè"))
    assert_true(entry.hangul == String("월"))
    assert_true(entry.strokes == 4)


def test_fire_kanji_has_expected_readings() raises:
    # 火 (U+706B): on カ/コ, kun ひ/ほ/やく, pinyin huǒ, hangul 화
    var table = default_cjk_readings_table()
    var entry = table.lookup(0x706B)
    assert_true(entry.mandarin == String("huǒ"))
    assert_true(entry.hangul == String("화"))
    assert_true(entry.strokes == 4)


def test_one_kanji_has_expected_readings() raises:
    # 一 (U+4E00): on イチ/イツ, kun ひと/ひとつ, pinyin yī, hangul 일, 1 stroke
    var table = default_cjk_readings_table()
    var entry = table.lookup(0x4E00)
    assert_true(entry.mandarin == String("yī"))
    assert_true(entry.hangul == String("일"))
    assert_true(entry.strokes == 1)


def test_haiku_kanji_all_present() raises:
    # All 45 kanji in our curated haiku bank should be in the table
    var haiku_kanji = List[Int]()
    haiku_kanji.append(0x53E4)  # 古
    haiku_kanji.append(0x6C60)  # 池
    haiku_kanji.append(0x86D9)  # 蛙
    haiku_kanji.append(0x98DB)  # 飛
    haiku_kanji.append(0x8FBC)  # 込
    haiku_kanji.append(0x6C34)  # 水
    haiku_kanji.append(0x97F3)  # 音
    haiku_kanji.append(0x590F)  # 夏
    haiku_kanji.append(0x8349)  # 草
    haiku_kanji.append(0x5175)  # 兵
    haiku_kanji.append(0x5922)  # 夢
    haiku_kanji.append(0x8DE1)  # 跡
    haiku_kanji.append(0x9591)  # 閑
    haiku_kanji.append(0x5CA9)  # 岩
    haiku_kanji.append(0x5165)  # 入
    haiku_kanji.append(0x8749)  # 蝉
    haiku_kanji.append(0x58F0)  # 声
    haiku_kanji.append(0x96F2)  # 雲
    haiku_kanji.append(0x5CF0)  # 峰
    haiku_kanji.append(0x5D29)  # 崩
    haiku_kanji.append(0x6708)  # 月
    haiku_kanji.append(0x5C71)  # 山
    haiku_kanji.append(0x898B)  # 見
    haiku_kanji.append(0x85BA)  # 薺
    haiku_kanji.append(0x82B1)  # 花
    haiku_kanji.append(0x54B2)  # 咲
    haiku_kanji.append(0x57A3)  # 垣
    haiku_kanji.append(0x6839)  # 根
    haiku_kanji.append(0x96C0)  # 雀
    haiku_kanji.append(0x5B50)  # 子
    haiku_kanji.append(0x99AC)  # 馬
    haiku_kanji.append(0x901A)  # 通
    haiku_kanji.append(0x6211)  # 我
    haiku_kanji.append(0x6765)  # 来
    haiku_kanji.append(0x904A)  # 遊
    haiku_kanji.append(0x89AA)  # 親
    haiku_kanji.append(0x8CA0)  # 負
    haiku_kanji.append(0x4E00)  # 一
    haiku_kanji.append(0x8336)  # 茶
    haiku_kanji.append(0x83DC)  # 菜
    haiku_kanji.append(0x6771)  # 東
    haiku_kanji.append(0x65E5)  # 日
    haiku_kanji.append(0x897F)  # 西
    haiku_kanji.append(0x6625)  # 春
    haiku_kanji.append(0x6D77)  # 海
    var table = default_cjk_readings_table()
    for kanji_index in range(len(haiku_kanji)):
        assert_true(table.contains(haiku_kanji[kanji_index]))


def test_nonexistent_codepoint_raises() raises:
    var table = default_cjk_readings_table()
    var raised = False
    try:
        var _entry = table.lookup(0x0041)  # Latin A, not a kanji
    except Error:
        raised = True
    assert_true(raised)


def test_japanese_reading_is_nonempty_for_sampled_kanji() raises:
    var table = default_cjk_readings_table()
    var sample_codepoints = List[Int]()
    sample_codepoints.append(0x4E00)  # 一
    sample_codepoints.append(0x6708)  # 月
    sample_codepoints.append(0x5C71)  # 山
    sample_codepoints.append(0x6C34)  # 水
    sample_codepoints.append(0x706B)  # 火
    for sample_index in range(len(sample_codepoints)):
        var entry = table.lookup(sample_codepoints[sample_index])
        assert_true(len(entry.japanese.as_bytes()) > 0)


def test_stroke_counts_are_positive_for_real_kanji() raises:
    var table = default_cjk_readings_table()
    var saw_nonzero_stroke = False
    var zero_count = 0
    for entry_index in range(table.size()):
        var entry = table.entries[entry_index].copy()
        if entry.strokes > 0:
            saw_nonzero_stroke = True
        else:
            zero_count += 1
    assert_true(saw_nonzero_stroke)
    # Some entries may legitimately have no stroke data; tolerate a few
    assert_true(zero_count < 100)


def test_generated_japanese_reading_answer_is_nonempty() raises:
    seed(0)
    var table = default_cjk_readings_table()
    for _ in range(8):
        var example = generate_kanji_japanese_reading_example(table)
        assert_true(len(example.answer.as_bytes()) > 0)


def test_generated_mandarin_pinyin_answer_is_nonempty() raises:
    seed(1)
    var table = default_cjk_readings_table()
    for _ in range(8):
        var example = generate_kanji_mandarin_reading_example(table)
        assert_true(len(example.answer.as_bytes()) > 0)


def test_generated_hangul_reading_answer_is_single_syllable() raises:
    seed(2)
    var table = default_cjk_readings_table()
    for _ in range(8):
        var example = generate_kanji_hangul_reading_example(table)
        # Hangul answer is one syllable block (3 UTF-8 bytes)
        assert_true(len(example.answer.as_bytes()) == 3)


def test_generated_stroke_count_answer_is_numeric() raises:
    seed(3)
    var table = default_cjk_readings_table()
    for _ in range(8):
        var example = generate_kanji_stroke_count_example(table)
        var count = atol(example.answer)
        assert_true(count > 0)
        assert_true(count < 100)


def main() raises:
    var suite = TestSuite()
    suite.test[test_table_has_jis_x_0208_size]()
    suite.test[test_month_kanji_has_expected_readings]()
    suite.test[test_fire_kanji_has_expected_readings]()
    suite.test[test_one_kanji_has_expected_readings]()
    suite.test[test_haiku_kanji_all_present]()
    suite.test[test_nonexistent_codepoint_raises]()
    suite.test[test_japanese_reading_is_nonempty_for_sampled_kanji]()
    suite.test[test_stroke_counts_are_positive_for_real_kanji]()
    suite.test[test_generated_japanese_reading_answer_is_nonempty]()
    suite.test[test_generated_mandarin_pinyin_answer_is_nonempty]()
    suite.test[test_generated_hangul_reading_answer_is_single_syllable]()
    suite.test[test_generated_stroke_count_answer_is_numeric]()
    suite^.run()
