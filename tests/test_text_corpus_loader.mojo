"""Mojo TestSuite for plain-text corpus loader (M4e)."""

from std.testing import TestSuite, assert_true

from src.data.text_corpus_loader import (
    count_corpus_lines,
    load_text_lines,
    total_byte_length,
    write_text_lines,
)


def test_load_text_lines_reads_all_content_lines() raises:
    var path = String("/tmp/test_text_corpus_basic.txt")
    with open(path, "w") as file_handle:
        file_handle.write("first document\n")
        file_handle.write("second document\n")
        file_handle.write("third document\n")
    var lines = load_text_lines(path)
    assert_true(len(lines) == 3)
    assert_true(lines[0] == String("first document"))
    assert_true(lines[2] == String("third document"))


def test_load_text_lines_skips_comments_and_blanks() raises:
    var path = String("/tmp/test_text_corpus_comments.txt")
    with open(path, "w") as file_handle:
        file_handle.write("# header metadata\n")
        file_handle.write("\n")
        file_handle.write("real line\n")
        file_handle.write("# another comment\n")
        file_handle.write("another line\n")
    var lines = load_text_lines(path)
    assert_true(len(lines) == 2)
    assert_true(lines[0] == String("real line"))
    assert_true(lines[1] == String("another line"))


def test_count_corpus_lines_matches_content() raises:
    var path = String("/tmp/test_text_corpus_count.txt")
    with open(path, "w") as file_handle:
        for entry_index in range(10):
            file_handle.write(String("document ") + String(entry_index) + String("\n"))
    assert_true(count_corpus_lines(path) == 10)


def test_total_byte_length_sums_all_lines() raises:
    var lines = List[String]()
    lines.append(String("abc"))
    lines.append(String("de"))
    lines.append(String("fghij"))
    assert_true(total_byte_length(lines) == 10)


def test_write_and_reload_roundtrip() raises:
    var original = List[String]()
    original.append(String("한국어 문장"))
    original.append(String("日本語 テスト"))
    original.append(String("English sentence"))
    original.append(String("Русский текст"))
    var path = String("/tmp/test_text_corpus_roundtrip.txt")
    write_text_lines(original, path)
    var reloaded = load_text_lines(path)
    assert_true(len(reloaded) == len(original))
    for line_index in range(len(original)):
        assert_true(reloaded[line_index] == original[line_index])


def main() raises:
    var suite = TestSuite()
    suite.test[test_load_text_lines_reads_all_content_lines]()
    suite.test[test_load_text_lines_skips_comments_and_blanks]()
    suite.test[test_count_corpus_lines_matches_content]()
    suite.test[test_total_byte_length_sums_all_lines]()
    suite.test[test_write_and_reload_roundtrip]()
    suite^.run()
