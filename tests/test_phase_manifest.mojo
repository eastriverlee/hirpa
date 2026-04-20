"""Mojo TestSuite for phase data manifest (M4)."""

from std.random import seed
from std.testing import TestSuite, assert_true

from src.data.phase_manifest import (
    ManifestEntry,
    load_manifest,
    sample_entry,
    total_weight,
)


def _write_sample_manifest(path: String) raises:
    with open(path, "w") as file_handle:
        file_handle.write("# sample manifest\n")
        file_handle.write("0.5\tascii_random\ten\n")
        file_handle.write("0.3\tkorean_random\tko\n")
        file_handle.write("0.2\tdigit_sum\t\n")


def test_manifest_loads_expected_entries() raises:
    var path = String("/tmp/test_phase_manifest.tsv")
    _write_sample_manifest(path)
    var entries = load_manifest(path)
    assert_true(len(entries) == 3)
    assert_true(entries[0].task_name == String("ascii_random"))
    assert_true(entries[0].language_code == String("en"))
    assert_true(entries[1].task_name == String("korean_random"))
    assert_true(entries[2].language_code == String(""))


def test_total_weight_sums_all_entries() raises:
    var path = String("/tmp/test_phase_manifest_total.tsv")
    _write_sample_manifest(path)
    var entries = load_manifest(path)
    var total = total_weight(entries)
    assert_true(total > Float32(0.99))
    assert_true(total < Float32(1.01))


def test_sample_entry_returns_registered_task() raises:
    seed(0)
    var path = String("/tmp/test_phase_manifest_sample.tsv")
    _write_sample_manifest(path)
    var entries = load_manifest(path)
    var task_names_seen = List[String]()
    for _ in range(200):
        var entry = sample_entry(entries)
        task_names_seen.append(String(entry.task_name))
    var saw_ascii = False
    var saw_korean = False
    var saw_digit = False
    for sampled_index in range(len(task_names_seen)):
        if task_names_seen[sampled_index] == String("ascii_random"):
            saw_ascii = True
        elif task_names_seen[sampled_index] == String("korean_random"):
            saw_korean = True
        elif task_names_seen[sampled_index] == String("digit_sum"):
            saw_digit = True
    assert_true(saw_ascii)
    assert_true(saw_korean)
    assert_true(saw_digit)


def test_sample_entry_raises_on_empty_manifest() raises:
    var empty = List[ManifestEntry]()
    var raised = False
    try:
        var _entry = sample_entry(empty)
    except Error:
        raised = True
    assert_true(raised)


def test_manifest_comments_and_blanks_are_ignored() raises:
    var path = String("/tmp/test_phase_manifest_comments.tsv")
    with open(path, "w") as file_handle:
        file_handle.write("# comment 1\n")
        file_handle.write("\n")
        file_handle.write("0.7\ttask_a\ten\n")
        file_handle.write("# comment 2\n")
        file_handle.write("0.3\ttask_b\tko\n")
    var entries = load_manifest(path)
    assert_true(len(entries) == 2)
    assert_true(entries[0].task_name == String("task_a"))
    assert_true(entries[1].task_name == String("task_b"))


def main() raises:
    var suite = TestSuite()
    suite.test[test_manifest_loads_expected_entries]()
    suite.test[test_total_weight_sums_all_entries]()
    suite.test[test_sample_entry_returns_registered_task]()
    suite.test[test_sample_entry_raises_on_empty_manifest]()
    suite.test[test_manifest_comments_and_blanks_are_ignored]()
    suite^.run()
