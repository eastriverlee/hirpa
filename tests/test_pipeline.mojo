"""Mojo TestSuite for end-to-end training-data pipeline."""

from std.random import seed
from std.testing import TestSuite, assert_true

from src.data.phase_manifest import ManifestEntry, load_manifest
from src.data.pipeline import (
    WordBanks,
    dispatch_task_example,
    generate_training_dataset,
    generate_training_examples,
    tokenize_examples,
)
from src.data.serialization import read_tokenized_examples_from_tsv
from src.data.tokenizer import GraphemeTokenizer


def _write_mini_manifest(path: String) raises:
    with open(path, "w") as file_handle:
        file_handle.write("# mini test manifest\n")
        file_handle.write("0.4\tascii_random\t\n")
        file_handle.write("0.2\tkorean_random\t\n")
        file_handle.write("0.2\tjapanese_random\t\n")
        file_handle.write("0.1\tarabic_strip_harakat\t\n")
        file_handle.write("0.1\tarithmetic_random\ten\n")


def test_dispatch_for_each_task_name() raises:
    seed(0)
    var banks = WordBanks()
    var task_names = List[String]()
    task_names.append(String("ascii_random"))
    task_names.append(String("korean_random"))
    task_names.append(String("japanese_random"))
    task_names.append(String("russian_random"))
    task_names.append(String("european_random"))
    task_names.append(String("chinese_count"))
    task_names.append(String("arabic_strip_harakat"))
    task_names.append(String("hindi_letter_count"))
    task_names.append(String("swahili_random"))
    for task_index in range(len(task_names)):
        var example = dispatch_task_example(
            String(task_names[task_index]),
            String(""),
            banks,
        )
        assert_true(len(example.question.as_bytes()) > 0)
        assert_true(len(example.answer.as_bytes()) > 0)


def test_dispatch_arithmetic_with_language() raises:
    seed(1)
    var banks = WordBanks()
    var example_en = dispatch_task_example(
        String("arithmetic_random"), String("en"), banks
    )
    var example_ko = dispatch_task_example(
        String("arithmetic_random"), String("ko"), banks
    )
    assert_true(len(example_en.question.as_bytes()) > 0)
    assert_true(len(example_ko.question.as_bytes()) > 0)


def test_dispatch_unknown_task_raises() raises:
    var banks = WordBanks()
    var raised = False
    try:
        var _e = dispatch_task_example(
            String("nonexistent_task"), String(""), banks
        )
    except Error:
        raised = True
    assert_true(raised)


def test_generate_training_examples_count_matches() raises:
    seed(2)
    var banks = WordBanks()
    var manifest_path = String("/tmp/test_pipeline_mini_manifest.tsv")
    _write_mini_manifest(manifest_path)
    var manifest = load_manifest(manifest_path)
    var examples = generate_training_examples(manifest, banks, 32)
    assert_true(len(examples) == 32)


def test_tokenize_examples_produces_matching_count() raises:
    seed(3)
    var banks = WordBanks()
    var manifest_path = String("/tmp/test_pipeline_mini_manifest_2.tsv")
    _write_mini_manifest(manifest_path)
    var manifest = load_manifest(manifest_path)
    var examples = generate_training_examples(manifest, banks, 16)
    var tokenizer = GraphemeTokenizer()
    var tokenized = tokenize_examples(examples, tokenizer)
    assert_true(len(tokenized) == 16)
    for index in range(len(tokenized)):
        assert_true(len(tokenized[index].question_token_ids) > 0)
        assert_true(len(tokenized[index].answer_token_ids) > 0)


def test_generate_training_dataset_roundtrip() raises:
    seed(4)
    var banks = WordBanks()
    var manifest_path = String("/tmp/test_pipeline_roundtrip_manifest.tsv")
    _write_mini_manifest(manifest_path)
    var manifest = load_manifest(manifest_path)
    var tokenizer = GraphemeTokenizer()
    var output_path = String("/tmp/test_pipeline_roundtrip_output.tsv")
    var written_count = generate_training_dataset(
        manifest, banks, tokenizer, 24, output_path
    )
    assert_true(written_count == 24)
    var reloaded = read_tokenized_examples_from_tsv(output_path)
    assert_true(len(reloaded) == 24)
    for index in range(len(reloaded)):
        assert_true(len(reloaded[index].question_token_ids) > 0)
        assert_true(len(reloaded[index].answer_token_ids) > 0)


def main() raises:
    var suite = TestSuite()
    suite.test[test_dispatch_for_each_task_name]()
    suite.test[test_dispatch_arithmetic_with_language]()
    suite.test[test_dispatch_unknown_task_raises]()
    suite.test[test_generate_training_examples_count_matches]()
    suite.test[test_tokenize_examples_produces_matching_count]()
    suite.test[test_generate_training_dataset_roundtrip]()
    suite^.run()
