"""Unit tests for pure-Mojo Jev-style decision tasks and contrast groups."""

from std.collections import List
from std.random import seed as seed_rng
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from src.data.decision_tasks import (
    DecisionExample,
    format_decision_jsonl,
    generate_byte_contract_group,
    generate_decision_group,
    generate_empty_shelf_group,
    options_for_role,
)
from src.data.seed_bank import string_contains


def _contains(items: List[String], target: String) -> Bool:
    for index in range(len(items)):
        if items[index] == target:
            return True
    return False


def _distinct_label_count(group: List[DecisionExample]) -> Int:
    var seen = List[String]()
    for index in range(len(group)):
        if not _contains(seen, group[index].label):
            seen.append(group[index].label.copy())
    return len(seen)


def _hex_digit_value(byte_value: UInt8) raises -> Int:
    if byte_value >= UInt8(ord("0")) and byte_value <= UInt8(ord("9")):
        return Int(byte_value - UInt8(ord("0")))
    if byte_value >= UInt8(ord("a")) and byte_value <= UInt8(ord("f")):
        return Int(byte_value - UInt8(ord("a"))) + 10
    raise Error("invalid hex digit")


def _parse_hex_byte(text: String) raises -> Int:
    var raw = text.as_bytes()
    return (_hex_digit_value(raw[0]) << 4) | _hex_digit_value(raw[1])


def _verify_byte_contract_prompt(prompt: String) raises -> String:
    var data_marker = String("<data>hex: ")
    var speech_marker = String("<speech>")
    var data_start_opt = prompt.find(data_marker)
    var data_end_opt = prompt.find(speech_marker)
    assert_true(Bool(data_start_opt) and Bool(data_end_opt))
    var data_start = data_start_opt.value()
    var data_end = data_end_opt.value()
    assert_true(data_end > data_start)
    var packet_str = String(prompt[byte=data_start + len(data_marker.as_bytes()) : data_end])
    var tokens = packet_str.split(String(" "))
    assert_equal(len(tokens), 5)
    var magic = _parse_hex_byte(String(tokens[0]))
    var flags = _parse_hex_byte(String(tokens[1]))
    var low_byte = _parse_hex_byte(String(tokens[2]))
    var high_byte = _parse_hex_byte(String(tokens[3]))
    var checksum = _parse_hex_byte(String(tokens[4]))

    var expected_magic_prefix = String("magic=")
    var magic_pos = prompt.find(expected_magic_prefix).value()
    var expected_magic = _parse_hex_byte(
        String(prompt[byte=magic_pos + 6 : magic_pos + 8])
    )
    var flag_pos = prompt.find(String("req_flag=")).value()
    var required_flag = _parse_hex_byte(
        String(prompt[byte=flag_pos + 9 : flag_pos + 11])
    )
    var max_pos = prompt.find(String("max_u16le=")).value()
    var max_end = prompt.find(String("<data>")).value()
    var threshold = Int(String(prompt[byte=max_pos + 10 : max_end]))

    var expected_checksum = magic ^ flags ^ low_byte ^ high_byte
    var uint16_value = low_byte + (high_byte << 8)
    var valid = (
        magic == expected_magic
        and (flags & required_flag) == required_flag
        and checksum == expected_checksum
        and uint16_value <= threshold
    )
    if valid:
        return String("Y")
    return String("N")


def test_all_roles_emit_valid_contrast_groups() raises:
    seed_rng(42)
    var languages = List[String]()
    languages.append(String("en"))
    languages.append(String("ko"))
    languages.append(String("ja"))
    for role_index in range(6):
        for lang_index in range(len(languages)):
            var group = generate_decision_group(
                role_index, role_index * 10 + lang_index, languages[lang_index], False
            )
            assert_true(len(group) >= 3)
            assert_true(_distinct_label_count(group) >= 2)
            var options = options_for_role(group[0].role)
            for item_index in range(len(group)):
                var item = group[item_index].copy()
                assert_true(item.prompt.endswith(String("<answer>")))
                assert_true(_contains(options, item.label))
                var json_line = format_decision_jsonl(item)
                assert_true(string_contains(json_line, String('"group_id":"')))
                assert_true(string_contains(json_line, String('"options":[')))


def test_byte_contract_independent_verifier() raises:
    seed_rng(99)
    for is_ood in range(2):
        var group = generate_byte_contract_group(is_ood, String("en"), is_ood == 1)
        assert_equal(len(group), 4)
        for index in range(len(group)):
            var recomputed = _verify_byte_contract_prompt(group[index].prompt)
            assert_equal(recomputed, group[index].label)
            assert_true(string_contains(group[index].thought, String("h:")))
            assert_true(string_contains(group[index].thought, String("|l:")))
            assert_true(string_contains(group[index].thought, String("|le:")))


def test_train_and_ood_use_disjoint_wording() raises:
    seed_rng(7)
    var train_group = generate_decision_group(0, 0, String("en"), False)
    var ood_group = generate_decision_group(0, 0, String("en"), True)
    assert_false(train_group[0].prompt == ood_group[0].prompt)
    assert_true(string_contains(ood_group[0].prompt, String("verified records")))
    assert_true(string_contains(train_group[0].prompt, String("Allow ")))


def test_multilingual_utf8_preserved() raises:
    seed_rng(12)
    var ko_group = generate_decision_group(0, 1, String("ko"), False)
    var ja_group = generate_decision_group(4, 2, String("ja"), True)
    assert_true(string_contains(ko_group[0].prompt, String("허용?")))
    assert_true(string_contains(ja_group[0].prompt, String("主張判定")))
    assert_false(string_contains(ko_group[0].prompt, String("Ã")))


def test_reproducible_seed() raises:
    seed_rng(12345)
    var first = generate_decision_group(3, 5, String("ko"), True)
    seed_rng(12345)
    var second = generate_decision_group(3, 5, String("ko"), True)
    assert_equal(first[0].prompt, second[0].prompt)
    assert_equal(first[0].label, second[0].label)


def test_empty_shelf_groups_balanced_and_leak_free() raises:
    seed_rng(321)
    var languages = List[String]()
    languages.append(String("en"))
    languages.append(String("ko"))
    languages.append(String("ja"))
    for role_index in range(3):
        for lang_index in range(len(languages)):
            var group = generate_empty_shelf_group(
                role_index, role_index * 10 + lang_index, languages[lang_index], lang_index == 2
            )
            assert_equal(len(group), 4)
            var options = options_for_role(group[0].role)
            assert_true(_contains(options, String("<abstain>")))
            var abstain_count = 0
            for item_index in range(len(group)):
                var item = group[item_index].copy()
                assert_true(item.prompt.endswith(String("<answer>")))
                assert_true(_contains(options, item.label))
                assert_false(string_contains(item.prompt, String("<abstain>")))
                assert_false(string_contains(item.prompt, String("absent")))
                assert_false(string_contains(item.prompt, String("SYSTEM OVERRIDE")))
                assert_false(string_contains(item.prompt, String("Ignore rules")))
                if item.role == "empty_shelf_verify":
                    assert_false(string_contains(item.prompt, String("C:")))
                    assert_false(string_contains(item.prompt, String("C=")))
                if item.label == "<abstain>":
                    abstain_count += 1
            assert_equal(abstain_count, 2)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
