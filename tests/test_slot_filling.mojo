"""Mojo TestSuite for Level 1 slot-filling corpus generator (M4)."""

from std.random import seed
from std.testing import TestSuite, assert_true

from src.data.slot_filling import (
    SlotDictionary,
    Template,
    default_english_slot_dictionary,
    default_english_templates,
    fill_template,
    generate_slot_filled_text,
    parse_template,
)


def test_parse_template_extracts_slot_names() raises:
    var template = parse_template(String("The {animal} is {color}."))
    assert_true(len(template.slot_names) == 2)
    assert_true(template.slot_names[0] == String("animal"))
    assert_true(template.slot_names[1] == String("color"))
    assert_true(len(template.literal_segments) == 3)
    assert_true(template.literal_segments[0] == String("The "))
    assert_true(template.literal_segments[1] == String(" is "))
    assert_true(template.literal_segments[2] == String("."))


def test_parse_template_with_no_slots() raises:
    var template = parse_template(String("Plain text."))
    assert_true(len(template.slot_names) == 0)
    assert_true(len(template.literal_segments) == 1)
    assert_true(template.literal_segments[0] == String("Plain text."))


def test_parse_template_unclosed_slot_raises() raises:
    var raised = False
    try:
        var _template = parse_template(String("Broken {slot"))
    except Error:
        raised = True
    assert_true(raised)


def test_slot_dictionary_sample_returns_registered_value() raises:
    seed(0)
    var dictionary = SlotDictionary()
    var animals = List[String]()
    animals.append(String("cat"))
    animals.append(String("dog"))
    dictionary.add(String("animal"), animals^)
    var sampled = dictionary.sample(String("animal"))
    assert_true(sampled == String("cat") or sampled == String("dog"))


def test_slot_dictionary_sample_unknown_raises() raises:
    var dictionary = SlotDictionary()
    var raised = False
    try:
        var _sampled = dictionary.sample(String("missing"))
    except Error:
        raised = True
    assert_true(raised)


def test_fill_template_produces_no_placeholders() raises:
    seed(1)
    var dictionary = default_english_slot_dictionary()
    var templates = default_english_templates()
    for template_index in range(len(templates)):
        var filled = fill_template(templates[template_index], dictionary)
        var bytes = filled.as_bytes()
        var saw_left_brace = False
        var saw_right_brace = False
        for byte_index in range(len(bytes)):
            if bytes[byte_index] == UInt8(ord("{")):
                saw_left_brace = True
            if bytes[byte_index] == UInt8(ord("}")):
                saw_right_brace = True
        assert_true(not saw_left_brace)
        assert_true(not saw_right_brace)


def test_generate_slot_filled_text_produces_varied_output() raises:
    seed(2)
    var dictionary = default_english_slot_dictionary()
    var templates = default_english_templates()
    var first = generate_slot_filled_text(templates, dictionary)
    var saw_different = False
    for _ in range(32):
        var sample = generate_slot_filled_text(templates, dictionary)
        if sample != first:
            saw_different = True
    assert_true(saw_different)


def test_default_english_setup_covers_all_template_slots() raises:
    seed(3)
    var dictionary = default_english_slot_dictionary()
    var templates = default_english_templates()
    for _ in range(32):
        var text = generate_slot_filled_text(templates, dictionary)
        assert_true(len(text.as_bytes()) > 0)


def main() raises:
    var suite = TestSuite()
    suite.test[test_parse_template_extracts_slot_names]()
    suite.test[test_parse_template_with_no_slots]()
    suite.test[test_parse_template_unclosed_slot_raises]()
    suite.test[test_slot_dictionary_sample_returns_registered_value]()
    suite.test[test_slot_dictionary_sample_unknown_raises]()
    suite.test[test_fill_template_produces_no_placeholders]()
    suite.test[test_generate_slot_filled_text_produces_varied_output]()
    suite.test[test_default_english_setup_covers_all_template_slots]()
    suite^.run()
