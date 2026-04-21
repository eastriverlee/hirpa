"""Mojo TestSuite for Level 2 world-model scaffold."""

from std.random import seed
from std.testing import TestSuite, assert_true

from src.data.world_model import (
    ScenarioCard,
    default_scenario_library,
    fill_beat,
    generate_random_scenario_text,
    generate_scenario_text,
)


def test_fill_beat_substitutes_character_and_setting() raises:
    var character_bindings = List[String]()
    character_bindings.append(String("Alice"))
    character_bindings.append(String("Bob"))
    var template = String("{char1} and {char2} walked to the {setting}.")
    var filled = fill_beat(template, character_bindings, String("park"))
    assert_true(filled == String("Alice and Bob walked to the park."))


def test_fill_beat_leaves_unbound_slot_literal() raises:
    var character_bindings = List[String]()
    character_bindings.append(String("Alice"))
    var template = String("{char1} waved at {char3}.")   # char3 not bound
    var filled = fill_beat(template, character_bindings, String("park"))
    assert_true(filled == String("Alice waved at {char3}."))


def test_default_scenario_library_has_multiple_cards() raises:
    var library = default_scenario_library()
    assert_true(len(library) >= 3)


def test_generated_scenario_has_no_unfilled_placeholders() raises:
    seed(0)
    var library = default_scenario_library()
    for card_index in range(len(library)):
        var card = library[card_index].copy()
        var text = generate_scenario_text(card)
        var bytes = text.as_bytes()
        var saw_left_brace = False
        var saw_right_brace = False
        for offset in range(len(bytes)):
            if bytes[offset] == UInt8(ord("{")):
                saw_left_brace = True
            if bytes[offset] == UInt8(ord("}")):
                saw_right_brace = True
        assert_true(not saw_left_brace)
        assert_true(not saw_right_brace)


def test_generated_scenario_mentions_picked_setting() raises:
    seed(1)
    var library = default_scenario_library()
    # park_meeting card sets settings {park, garden, riverside}; generated
    # text must contain one of them at least once.
    var card = library[0].copy()
    var text = generate_scenario_text(card)
    var mentioned_setting = False
    for setting_index in range(len(card.setting_pool)):
        var setting = String(card.setting_pool[setting_index])
        var bytes_text = text.as_bytes()
        var bytes_setting = setting.as_bytes()
        if len(bytes_setting) > len(bytes_text):
            continue
        for start_offset in range(len(bytes_text) - len(bytes_setting) + 1):
            var matches = True
            for inner_offset in range(len(bytes_setting)):
                if bytes_text[start_offset + inner_offset] != bytes_setting[inner_offset]:
                    matches = False
                    break
            if matches:
                mentioned_setting = True
                break
    assert_true(mentioned_setting)


def test_generated_scenario_contains_multiple_beats() raises:
    seed(2)
    var library = default_scenario_library()
    for card_index in range(len(library)):
        var card = library[card_index].copy()
        var text = generate_scenario_text(card)
        # Each default card has 4 beats → at least 3 period separators
        var bytes = text.as_bytes()
        var period_count = 0
        for offset in range(len(bytes)):
            if bytes[offset] == UInt8(ord(".")):
                period_count += 1
        assert_true(period_count >= 3)


def test_generate_random_scenario_text_nonempty() raises:
    seed(3)
    var library = default_scenario_library()
    for _ in range(8):
        var text = generate_random_scenario_text(library)
        assert_true(len(text.as_bytes()) > 0)


def test_generate_random_scenario_text_empty_library_raises() raises:
    var empty = List[ScenarioCard]()
    var raised = False
    try:
        var _text = generate_random_scenario_text(empty)
    except Error:
        raised = True
    assert_true(raised)


def main() raises:
    var suite = TestSuite()
    suite.test[test_fill_beat_substitutes_character_and_setting]()
    suite.test[test_fill_beat_leaves_unbound_slot_literal]()
    suite.test[test_default_scenario_library_has_multiple_cards]()
    suite.test[test_generated_scenario_has_no_unfilled_placeholders]()
    suite.test[test_generated_scenario_mentions_picked_setting]()
    suite.test[test_generated_scenario_contains_multiple_beats]()
    suite.test[test_generate_random_scenario_text_nonempty]()
    suite.test[test_generate_random_scenario_text_empty_library_raises]()
    suite^.run()
