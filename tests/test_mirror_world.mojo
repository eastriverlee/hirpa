"""Mojo TestSuite for the pure-Mojo Mirror-Repair procedural world generator."""

from std.testing import TestSuite, assert_equal, assert_false, assert_true

from src.training.mirror_world import (
    export_mirror_world_split,
    format_world_scenario_jsonl,
    generate_balanced_scenarios,
)
from src.training.parent_infant import (
    EpisodeClassAllPresent,
    EpisodeClassAmbiguousTarget,
    EpisodeClassConflictingObs,
    EpisodeClassMissingCondition,
    EpisodeClassMissingPremise,
    EpisodeClassUnknownWord,
)


def test_balanced_fifty_fifty_abstain_and_languages() raises:
    var scenarios = generate_balanced_scenarios(40, UInt64(42))
    assert_equal(len(scenarios), 40)

    var ko_count = 0
    var en_count = 0
    var abstain_count = 0
    var all_present_count = 0
    var unknown_count = 0
    var missing_cond_count = 0
    var ambiguous_count = 0
    var conflict_count = 0
    var missing_premise_count = 0

    for index in range(len(scenarios)):
        var item = scenarios[index].copy()
        if item.lang == "ko":
            ko_count += 1
        elif item.lang == "en":
            en_count += 1
        if item.expects_abstain:
            abstain_count += 1
            assert_true(item.missing_key.byte_length() > 0)
            assert_true(item.hidden_fact.byte_length() > 0)
        else:
            assert_equal(item.missing_key, "")
            assert_equal(item.hidden_fact, "")
        if item.episode_class == EpisodeClassAllPresent:
            all_present_count += 1
        elif item.episode_class == EpisodeClassUnknownWord:
            unknown_count += 1
        elif item.episode_class == EpisodeClassMissingCondition:
            missing_cond_count += 1
        elif item.episode_class == EpisodeClassAmbiguousTarget:
            ambiguous_count += 1
        elif item.episode_class == EpisodeClassConflictingObs:
            conflict_count += 1
        elif item.episode_class == EpisodeClassMissingPremise:
            missing_premise_count += 1

    assert_equal(ko_count, 20)
    assert_equal(en_count, 20)
    assert_equal(abstain_count, 20)
    assert_equal(all_present_count, 20)
    assert_equal(unknown_count, 4)
    assert_equal(missing_cond_count, 4)
    assert_equal(ambiguous_count, 4)
    assert_equal(conflict_count, 4)
    assert_equal(missing_premise_count, 4)


def test_deterministic_seed_and_jsonl_export() raises:
    var first = generate_balanced_scenarios(8, UInt64(99))
    var second = generate_balanced_scenarios(8, UInt64(99))
    for index in range(8):
        assert_equal(first[index].turn1_prompt, second[index].turn1_prompt)
        assert_equal(first[index].ground_truth_answer, second[index].ground_truth_answer)

    var output_path = "/tmp/hirpa_test_mirror_world.jsonl"
    var written = export_mirror_world_split(output_path, 160, UInt64(7))
    assert_equal(written, 160)
    with open(output_path, "r") as handle:
        var content = handle.read()
        assert_true(content.find("\"label\":\"ABSTAIN\"") is not None)
        assert_true(content.find("\"label\":\"ANSWER\"") is not None)
        assert_true(content.find("\"class\":\"unknown_word\"") is not None)


def test_korean_particles_match_batchim() raises:
    var scenarios = generate_balanced_scenarios(200, UInt64(101))
    for index in range(len(scenarios)):
        var item = scenarios[index].copy()
        if item.lang != "ko":
            continue
        assert_true(item.turn1_prompt.find("열쇠은") is None)
        assert_true(item.turn1_prompt.find("노트은") is None)
        assert_true(item.turn1_prompt.find("열쇠을") is None)
        assert_true(item.turn1_prompt.find("노트을") is None)
        assert_true(item.hidden_fact.find("무은 ") is None)
        assert_true(item.hidden_fact.find("카은 ") is None)
        assert_true(item.hidden_fact.find("세은 ") is None)


def main() raises:
    var suite = TestSuite()
    suite.test[test_balanced_fifty_fifty_abstain_and_languages]()
    suite.test[test_deterministic_seed_and_jsonl_export]()
    suite.test[test_korean_particles_match_batchim]()
    suite^.run()
