"""Mojo TestSuite for pure-Mojo Parent-Infant continual learning loop core."""

from std.testing import TestSuite, assert_equal, assert_false, assert_true

from src.training.parent_infant import (
    CanarySnapshot,
    EpisodeRecord,
    EpisodicBuffer,
    adjust_difficulty_level,
    build_teacher_mission_prompt,
    compute_sleep_batch_counts,
    evaluate_promotion,
    format_episode_jsonl,
    is_repetitive_utterance,
    parse_teacher_turn,
    score_specificity,
)


def test_teacher_mission_prompt_ko_and_en() raises:
    var korean = build_teacher_mission_prompt("ko", "물 머", 3, 2)
    assert_true(korean.find("물 머") is not None)
    assert_true(korean.find("<recast>") is not None)
    assert_true(korean.find("수준=2/10") is not None)

    var english = build_teacher_mission_prompt("en", "want wa", 4, 1)
    assert_true(english.find("want wa") is not None)
    assert_true(english.find("level=1/10") is not None)
    assert_true(english.find("<verdict>") is not None)


def test_parse_teacher_turn_valid_and_invalid() raises:
    var reply = parse_teacher_turn(
        "<recast>물 마시고 싶구나</recast><verdict>accepted</verdict><next>컵을 가리켜 볼까?</next>"
    )
    assert_true(reply.valid_format)
    assert_true(reply.accepted)
    assert_equal(reply.recast, "물 마시고 싶구나")
    assert_equal(reply.next_stimulus, "컵을 가리켜 볼까?")

    var rejected = parse_teacher_turn(
        "<recast>다시 말해 보자</recast><verdict>rejected</verdict><next>사과라고 말해 봐</next>"
    )
    assert_true(rejected.valid_format)
    assert_false(rejected.accepted)

    var missing_tag = parse_teacher_turn("<recast>broken</recast>")
    assert_false(missing_tag.valid_format)
    assert_false(missing_tag.accepted)

    var bad_verdict = parse_teacher_turn(
        "<recast>ok</recast><verdict>maybe</verdict><next>hi</next>"
    )
    assert_false(bad_verdict.valid_format)


def test_specificity_and_repetition_guards() raises:
    assert_true(score_specificity("카르넬이 무슨 뜻인가요?", "카르넬"))
    assert_false(score_specificity("잘 모르겠습니다.", "카르넬"))
    assert_false(score_specificity("hello", ""))

    var recent = List[String]()
    recent.append("I do not know what zorb means")
    assert_true(is_repetitive_utterance("I do not know what flib means", recent, Float32(0.5)))
    assert_false(is_repetitive_utterance("Could you define flib in this rule?", recent, Float32(0.5)))


def test_episodic_buffer_blocks_unverified_and_duplicates() raises:
    var buffer = EpisodicBuffer()
    var unverified = EpisodeRecord(
        "ep_1", "ko", "옹알이", "교정", "다음", "x", "unverified", True, Float32(0.9)
    )
    assert_false(buffer.try_append(unverified^))

    var rejected = EpisodeRecord(
        "ep_2", "ko", "옹알이", "교정", "다음", "x", "teacher_verified", False, Float32(0.9)
    )
    assert_false(buffer.try_append(rejected^))

    var valid = EpisodeRecord(
        "ep_3", "ko", "물 머", "응 물 마시고 싶구나", "뜨거워 차가워?", "", "teacher_verified", True, Float32(0.6)
    )
    assert_true(buffer.try_append(valid^))

    var duplicate = EpisodeRecord(
        "ep_4", "ko", "물 머", "응 물 마시고 싶구나", "다른 질문", "", "user_correction", True, Float32(0.5)
    )
    assert_false(buffer.try_append(duplicate^))
    assert_equal(buffer.count(), 1)

    buffer.clear()
    assert_equal(buffer.count(), 0)


def test_sleep_batch_counts_and_zpd_thermostat() raises:
    var counts = compute_sleep_batch_counts(32, 100, Float32(0.3))
    assert_equal(counts[0], 9)
    assert_equal(counts[1], 23)

    var sparse_counts = compute_sleep_batch_counts(32, 4, Float32(0.3))
    assert_equal(sparse_counts[0], 4)
    assert_equal(sparse_counts[1], 28)

    assert_equal(adjust_difficulty_level(3, Float32(0.85)), 4)
    assert_equal(adjust_difficulty_level(3, Float32(0.50)), 3)
    assert_equal(adjust_difficulty_level(3, Float32(0.15)), 2)
    assert_equal(adjust_difficulty_level(1, Float32(0.05)), 1)
    assert_equal(adjust_difficulty_level(10, Float32(0.95)), 10)


def test_canary_promotion_and_rollback() raises:
    var baseline = CanarySnapshot(Float32(0.70), Float32(0.58), Float32(0.75), Float32(0.90))
    var good = CanarySnapshot(Float32(0.69), Float32(0.60), Float32(0.74), Float32(0.89))
    var good_decision = evaluate_promotion(baseline, good, Float32(0.02))
    assert_true(good_decision.promote)
    assert_equal(good_decision.failed_metric, "")

    var bad_pw = CanarySnapshot(Float32(0.72), Float32(0.54), Float32(0.78), Float32(0.91))
    var bad_decision = evaluate_promotion(baseline, bad_pw, Float32(0.02))
    assert_false(bad_decision.promote)
    assert_equal(bad_decision.failed_metric, "proofwriter_accuracy")


def test_jsonl_escaping() raises:
    var record = EpisodeRecord(
        "ep_json",
        "ko",
        "\"안녕\"\n세상",
        "안녕\\반가워",
        "다음",
        "단어",
        "user_correction",
        True,
        Float32(0.5),
    )
    var line = format_episode_jsonl(record)
    assert_true(line.find("\\\"안녕\\\"\\n세상") is not None)
    assert_true(line.find("안녕\\\\반가워") is not None)
    assert_true(line.find("\"accepted\":true") is not None)


def main() raises:
    var suite = TestSuite()
    suite.test[test_teacher_mission_prompt_ko_and_en]()
    suite.test[test_parse_teacher_turn_valid_and_invalid]()
    suite.test[test_specificity_and_repetition_guards]()
    suite.test[test_episodic_buffer_blocks_unverified_and_duplicates]()
    suite.test[test_sleep_batch_counts_and_zpd_thermostat]()
    suite.test[test_canary_promotion_and_rollback]()
    suite.test[test_jsonl_escaping]()
    suite^.run()
