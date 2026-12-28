"""Mojo TestSuite for the pure-Mojo wake-sleep file-seam controller."""

from std.math import abs
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from src.training.parent_infant import (
    CanarySnapshot,
    EpisodeClassUnknownWord,
    EpisodeRecord,
    EpisodicBuffer,
    VerifierMojoEnv,
)
from src.training.wake_sleep_controller import (
    export_sleep_batch,
    finalize_sleep_cycle,
    parse_canary_snapshot_json,
)


def _vec(x: Float32, y: Float32, z: Float32) -> List[Float32]:
    var vector = List[Float32]()
    vector.append(x)
    vector.append(y)
    vector.append(z)
    return vector^


def _sample_buffer() raises -> EpisodicBuffer:
    var buffer = EpisodicBuffer(
        max_capacity=16,
        hard_example_tail_count=1,
        duplicate_similarity_threshold=Float32(0.95),
    )
    _ = buffer.try_append(
        EpisodeRecord(
            "ep_a",
            EpisodeClassUnknownWord,
            "ko",
            "p1",
            "카르넬이 뭐예요?",
            "카르넬",
            "파란 돌이야.",
            "f1",
            "파란 돌",
            VerifierMojoEnv,
            Float32(0.9),
            _vec(1.0, 0.0, 0.0),
        )
    )
    _ = buffer.try_append(
        EpisodeRecord(
            "ep_b",
            EpisodeClassUnknownWord,
            "en",
            "p2",
            "What is zorb?",
            "zorb",
            "A warm lamp.",
            "f2",
            "warm lamp",
            VerifierMojoEnv,
            Float32(0.4),
            _vec(0.0, 1.0, 0.0),
        )
    )
    _ = buffer.try_append(
        EpisodeRecord(
            "ep_c",
            EpisodeClassUnknownWord,
            "ko",
            "p3",
            "밀론 뜻이 뭐야?",
            "밀론",
            "작은 종이야.",
            "f3",
            "작은 종",
            VerifierMojoEnv,
            Float32(0.2),
            _vec(-1.0, 0.0, 0.0),
        )
    )
    return buffer^


def test_parse_canary_snapshot_valid_and_nan() raises:
    var valid = parse_canary_snapshot_json(
        "{\"eval_ood_accuracy\": 0.72, \"proofwriter_accuracy\": 0.585, "
        "\"empty_shelf_auroc\": 7.5e-1, \"rc_gates_mean\": 0.9}"
    )
    assert_true(abs(valid.eval_ood_accuracy - Float32(0.72)) < Float32(1e-5))
    assert_true(abs(valid.proofwriter_accuracy - Float32(0.585)) < Float32(1e-5))
    assert_true(abs(valid.empty_shelf_auroc - Float32(0.75)) < Float32(1e-5))

    var missing = parse_canary_snapshot_json(
        "{\"eval_ood_accuracy\": null, \"proofwriter_accuracy\": 0.58, "
        "\"empty_shelf_auroc\": \"nan\", \"rc_gates_mean\": 0.9}"
    )
    assert_false(missing.eval_ood_accuracy == missing.eval_ood_accuracy)
    assert_false(missing.empty_shelf_auroc == missing.empty_shelf_auroc)


def test_export_and_promote_rotates_buffer() raises:
    var buffer = _sample_buffer()
    var batch_path = "/tmp/hirpa_test_sleep_batch.jsonl"
    var canary_path = "/tmp/hirpa_test_canary_good.json"
    var decision_path = "/tmp/hirpa_test_decision_good.json"

    var export_summary = export_sleep_batch(buffer, 8, Float32(0.3), batch_path)
    assert_equal(export_summary.exported_new_count, 2)
    assert_equal(export_summary.anchor_target_count, 6)

    with open(batch_path, "r") as handle:
        var content = handle.read()
        assert_true(content.find("ep_a") is not None)
        assert_true(content.find("ep_c") is not None)

    with open(canary_path, "w") as handle:
        handle.write(
            "{\"eval_ood_accuracy\":0.71,\"proofwriter_accuracy\":0.59,"
            "\"empty_shelf_auroc\":0.76,\"rc_gates_mean\":0.91}\n"
        )

    var baseline = CanarySnapshot(Float32(0.70), Float32(0.58), Float32(0.75), Float32(0.90))
    var commit = finalize_sleep_cycle(
        buffer,
        baseline,
        canary_path,
        decision_path,
        Float32(0.02),
        Float32(0.2),
        3,
        Float32(0.85),
    )
    assert_true(commit.promoted)
    assert_equal(commit.remaining_buffer_count, 1)
    assert_equal(buffer.records[0].episode_id, "ep_a")
    assert_equal(commit.next_difficulty_level, 4)

    with open(decision_path, "r") as handle:
        var decision_text = handle.read()
        assert_true(decision_text.find("\"promote\":true") is not None)


def test_nan_canary_rejects_and_preserves_buffer() raises:
    var buffer = _sample_buffer()
    var canary_path = "/tmp/hirpa_test_canary_nan.json"
    var decision_path = "/tmp/hirpa_test_decision_nan.json"

    with open(canary_path, "w") as handle:
        handle.write(
            "{\"eval_ood_accuracy\":\"nan\",\"proofwriter_accuracy\":0.59,"
            "\"empty_shelf_auroc\":0.76,\"rc_gates_mean\":0.91}\n"
        )

    var baseline = CanarySnapshot(Float32(0.70), Float32(0.58), Float32(0.75), Float32(0.90))
    var commit = finalize_sleep_cycle(
        buffer,
        baseline,
        canary_path,
        decision_path,
        Float32(0.02),
        Float32(0.2),
        3,
        Float32(0.85),
    )
    assert_false(commit.promoted)
    assert_equal(commit.failed_metric, "eval_ood_accuracy")
    assert_equal(commit.remaining_buffer_count, 3)
    assert_equal(commit.next_difficulty_level, 3)

    with open(decision_path, "r") as handle:
        var decision_text = handle.read()
        assert_true(decision_text.find("\"promote\":false") is not None)


def main() raises:
    var suite = TestSuite()
    suite.test[test_parse_canary_snapshot_valid_and_nan]()
    suite.test[test_export_and_promote_rotates_buffer]()
    suite.test[test_nan_canary_rejects_and_preserves_buffer]()
    suite^.run()
