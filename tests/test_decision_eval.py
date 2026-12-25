"""Unit tests for Jev-style decision evaluation metrics."""

from __future__ import annotations

import math

from scripts.eval_decision_suite import (
    compute_brier_score,
    compute_ece,
    compute_selective_accuracy,
    compute_soft_ce_bits,
    compute_target_relative_ece,
    summarize_records,
)


def test_brier_score_perfect_and_uniform() -> None:
    perfect = compute_brier_score([[1.0, 0.0], [0.0, 1.0]], [0, 1])
    assert math.isclose(perfect, 0.0, abs_tol=1e-9)
    uniform = compute_brier_score([[0.5, 0.5], [0.5, 0.5]], [0, 1])
    assert math.isclose(uniform, 0.5, abs_tol=1e-9)


def test_ece_zero_when_calibrated() -> None:
    calibrated = compute_ece([0.8, 0.8, 0.8, 0.8, 0.8], [1, 1, 1, 1, 0])
    assert math.isclose(calibrated, 0.0, abs_tol=1e-9)
    overconfident = compute_ece([1.0, 1.0], [1, 0])
    assert math.isclose(overconfident, 0.5, abs_tol=1e-9)


def test_selective_accuracy_orders_by_confidence() -> None:
    confidences = [0.95, 0.90, 0.55, 0.51]
    correctness = [1, 1, 0, 0]
    assert math.isclose(compute_selective_accuracy(confidences, correctness, 0.5), 1.0)
    assert math.isclose(compute_selective_accuracy(confidences, correctness, 1.0), 0.5)


def test_summarize_records_contrast_group_consistency() -> None:
    records = [
        {
            "group_id": "g0",
            "probs": [0.9, 0.1],
            "target_index": 0,
            "confidence": 0.9,
            "correct": 1,
            "option_mass": 0.8,
            "latency_ms": 1.0,
        },
        {
            "group_id": "g0",
            "probs": [0.2, 0.8],
            "target_index": 1,
            "confidence": 0.8,
            "correct": 1,
            "option_mass": 0.7,
            "latency_ms": 2.0,
        },
        {
            "group_id": "g1",
            "probs": [0.9, 0.1],
            "target_index": 0,
            "confidence": 0.9,
            "correct": 1,
            "option_mass": 0.8,
            "latency_ms": 1.0,
        },
        {
            "group_id": "g1",
            "probs": [0.9, 0.1],
            "target_index": 1,
            "confidence": 0.9,
            "correct": 0,
            "option_mass": 0.6,
            "latency_ms": 2.0,
        },
    ]
    summary = summarize_records(records)
    assert summary["accuracy"] == 0.75
    assert summary["group_consistency"] == 0.5
    assert summary["group_count"] == 2


def test_soft_ce_and_target_ece() -> None:
    soft_ce = compute_soft_ce_bits([[0.5, 0.5]], [[1.0, 0.0]])
    assert math.isclose(soft_ce, 1.0, abs_tol=1e-9)
    exact_match = compute_target_relative_ece([0.7, 0.9], [0.7, 0.9], bin_count=2)
    assert math.isclose(exact_match, 0.0, abs_tol=1e-9)
    miscalibrated = compute_target_relative_ece([0.9, 0.9], [0.4, 0.4], bin_count=1)
    assert math.isclose(miscalibrated, 0.5, abs_tol=1e-9)
