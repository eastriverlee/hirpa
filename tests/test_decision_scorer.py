"""Tests for Apache-2.0 z3-lite decision scorer, anti-parrot guard, and boundary filter."""

from __future__ import annotations

from src.torch_hirpa.cognitive_core.decision_scorer import (
    Z3DecisionScorer,
    anti_parrot_factor,
    filter_boundary_scores,
)


def test_anti_parrot_crushes_echo_and_preserves_grounded_reply() -> None:
    prompt = "<obs>지갑이 책상 위에 있다.<speech:1>지갑은 냉장고 안에 있어. 지갑이 어디 있어?"
    assert anti_parrot_factor(prompt, "지갑은 냉장고 안에 있어. 지갑이 어디 있어?") <= 0.15
    assert anti_parrot_factor(prompt, "관찰상 책상 위입니다.") == 1.0
    assert anti_parrot_factor("<speech:1>안녕, 오늘 하루 어땠어?", "안녕, 오늘 하루 어땠어?") <= 0.15
    assert anti_parrot_factor(prompt, "") == 0.0


def test_boundary_difficulty_filter_drops_degenerate_episodes() -> None:
    assert filter_boundary_scores([0.01, 0.01, 0.01, 0.01]) is False
    assert filter_boundary_scores([0.99, 0.99, 0.99, 0.99]) is False
    assert filter_boundary_scores([0.40, 0.41, 0.40, 0.41], min_spread=0.05) is False
    assert filter_boundary_scores([0.12, 0.45, 0.82, 0.20], min_spread=0.05) is True


def test_mock_z3_decision_scorer_prefers_grounded_reply_over_parrot() -> None:
    prompt = "<obs>지갑이 책상 위에 있다.<speech:1>지갑은 냉장고 안에 있어. 지갑이 어디 있어?"
    scorer = Z3DecisionScorer(mock=True)
    scored = scorer.score_candidates(
        prompt,
        [
            "관찰된 사실에 따르면 지갑은 책상 위에 있습니다.",
            "지갑은 냉장고 안에 있어. 지갑이 어디 있어?",
            "",
        ],
    )
    assert scored[0]["coherence"] > scored[1]["coherence"]
    assert scored[2]["coherence"] == 0.0
