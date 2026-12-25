"""Unit tests for coordinate-free LLM geometry and contrast-direction losses."""

from __future__ import annotations

import math

import torch

from scripts.extract_llm_stimulus import clean_prompt_for_host
from scripts.run_decision_stage3 import (
    compute_contrast_direction_loss,
    compute_relational_geometry_loss,
)


def test_relational_geometry_loss_is_rotation_and_scale_invariant() -> None:
    torch.manual_seed(0)
    stimulus = torch.randn(6, 16)
    rotation, _ = torch.linalg.qr(torch.randn(16, 16))
    rotated_scaled = (stimulus @ rotation) * 3.7
    loss = compute_relational_geometry_loss(rotated_scaled, stimulus)
    assert math.isclose(float(loss.item()), 0.0, abs_tol=1e-5)


def test_contrast_direction_loss_handles_rotation_and_singletons() -> None:
    torch.manual_seed(1)
    stimulus = torch.randn(5, 12)
    rotation, _ = torch.linalg.qr(torch.randn(12, 12))
    rotated = stimulus @ rotation
    zero_loss = compute_contrast_direction_loss(
        rotated, stimulus, ["g0", "g0", "g1", "g1", "solo"]
    )
    assert math.isclose(float(zero_loss.item()), 0.0, abs_tol=1e-5)

    singleton_loss = compute_contrast_direction_loss(
        rotated[:2], stimulus[:2], ["a", "b"]
    )
    assert float(singleton_loss.item()) == 0.0


def test_clean_prompt_for_host_strips_hirpa_role_tags() -> None:
    raw = "<obs>a=1<data>ff<speech>ok?<answer>"
    cleaned = clean_prompt_for_host(raw)
    assert "<obs>" not in cleaned
    assert "<answer>" not in cleaned
    assert "[OBS]" in cleaned and "[DATA]" in cleaned and "[QUERY]" in cleaned


def test_dual_teacher_gram_consensus_accepts_mismatched_dims() -> None:
    torch.manual_seed(2)
    teacher_a = torch.randn(5, 16)
    teacher_b = torch.randn(5, 24)
    rotation_a, _ = torch.linalg.qr(torch.randn(16, 16))
    hirpa_a = teacher_a @ rotation_a
    loss_same = compute_relational_geometry_loss(hirpa_a, [teacher_a, teacher_a])
    assert math.isclose(float(loss_same.item()), 0.0, abs_tol=1e-5)
    loss_dual = compute_relational_geometry_loss(hirpa_a, [teacher_a, teacher_b])
    ctr_dual = compute_contrast_direction_loss(
        hirpa_a, [teacher_a, teacher_b], ["g0", "g0", "g1", "g1", "solo"]
    )
    assert math.isfinite(float(loss_dual.item())) and math.isfinite(float(ctr_dual.item()))
