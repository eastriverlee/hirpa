"""Tests for official LeJEPA SIGReg, isomorphic logic tasks, and latent alignment."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from src.torch_hirpa.cognitive_core.jepa import (
    LatentTransitionPredictor,
    LeJEPAAlignmentLoss,
    SIGReg,
    pool_last_valid_latent,
)
from src.torch_hirpa.cognitive_core.logic_tasks import build_isomorphic_logic_dataset


def test_sigreg_distinguishes_isotropic_gaussian_from_collapsed() -> None:
    torch.manual_seed(0)
    sigreg = SIGReg(knots=17, slice_count=128)
    healthy = torch.randn(1, 512, 32)
    collapsed = torch.ones(1, 512, 32)
    healthy_loss = sigreg(healthy).item()
    collapsed_loss = sigreg(collapsed).item()
    assert math.isfinite(healthy_loss) and math.isfinite(collapsed_loss)
    assert collapsed_loss > healthy_loss * 50.0


def test_lejepa_alignment_loss_backward_and_components() -> None:
    torch.manual_seed(1)
    criterion = LeJEPAAlignmentLoss(model_dimension=32, projection_dimension=16, lamb=0.02)
    views = torch.randn(3, 16, 32, requires_grad=True)
    total, inv, reg = criterion(views)
    assert math.isfinite(total.item())
    assert math.isclose(total.item(), 0.02 * reg.item() + 0.98 * inv.item(), rel_tol=1e-5)
    total.backward()
    assert views.grad is not None and torch.isfinite(views.grad).all()


def test_isomorphic_logic_dataset_and_latent_helpers() -> None:
    train = build_isomorphic_logic_dataset(count_per_family=4, seed=42, ood=False)
    ood = build_isomorphic_logic_dataset(count_per_family=4, seed=99, ood=True)
    assert len(train) == 12 and len(ood) == 12
    for example in train:
        assert example.symbolic_prompt != example.english_prompt
        assert example.korean_prompt != example.english_prompt
        assert example.answer.endswith("<EOS>")
        assert len(example.symbolic_trace) >= 2

    predictor = LatentTransitionPredictor(dimension=16)
    z = torch.randn(4, 16)
    assert predictor(z).shape == (4, 16)

    hidden = torch.randn(2, 5, 8)
    mask = torch.tensor([[True, True, True, False, False], [True, True, True, True, True]])
    pooled = pool_last_valid_latent(hidden, mask)
    assert torch.equal(pooled[0], hidden[0, 2])
    assert torch.equal(pooled[1], hidden[1, 4])
