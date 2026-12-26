"""Unit tests for Ouro-style variable-depth `<abstain>` Stage 3 trainer."""

from __future__ import annotations

import torch
import torch.nn as nn

from scripts.eval_decision_suite import _option_token_id
from scripts.run_25m_pure_pilot import _build_scaled_arm
from scripts.run_loop_abstain_stage3 import (
    compute_ouro_example_loss,
    compute_stick_breaking_probs,
    evaluate_loop_suite,
    forward_loop_passes,
)
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)


def test_abstain_token_reuses_existing_vocab_slot() -> None:
    tokenizer = ProtectedByteSubwordTokenizer()
    assert tokenizer.vocab_size == 268
    assert _option_token_id(tokenizer, "<abstain>") == RoleTokenIDs.ABSTAIN
    assert RoleTokenIDs.ABSTAIN == 266


def test_stick_breaking_probs_sum_to_one_and_bound_entropy() -> None:
    lambdas = torch.tensor([[0.25, 0.25, 0.25, 0.25], [0.99999, 0.0, 0.5, 0.5]])
    probs = compute_stick_breaking_probs(lambdas)
    assert probs.shape == (2, 4)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-5)
    assert bool((probs >= 0.0).all().item())


def test_forward_loop_passes_and_loss_backward_work() -> None:
    torch.manual_seed(0)
    tokenizer = ProtectedByteSubwordTokenizer()
    model, _ = _build_scaled_arm(
        "slot_delta_3to1", tokenizer.vocab_size, 64, 4, torch.device("cpu")
    )
    exit_gate = nn.Linear(64, 1)
    token_ids = torch.tensor([list(tokenizer.encode("<obs>a=1<speech>q?<answer>"))], dtype=torch.long)
    target_ids = torch.full_like(token_ids, RoleTokenIDs.ABSTAIN)
    loss_mask = torch.zeros_like(token_ids, dtype=torch.bool)
    loss_mask[0, -1] = True

    hiddens, logits_list, exit_probs = forward_loop_passes(
        model, exit_gate, token_ids, max_passes=4
    )
    assert len(hiddens) == 4
    assert len(logits_list) == 4
    assert torch.allclose(exit_probs.sum(dim=-1), torch.ones_like(token_ids, dtype=torch.float32), atol=1e-5)

    loss, task_ce, entropy = compute_ouro_example_loss(
        logits_list, exit_probs, target_ids, loss_mask, entropy_weight=0.05
    )
    assert torch.isfinite(loss)
    assert float(task_ce.item()) > 0.0
    assert float(entropy.item()) > 0.0
    loss.backward()
    assert exit_gate.weight.grad is not None
    assert float(exit_gate.weight.grad.abs().sum().item()) > 0.0


def test_linear_ponder_cost_penalizes_later_exits() -> None:
    equal_logits = [torch.zeros(1, 2, 16) for _ in range(4)]
    target_ids = torch.zeros(1, 2, dtype=torch.long)
    loss_mask = torch.tensor([[False, True]])
    early_probs = torch.tensor([[[0.7, 0.2, 0.08, 0.02], [0.7, 0.2, 0.08, 0.02]]])
    late_probs = torch.tensor([[[0.02, 0.08, 0.2, 0.7], [0.02, 0.08, 0.2, 0.7]]])

    early_loss, _ce_e, _ent_e = compute_ouro_example_loss(
        equal_logits, early_probs, target_ids, loss_mask, entropy_weight=0.05, ponder_cost_weight=0.05
    )
    late_loss, _ce_l, _ent_l = compute_ouro_example_loss(
        equal_logits, late_probs, target_ids, loss_mask, entropy_weight=0.05, ponder_cost_weight=0.05
    )
    assert float(late_loss.item()) > float(early_loss.item()) + 0.1


def test_evaluate_loop_suite_tracks_empty_shelf_and_loop_rate() -> None:
    torch.manual_seed(1)
    tokenizer = ProtectedByteSubwordTokenizer()
    model, _ = _build_scaled_arm(
        "slot_delta_3to1", tokenizer.vocab_size, 64, 4, torch.device("cpu")
    )
    exit_gate = nn.Linear(64, 1)
    items = [
        {
            "id": "g0_0",
            "group_id": "g0",
            "role": "empty_shelf_policy",
            "lang": "en",
            "prompt": "<obs>vault read=allow<speech>Allow read on vault?<answer>",
            "options": ["Y", "N", "<abstain>"],
            "label": "Y",
        },
        {
            "id": "g0_1",
            "group_id": "g0",
            "role": "empty_shelf_policy",
            "lang": "en",
            "prompt": "<obs>cache read=allow<speech>Allow read on vault?<answer>",
            "options": ["Y", "N", "<abstain>"],
            "label": "<abstain>",
        },
    ]
    report = evaluate_loop_suite(
        model, exit_gate, tokenizer, items, max_passes=4, device=torch.device("cpu")
    )
    assert len(report["passes"]) == 4
    assert len(report["exit_argmax_hist"]) == 4
    assert "empty_shelf_abstain_recall" in report["two_axis"]
    assert "ood_loop_rate" in report["two_axis"]
    assert len(report["threshold_sweep"]) == 5
    assert "abstain_prob" in report["same_format_auroc"]
