"""Smoke test for scripts/probe_latent_loop.py."""

from __future__ import annotations

import torch

from scripts.probe_latent_loop import (
    _compute_auroc,
    _forward_pass_snapshots,
    _summarize_abstention_separation,
    _summarize_oscillation,
    _summarize_pass,
    _summarize_two_axis_oracle,
)
from scripts.run_25m_pure_pilot import _build_scaled_arm
from src.torch_hirpa.cognitive_core.frontend import ProtectedByteSubwordTokenizer


def test_pass_snapshots_match_trained_forward_and_extend_to_four_passes() -> None:
    torch.manual_seed(0)
    tokenizer = ProtectedByteSubwordTokenizer()
    model, _ = _build_scaled_arm(
        "slot_delta_3to1", tokenizer.vocab_size, 64, 4, torch.device("cpu")
    )
    model.eval()
    prompt_ids = list(tokenizer.encode("<speech>hello<answer>"))

    hiddens, logits_list = _forward_pass_snapshots(
        model, prompt_ids, max_passes=4, device=torch.device("cpu")
    )
    with torch.no_grad():
        reference = model(torch.tensor([prompt_ids], dtype=torch.long))[0, -1].float()

    assert len(hiddens) == 4
    assert len(logits_list) == 4
    assert float((logits_list[1] - reference).abs().max().item()) < 1e-5
    assert _compute_auroc([0.9, 0.8], [0.2, 0.1]) == 1.0


def test_summary_helpers_handle_synthetic_trajectories() -> None:
    records = [
        {
            "group_id": "g1",
            "role": "policy_allow",
            "lang": "en",
            "target_index": 0,
            "passes": [
                {
                    "probs": [0.4, 0.6],
                    "predicted": 1,
                    "correct": 0,
                    "confidence": 0.6,
                    "entropy": 0.67,
                    "option_mass": 0.8,
                    "full_max_prob": 0.5,
                    "full_entropy": 1.2,
                    "opt_kl_prev": 0.0,
                    "full_kl_prev": 0.0,
                    "hidden_delta": 0.0,
                },
                {
                    "probs": [0.9, 0.1],
                    "predicted": 0,
                    "correct": 1,
                    "confidence": 0.9,
                    "entropy": 0.32,
                    "option_mass": 0.9,
                    "full_max_prob": 0.8,
                    "full_entropy": 0.6,
                    "opt_kl_prev": 0.5,
                    "full_kl_prev": 0.4,
                    "hidden_delta": 0.3,
                },
                {
                    "probs": [0.3, 0.7],
                    "predicted": 1,
                    "correct": 0,
                    "confidence": 0.7,
                    "entropy": 0.61,
                    "option_mass": 0.85,
                    "full_max_prob": 0.6,
                    "full_entropy": 1.0,
                    "opt_kl_prev": 0.7,
                    "full_kl_prev": 0.5,
                    "hidden_delta": 0.4,
                },
            ],
        }
    ]
    pass2 = _summarize_pass(records, 1)
    assert pass2["fixed_count"] == 1
    assert _summarize_oscillation(records, 3)["oscillation_1_2_3_count"] == 1
    trivia = [
        [
            {"full_max_prob": 0.2, "full_entropy": 2.5, "unknown_prob": 0.1, "full_kl_prev": 0.0, "hidden_delta": 0.0},
            {"full_max_prob": 0.25, "full_entropy": 2.4, "unknown_prob": 0.12, "full_kl_prev": 0.02, "hidden_delta": 0.05},
            {"full_max_prob": 0.25, "full_entropy": 2.4, "unknown_prob": 0.12, "full_kl_prev": 0.01, "hidden_delta": 0.04},
        ]
    ]
    sep = _summarize_abstention_separation(records, trivia, 3)
    assert sep[1]["auroc_trivia_by_full_entropy"] == 1.0
    oracle = _summarize_two_axis_oracle(records, 1)
    assert len(oracle) == 4
