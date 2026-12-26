"""Smoke test for ProofWriter multi-hop Ouro evaluator."""

from __future__ import annotations

import torch
import torch.nn as nn

from scripts.run_25m_pure_pilot import _build_scaled_arm
from scripts.run_proofwriter_ouro import evaluate_proofwriter_by_depth
from src.torch_hirpa.cognitive_core.frontend import ProtectedByteSubwordTokenizer


def test_evaluate_proofwriter_by_depth_reports_all_depths_and_passes() -> None:
    torch.manual_seed(0)
    tokenizer = ProtectedByteSubwordTokenizer()
    model, _ = _build_scaled_arm(
        "slot_delta_3to1", tokenizer.vocab_size, 64, 4, torch.device("cpu")
    )
    exit_gate = nn.Linear(64, 1)
    items = [
        {
            "id": "g0",
            "group_id": "g0",
            "role": "proofwriter_d0",
            "depth": 0,
            "prompt": "<obs>Anne is cold.<speech>Anne is cold. [Y/N]: <answer>",
            "options": ["Y", "N", "<abstain>"],
            "label": "Y",
        },
        {
            "id": "g3",
            "group_id": "g3",
            "role": "proofwriter_d3",
            "depth": 3,
            "prompt": "<obs>Anne is cold. Cold things are blue.<speech>Anne is round. [Y/N]: <answer>",
            "options": ["Y", "N", "<abstain>"],
            "label": "<abstain>",
        },
    ]
    report = evaluate_proofwriter_by_depth(
        model, exit_gate, tokenizer, items, max_passes=4, device=torch.device("cpu")
    )
    assert len(report["passes"]) == 4
    assert "d0" in report["by_depth"]
    assert "d3" in report["by_depth"]
    assert len(report["by_depth"]["d3"]["pass_acc"]) == 4
    assert 1.0 <= report["by_depth"]["d3"]["expected_exit_pass"] <= 4.0
