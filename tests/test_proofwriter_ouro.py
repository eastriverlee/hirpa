"""Smoke test for ProofWriter multi-hop Ouro evaluator."""

from __future__ import annotations

import torch
import torch.nn as nn

from scripts.fetch_public_decision_benchmarks import build_proofwriter_thought
from scripts.run_25m_pure_pilot import _build_scaled_arm
from scripts.run_proofwriter_ouro import (
    evaluate_proofwriter_by_depth,
    evaluate_proofwriter_thought,
)
from src.torch_hirpa.cognitive_core.frontend import ProtectedByteSubwordTokenizer


def test_build_proofwriter_thought_covers_true_false_and_unknown() -> None:
    proofs = (
        "@0: The mouse is cold.[(triple1)] "
        "@1: The mouse is blue.[(((triple1) -> rule1))] "
        "@2: The mouse does not visit the rabbit.[(((triple1) -> rule2))]"
    )
    pos = build_proofwriter_thought("The mouse is blue.", "True", 1, proofs)
    neg = build_proofwriter_thought("The mouse visits the rabbit.", "False", 2, proofs)
    unk = build_proofwriter_thought("The mouse is round.", "Unknown", 3, proofs)
    assert "@1:The mouse is blue. match" in pos
    assert "@2:The mouse does not visit the rabbit. contra" in neg
    assert "@1:The mouse is blue." in neg
    assert unk.endswith("no_proof")


def test_evaluate_proofwriter_thought_smoke() -> None:
    torch.manual_seed(0)
    tokenizer = ProtectedByteSubwordTokenizer()
    model, _ = _build_scaled_arm(
        "slot_delta_3to1", tokenizer.vocab_size, 64, 4, torch.device("cpu")
    )
    items = [
        {
            "id": "g0",
            "group_id": "g0",
            "role": "proofwriter_d0",
            "depth": 0,
            "prompt": "<obs>Anne is cold.<speech>Anne is cold. [Y/N]: <answer>",
            "thought": "@0:Anne is cold. match",
            "options": ["Y", "N", "<abstain>"],
            "label": "Y",
        },
        {
            "id": "g1",
            "group_id": "g1",
            "role": "proofwriter_d2",
            "depth": 2,
            "prompt": "<obs>Anne is cold.<speech>Anne is round. [Y/N]: <answer>",
            "thought": "no_proof",
            "options": ["Y", "N", "<abstain>"],
            "label": "<abstain>",
        },
    ]
    report = evaluate_proofwriter_thought(
        model, tokenizer, items, max_thought_tokens=8, device=torch.device("cpu")
    )
    assert report["item_count"] == 2
    assert "abstain_recall" in report
    assert "answerable_acc" in report
    assert "d0" in report["by_depth_acc"] and "d2" in report["by_depth_acc"]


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
