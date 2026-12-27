"""Smoke test for ProofWriter multi-hop Ouro evaluator."""

from __future__ import annotations

import torch
import torch.nn as nn

from scripts.fetch_public_decision_benchmarks import (
    build_proofwriter_thought,
    build_verdict_free_forward_thought,
)
from scripts.run_25m_pure_pilot import _build_scaled_arm
from scripts.run_loop_abstain_stage3 import (
    compute_ouro_example_loss,
    split_thought_and_answer_masks,
)
from scripts.run_proofwriter_ouro import (
    _sample_proofwriter_contrast_chunks,
    _train_step,
    evaluate_proofwriter_by_depth,
    evaluate_proofwriter_thought,
)
from src.torch_hirpa.cognitive_core.frontend import ProtectedByteSubwordTokenizer
from src.torch_hirpa.cognitive_core.thought_tasks import TokenizedTaskExample


def test_sample_proofwriter_contrast_chunks_keeps_triples_together() -> None:
    import random

    tokenizer = ProtectedByteSubwordTokenizer()
    triple = [
        {"id": "t_y", "group_id": "g0", "depth": 3, "prompt": "<obs>A.<speech>A?<answer>", "label": "Y"},
        {"id": "t_n", "group_id": "g0", "depth": 3, "prompt": "<obs>A.<speech>~A?<answer>", "label": "N"},
        {"id": "t_u", "group_id": "g0", "depth": 3, "prompt": "<obs>A.<speech>B?<answer>", "label": "<abstain>"},
    ]
    chunks = _sample_proofwriter_contrast_chunks(
        {3: [triple]}, [3], target_count=6, chunk_limit=4, tokenizer=tokenizer, rng=random.Random(0)
    )
    assert len(chunks) == 2
    assert all(len(chunk) == 3 for chunk in chunks)
    assert all(not ex.uses_thought for chunk in chunks for ex in chunk)


def test_unified_train_step_with_empty_chunks_and_stimulus() -> None:
    torch.manual_seed(0)
    tokenizer = ProtectedByteSubwordTokenizer()
    model, _ = _build_scaled_arm(
        "slot_delta_3to1", tokenizer.vocab_size, 64, 4, torch.device("cpu")
    )
    exit_gate = nn.Linear(64, 1)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(exit_gate.parameters()), lr=1e-3
    )

    def make_example(name: str, prompt: str, target: str) -> TokenizedTaskExample:
        prompt_ids = tuple(tokenizer.encode(prompt))
        target_ids = tuple(tokenizer.encode(target))
        return TokenizedTaskExample(name, prompt_ids, target_ids, target_ids, False)

    pw_batch = [
        make_example("p0", "<obs>a<speech>a? <answer>", "Y<EOS>"),
        make_example("p1", "<obs>b<speech>a? <answer>", "<abstain><EOS>"),
    ]
    decision_chunks = [
        [
            (0, "g0", "policy_allow", make_example("d0", "<obs>r=1<speech>ok?<answer>", "Y<EOS>")),
            (1, "g0", "policy_allow", make_example("d1", "<obs>r=0<speech>ok?<answer>", "N<EOS>")),
            (2, "g0", "policy_allow", make_example("d2", "<obs>r=2<speech>ok?<answer>", "N<EOS>")),
        ]
    ]
    empty_chunks = [
        [
            (0, "e0", "empty_shelf_policy", make_example("e0", "<obs>x<speech>y?<answer>", "<abstain><EOS>")),
        ]
    ]
    other = [make_example("o0", "<obs>z<speech>q<answer>", "UNKNOWN<EOS>")]
    stimulus_banks = [torch.randn(3, 16), torch.randn(3, 12)]

    pw_ce, dec_ce, emp_ce, ent_val, mean_pass, geom_val, ctr_val, pw_ans_ce, pw_thk_ce = _train_step(
        model,
        exit_gate,
        optimizer,
        pw_batch,
        decision_chunks,
        empty_chunks,
        other,
        stimulus_banks,
        geometry_weight=0.5,
        contrast_weight=0.5,
        skip_roles_set={"byte_contract"},
        max_passes=4,
        entropy_weight=0.05,
        ponder_cost_weight=0.003,
        decision_weight=1.0,
        empty_weight=0.35,
        other_weight=0.5,
        device=torch.device("cpu"),
        micro_batch_size=4,
        min_length=0,
        use_bf16=False,
        pw_thought_loss_weight=0.2,
        record_split_ce=True,
    )
    assert pw_ce > 0.0 and dec_ce > 0.0 and emp_ce > 0.0
    assert pw_ans_ce > 0.0 and pw_thk_ce == 0.0
    assert ent_val > 0.0 and 1.0 <= mean_pass <= 4.0
    assert geom_val >= 0.0 and ctr_val >= 0.0


def test_split_thought_and_answer_masks_decouples_answer_byte() -> None:
    tokenizer = ProtectedByteSubwordTokenizer()
    direct_prompt = tokenizer.encode("<obs>a<speech>a? <answer>")
    direct_target = tokenizer.encode("Y<EOS>")
    thought_prompt = tokenizer.encode("<obs>a<speech>a? <thought>")
    thought_target = tokenizer.encode("@1:Anne is cold.<answer>Y<EOS>")

    def pack(prompt: list[int], target: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        seq = prompt + target
        tgt = torch.tensor([seq[1:]], dtype=torch.long)
        mask = torch.zeros_like(tgt, dtype=torch.bool)
        mask[0, len(prompt) - 1 :] = True
        return tgt, mask

    direct_tgt, direct_mask = pack(direct_prompt, direct_target)
    d_ans, d_thk = split_thought_and_answer_masks(direct_tgt, direct_mask)
    assert torch.equal(d_ans, direct_mask)
    assert int(d_thk.sum().item()) == 0

    thought_tgt, thought_mask = pack(thought_prompt, thought_target)
    t_ans, t_thk = split_thought_and_answer_masks(thought_tgt, thought_mask)
    assert int(t_ans.sum().item()) == len(direct_target)
    assert int(t_thk.sum().item()) == len(thought_target) - len(direct_target)
    assert torch.equal(t_ans | t_thk, thought_mask)
    assert int((t_ans & t_thk).sum().item()) == 0

    logits = torch.zeros(1, thought_tgt.shape[1], tokenizer.vocab_size)
    logits[0, t_ans[0], thought_tgt[0, t_ans[0]]] = 12.0
    exit_probs = torch.full((1, thought_tgt.shape[1], 4), 0.25)
    loss_zero, ce_zero, _ = compute_ouro_example_loss(
        [logits] * 4, exit_probs, thought_tgt, thought_mask, 0.0, thought_loss_weight=0.0
    )
    loss_with_thought, ce_with_thought, _ = compute_ouro_example_loss(
        [logits] * 4, exit_probs, thought_tgt, thought_mask, 0.0, thought_loss_weight=0.2
    )
    assert float(ce_zero.item()) < 0.01
    assert float(ce_with_thought.item()) > 1.0
    assert float(loss_with_thought.item()) > float(loss_zero.item())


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
    assert build_proofwriter_thought("The mouse is blue.", "True", 1, proofs, thought_style="symbolic") == "@1:match"
    assert build_proofwriter_thought("The mouse visits the rabbit.", "False", 2, proofs, thought_style="symbolic") == "@2:contra"
    assert build_proofwriter_thought("The mouse is round.", "Unknown", 3, proofs, thought_style="symbolic") == "no_proof"


def test_build_verdict_free_forward_thought_contains_no_labels() -> None:
    proofs = (
        "@0: Erin is cold.[(triple1)] "
        "@1: Erin is blue.[(((triple1) -> rule1))] "
        "@1: Gary is red.[(((triple2) -> rule2))] "
        "@2: Gary is young.[(((triple2) -> rule3))]"
    )
    thought = build_verdict_free_forward_thought("Gary is young.", proofs)
    assert thought.startswith("@2:Gary is young.")
    for forbidden in ("match", "contra", "no_proof", "<abstain>", "True", "False", "Unknown"):
        assert forbidden not in thought
    assert build_verdict_free_forward_thought("Gary is young.", "@0: Gary is cold.[(t1)]") == "none"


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
    assert "abstain_recall" in report["passes"][0]
    assert "answerable_acc" in report["passes"][0]
    assert "abstain_auroc" in report["passes"][0]
    assert "d0" in report["by_depth"]
    assert "d3" in report["by_depth"]
    assert len(report["by_depth"]["d3"]["pass_acc"]) == 4
    assert 1.0 <= report["by_depth"]["d3"]["expected_exit_pass"] <= 4.0
