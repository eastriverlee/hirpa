"""Unit tests for Stage 3 contrast-group decision batching."""

from __future__ import annotations

import random
from pathlib import Path

import torch

from scripts.run_decision_stage3 import (
    _build_cms_optimizer,
    _decision_item_to_example,
    _load_decision_groups,
    _sample_decision_batch,
    capture_slow_core_anchor,
    compute_synaptic_anchor_loss,
)
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)


def test_decision_item_direct_and_thought_formats() -> None:
    tokenizer = ProtectedByteSubwordTokenizer()
    item = {
        "id": "pol_0_0",
        "group_id": "pol_0",
        "role": "policy_allow",
        "prompt": "<obs>a=1<speech>allow?<answer>",
        "thought": "a=1 -> Y",
        "label": "Y",
    }
    direct = _decision_item_to_example(item, tokenizer, use_thought=False)
    assert direct.prompt_ids[-1] == RoleTokenIDs.ANSWER
    assert tokenizer.decode(list(direct.target_ids)) == "Y<EOS>"

    thought = _decision_item_to_example(item, tokenizer, use_thought=True)
    assert thought.prompt_ids[-1] == RoleTokenIDs.THOUGHT
    assert tokenizer.decode(list(thought.target_ids)) == "a=1 -> Y<answer>Y<EOS>"


def test_sample_decision_batch_respects_contrast_groups() -> None:
    train_path = Path("data/decision/train.jsonl")
    assert train_path.exists()
    tokenizer = ProtectedByteSubwordTokenizer()
    _all_groups, by_role = _load_decision_groups(train_path)
    roles = sorted(by_role.keys())
    rng = random.Random(42)
    batch = _sample_decision_batch(by_role, roles, 16, 0.25, tokenizer, rng)
    assert len(batch) == 16
    group_prefixes = {example.family.rsplit("_", 1)[0] for example in batch}
    assert len(group_prefixes) <= 6


def test_cms_slow_core_anchor_and_lr_groups() -> None:
    class TinyCore(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trust_logits = torch.nn.Parameter(torch.zeros(2, 1))
            self.blocks = torch.nn.ModuleList(
                [torch.nn.Linear(4, 4) for _ in range(6)]
            )

    model = TinyCore()
    anchor = capture_slow_core_anchor(model)
    assert "trust_logits" in anchor
    assert "blocks.0.weight" in anchor
    assert "blocks.5.weight" not in anchor
    assert float(compute_synaptic_anchor_loss(model, anchor).item()) == 0.0
    with torch.no_grad():
        model.blocks[0].weight.add_(1.0)
    assert float(compute_synaptic_anchor_loss(model, anchor).item()) > 0.0

    optimizer, multipliers = _build_cms_optimizer(model, "zero_trust", 1e-3, 0.1)
    assert len(optimizer.param_groups) == 3
    assert multipliers == [1.0, 0.1, 0.1]
