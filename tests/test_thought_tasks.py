"""Unit tests for deterministic <thought> scratchpads and frozen OOD splits."""

from __future__ import annotations

import random

from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.relational_tasks import OOD_MECHANISM_CHAINS
from src.torch_hirpa.cognitive_core.thought_tasks import (
    make_bitfield_thought_example,
    make_causal_thought_example,
    make_checksum_xor_thought_example,
    make_endian_thought_example,
    make_temporal_thought_example,
    sample_rc_thought_train_example,
)


def _split_answer(ids: tuple[int, ...]) -> tuple[int, ...]:
    index = ids.index(RoleTokenIDs.ANSWER)
    return ids[index + 1 : -1]


def test_thought_byte_scratchpads_match_exact_targets() -> None:
    tokenizer = ProtectedByteSubwordTokenizer()
    rng = random.Random(101)
    for _ in range(50):
        for maker in (
            make_bitfield_thought_example,
            make_checksum_xor_thought_example,
            make_endian_thought_example,
        ):
            example = maker(rng, tokenizer)
            assert example.prompt_ids[-1] == RoleTokenIDs.THOUGHT
            assert example.target_ids[-1] == RoleTokenIDs.EOS
            assert _split_answer(example.target_ids) == example.expected_answer_ids


def test_causal_open_nouns_exclude_ood_mechanisms() -> None:
    tokenizer = ProtectedByteSubwordTokenizer()
    ood_words = {word for chain in OOD_MECHANISM_CHAINS for word in chain}
    rng = random.Random(202)
    for _ in range(100):
        example = make_causal_thought_example(rng, tokenizer, ood_nouns=False)
        text = tokenizer.decode(list(example.prompt_ids))
        for word in ood_words:
            assert f" {word} " not in text
            assert f"<{word}" not in text
        assert _split_answer(example.target_ids) == example.expected_answer_ids


def test_temporal_and_unified_sampler() -> None:
    tokenizer = ProtectedByteSubwordTokenizer()
    rng = random.Random(303)
    for _ in range(50):
        example = make_temporal_thought_example(rng, tokenizer, ood_years=True)
        assert _split_answer(example.target_ids) == example.expected_answer_ids
    families = {sample_rc_thought_train_example(rng, tokenizer).family.split("_")[0] for _ in range(300)}
    assert {"temporal", "causal", "bitfield", "checksum", "endian", "gaslight", "abstention"} <= families
