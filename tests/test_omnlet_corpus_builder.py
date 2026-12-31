"""Tests for OmnletEngine-to-HIRPA epistemic and anti-memorization corpus builder."""

from __future__ import annotations

import random

from scripts.build_omnlet_hirpa_corpus import (
    _build_rows_from_parallel,
    _replace_english_entity,
    _replace_korean_entity,
)
from src.torch_hirpa.cognitive_core.frontend import ProtectedByteSubwordTokenizer
from src.torch_hirpa.cognitive_core.masked_corpus import (
    TRAIN_ENTITY_POOLS,
    encode_with_first_mention_entity_mask,
)


def test_korean_and_english_entity_replacement_preserves_agreement() -> None:
    rng = random.Random(13)
    mutated_open, term_open = _replace_korean_entity(
        "고양이가 우유를 마신다.",
        ["고양이"],
        TRAIN_ENTITY_POOLS["term_ko"],
        rng,
    ) or ("", "")
    assert mutated_open.endswith("가 우유를 마신다.")
    assert (ord(term_open[-1]) - 0xAC00) % 28 == 0

    mutated_closed, term_closed = _replace_korean_entity(
        "가방이 책상 위에 있다.",
        ["가방"],
        TRAIN_ENTITY_POOLS["term_ko"],
        rng,
    ) or ("", "")
    assert mutated_closed.endswith("이 책상 위에 있다.")
    assert (ord(term_closed[-1]) - 0xAC00) % 28 != 0

    mutated_vowel, term_vowel = _replace_english_entity(
        "An apple sits on the table.",
        ["apple"],
        TRAIN_ENTITY_POOLS["term_en"],
        rng,
    ) or ("", "")
    assert mutated_vowel.startswith("An ")
    assert term_vowel[0].lower() in "aeiou"


def test_build_rows_produces_clean_epistemic_and_masked_samples() -> None:
    records = [
        {
            "ko": "나는 사과를 먹는다.",
            "en": "I eat an apple.",
            "neg_ko": "나는 사과를 안 먹는다.",
            "neg_en": "I do not eat an apple.",
            "q_ko": "나는 사과를 먹나요?",
            "q_en": "Do I eat an apple?",
            "kind": "simple",
            "entities_ko": ["사과"],
            "entities_en": ["apple"],
        },
        {
            "ko": "비가 오면 집에 간다.",
            "en": "If it rains, I go home.",
            "neg_ko": "비가 오면 집에 안 간다.",
            "neg_en": "If it rains, I do not go home.",
            "sub_ko": "비가 온다.",
            "sub_en": "It rains.",
            "main_ko": "집에 간다.",
            "main_en": "I go home.",
            "kind": "condition",
            "entities_ko": ["비", "집"],
            "entities_en": ["rain", "home"],
        },
    ]
    epistemic_rows, ambient_rows = _build_rows_from_parallel(records, random.Random(7), split="train")
    assert len(ambient_rows) == 4
    families = {row["family"] for row in epistemic_rows}
    assert "polarity_verify" in families
    assert "conditional_grounded" in families
    assert "conditional_missing_premise" in families
    assert "1t_unknown_word" in families

    tokenizer = ProtectedByteSubwordTokenizer()
    for row in epistemic_rows:
        assert ".?" not in row["text"]
        assert ".)" not in row["text"]
        tokens, weights = encode_with_first_mention_entity_mask(
            row["text"], row["mask_entities"], tokenizer, first_mention_weight=0.0
        )
        assert tokens == tokenizer.encode(row["text"])
        assert len(tokens) == len(weights)
