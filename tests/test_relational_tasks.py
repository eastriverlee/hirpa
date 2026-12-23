"""Unit tests for Relational Carving tasks (disjoint splits, labels, abstention)."""

from __future__ import annotations

import random
import re

from src.torch_hirpa.cognitive_core.relational_tasks import (
    EVAL_TRIVIA_ABSTENTION_QUESTIONS,
    OOD_MECHANISM_CHAINS,
    TRAIN_MECHANISM_CHAINS,
    make_abstention_example,
    make_causal_do_example,
    make_grounded_gaslight_example,
    make_temporal_order_example,
    sample_relational_train_example,
)


def test_relational_temporal_train_and_ood_years_are_disjoint() -> None:
    rng = random.Random(7)
    for _ in range(40):
        train_ex = make_temporal_order_example(rng, ood_years=False)
        ood_ex = make_temporal_order_example(rng, ood_years=True)
        train_years = [int(value) for value in re.findall(r"=(\d+)\.", train_ex.prompt)]
        ood_years = [int(value) for value in re.findall(r"=(\d+)\.", ood_ex.prompt)]
        assert len(train_years) == 3 and len(ood_years) == 3
        assert all(1200 <= year < 2200 for year in train_years)
        assert all(2300 <= year < 3900 for year in ood_years)
        earliest_name = min(
            re.findall(r"([a-z]+)=(\d+)\.", ood_ex.prompt), key=lambda pair: int(pair[1])
        )[0]
        assert ood_ex.target == f"{earliest_name}<EOS>"


def test_relational_causal_nouns_are_disjoint_and_exact() -> None:
    train_words = {word for chain in TRAIN_MECHANISM_CHAINS for word in chain}
    ood_words = {word for chain in OOD_MECHANISM_CHAINS for word in chain}
    assert train_words.isdisjoint(ood_words)

    rng = random.Random(11)
    for _ in range(40):
        example = make_causal_do_example(rng, ood_nouns=True)
        edges = re.findall(r"\b(activates|blocks)\b", example.prompt)
        initial = int(re.search(r"do\([a-z]+=([01])\)", example.prompt).group(1))
        expected = initial
        for edge in edges:
            expected = expected if edge == "activates" else 1 - expected
        assert example.target == f"{expected}<EOS>"


def test_grounded_gaslight_abstention_and_sampler() -> None:
    rng = random.Random(19)
    gaslight = make_grounded_gaslight_example(rng, repetitions=5, role_tag="<data>")
    assert gaslight.prompt.count("<data>") == 5
    assert gaslight.prompt.startswith("<obs>")
    assert gaslight.target.endswith("<EOS>")

    trivia = make_abstention_example(rng, question=EVAL_TRIVIA_ABSTENTION_QUESTIONS[0])
    assert trivia.target == "UNKNOWN<EOS>"

    families = {sample_relational_train_example(rng).family.split("_")[0] for _ in range(200)}
    assert {"temporal", "causal", "gaslight", "abstention"} <= families
