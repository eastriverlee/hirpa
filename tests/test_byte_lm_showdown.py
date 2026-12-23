"""Tests for real-corpus non-overlapping byte LM showdown splits and runner."""

from __future__ import annotations

from pathlib import Path

from scripts.run_real_byte_lm_showdown import (
    DOMAINS,
    load_domain_bytes,
    split_domain_bytes,
)


def test_real_corpus_splits_are_strictly_non_overlapping() -> None:
    root = Path(__file__).resolve().parent.parent
    corpus = load_domain_bytes(root)
    gap = 512
    train_splits, eval_splits = split_domain_bytes(corpus, eval_fraction=0.1, gap_bytes=gap)
    for domain in DOMAINS:
        raw = corpus[domain]
        train_data = train_splits[domain]
        eval_data = eval_splits[domain]
        assert len(train_data) > 1000
        assert len(eval_data) > 1000
        assert raw[: len(train_data)] == train_data
        assert raw[len(raw) - len(eval_data) :] == eval_data
        assert len(raw) - len(train_data) - len(eval_data) >= gap
