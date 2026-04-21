"""PyTest tests for TokenizedExample TSV → PyTorch Dataset bridge."""

from __future__ import annotations

import os
import tempfile

import pytest

torch = pytest.importorskip("torch")
from torch.utils.data import DataLoader

from src.torch_hirpa.dataset import (
    TokenizedExampleDataset,
    collate_pad_questions,
    parse_tsv_line,
)


def test_parse_tsv_line_happy_path() -> None:
    row = parse_tsv_line("1,2,3\t42,43\n")
    assert row is not None
    assert row.question_token_ids == [1, 2, 3]
    assert row.answer_token_ids == [42, 43]


def test_parse_tsv_line_skips_comments_and_blanks() -> None:
    assert parse_tsv_line("# header\n") is None
    assert parse_tsv_line("\n") is None
    assert parse_tsv_line("no tab here\n") is None


def _write_example_tsv(path: str) -> None:
    with open(path, "w") as file_handle:
        file_handle.write("# header metadata\n")
        file_handle.write("1,2,3\t42\n")
        file_handle.write("4,5\t43,44\n")
        file_handle.write("\n")
        file_handle.write("6,7,8,9\t45\n")


def test_dataset_loads_expected_example_count() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        tsv_path = os.path.join(temp_dir, "mini.tsv")
        _write_example_tsv(tsv_path)
        dataset = TokenizedExampleDataset(tsv_path)
        assert len(dataset) == 3
        first_item = dataset[0]
        assert first_item["first_answer_token"].item() == 42
        assert first_item["question_tokens"].tolist() == [1, 2, 3]


def test_dataloader_with_padding_collate() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        tsv_path = os.path.join(temp_dir, "mini.tsv")
        _write_example_tsv(tsv_path)
        dataset = TokenizedExampleDataset(tsv_path)
        loader = DataLoader(
            dataset, batch_size=3, shuffle=False,
            collate_fn=collate_pad_questions,
        )
        batch = next(iter(loader))
        # Longest question is [6,7,8,9] (4 tokens), shorter rows padded
        assert batch["question_tokens"].shape == (3, 4)
        assert batch["first_answer_token"].shape == (3,)
        assert batch["first_answer_token"].tolist() == [42, 43, 45]


def test_dataset_integration_with_training_step() -> None:
    """End-to-end: file → DataLoader → HIRPA training_step runs without error."""
    from src.torch_hirpa import BaseHIRPA, HIRPAConfig
    from src.torch_hirpa.embedding import TiedCharacterEmbedding
    from src.torch_hirpa.training_step import training_step

    torch.manual_seed(0)
    config = HIRPAConfig(
        slot_dimension=8, slot_count=4, batch_size=3,
        reference_turn_length=4.0, vocab_size=128,
    )
    model = BaseHIRPA(config)
    embedding = TiedCharacterEmbedding(
        vocab_size=config.vocab_size,
        slot_dimension=config.slot_dimension,
    )
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(embedding.parameters()), lr=1e-2,
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        tsv_path = os.path.join(temp_dir, "mini.tsv")
        _write_example_tsv(tsv_path)
        dataset = TokenizedExampleDataset(tsv_path)
        loader = DataLoader(
            dataset, batch_size=3, shuffle=False,
            collate_fn=collate_pad_questions,
        )

        for batch in loader:
            slots = torch.zeros(
                batch["question_tokens"].shape[0],
                config.slot_count, config.slot_dimension,
            )
            result = training_step(
                model, embedding,
                batch["question_tokens"],
                batch["first_answer_token"],
                slots, optimizer,
            )
            assert result.loss_value > 0.0
            import math
            assert math.isfinite(result.loss_value)
