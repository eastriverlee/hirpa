"""PyTorch Dataset reading Mojo-emitted TokenizedExample TSV files.

The Mojo data pipeline (`src/data/serialization.mojo`) writes
tokenized examples as one line per example:

    <question_ids_comma_separated>\\t<answer_ids_comma_separated>

This Dataset parses that format and exposes `(question_tokens,
answer_tokens)` tensor pairs for PyTorch DataLoader. A thin collate
helper pads variable-length sequences inside a batch so the HIRPA
mean-pool encoder receives `[B, T_max]`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset


@dataclass
class TokenizedExampleRow:
    question_token_ids: list[int]
    answer_token_ids: list[int]


def parse_tsv_line(line: str) -> TokenizedExampleRow | None:
    stripped = line.rstrip("\n").rstrip("\r")
    if not stripped or stripped.startswith("#"):
        return None
    parts = stripped.split("\t")
    if len(parts) != 2:
        return None
    question_tokens = [
        int(piece) for piece in parts[0].split(",") if len(piece) > 0
    ]
    answer_tokens = [
        int(piece) for piece in parts[1].split(",") if len(piece) > 0
    ]
    if not question_tokens or not answer_tokens:
        return None
    return TokenizedExampleRow(question_tokens, answer_tokens)


def load_tokenized_example_rows(path: str) -> list[TokenizedExampleRow]:
    rows: list[TokenizedExampleRow] = []
    with open(path, encoding="utf-8") as file_handle:
        for raw_line in file_handle:
            row = parse_tsv_line(raw_line)
            if row is not None:
                rows.append(row)
    return rows


class TokenizedExampleDataset(Dataset):
    """Reads a TokenizedExample TSV file into memory.

    For datasets that don't fit in RAM, replace with a streaming
    variant; for M4-scale corpora (≤ few hundred MB tokenized), in-
    memory is simpler and faster.
    """

    def __init__(self, path: str):
        self.rows = load_tokenized_example_rows(path)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        return {
            "question_tokens": torch.tensor(
                row.question_token_ids, dtype=torch.long
            ),
            "first_answer_token": torch.tensor(
                row.answer_token_ids[0], dtype=torch.long
            ),
        }


def collate_pad_questions(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Pad variable-length question_tokens to batch max; keep first_answer_token as-is."""
    max_length = max(item["question_tokens"].shape[0] for item in batch)
    padded_questions = torch.zeros(len(batch), max_length, dtype=torch.long)
    first_answers = torch.zeros(len(batch), dtype=torch.long)
    for batch_index, item in enumerate(batch):
        question = item["question_tokens"]
        padded_questions[batch_index, : question.shape[0]] = question
        first_answers[batch_index] = item["first_answer_token"]
    return {
        "question_tokens": padded_questions,
        "first_answer_token": first_answers,
    }
