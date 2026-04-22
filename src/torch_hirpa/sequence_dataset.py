"""Raw-text sequence Dataset for autoregressive training.

Takes a plain-text corpus (one document per line, UTF-8) and produces
fixed-length token windows suitable for next-token-prediction training
via `autoregressive_training_step()`.

Tokenization is byte-level along the ASCII-compatible scheme of
`architecture.md` §3.4: ASCII codepoints (0-127) map to themselves, and
UTF-8 continuation bytes (128-255) pass through as raw byte ids. For
multilingual corpora the proper GraphemeTokenizer promotes above 1024
— but the byte path is sufficient for the English TinyStories bootstrap
and for any ASCII-only Phase 0/1 smoke test.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset


def encode_text_bytes(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def concatenate_corpus(path: str) -> list[int]:
    token_stream: list[int] = []
    with open(path, encoding="utf-8") as file_handle:
        for raw_line in file_handle:
            if raw_line.startswith("#"):
                continue
            line_stripped = raw_line.rstrip("\n").rstrip("\r")
            if not line_stripped:
                continue
            token_stream.extend(encode_text_bytes(line_stripped))
            token_stream.append(ord("\n"))
    return token_stream


class SlidingWindowDataset(Dataset):
    """Fixed-length windows over a concatenated byte-token stream.

    Each example is a `window_length`-long tensor of input tokens plus a
    `window_length`-long tensor of target tokens (shift by 1). The
    training loop runs the model `window_length - 1` times and accumulates
    CE at each position.
    """

    def __init__(self, corpus_path: str, window_length: int, stride: int | None = None):
        if window_length < 2:
            raise ValueError("window_length must be >= 2")
        self.token_stream = concatenate_corpus(corpus_path)
        self.window_length = window_length
        self.stride = stride if stride is not None else window_length
        usable_length = len(self.token_stream) - window_length
        if usable_length < 0:
            self.window_start_positions: list[int] = []
        else:
            self.window_start_positions = list(
                range(0, usable_length + 1, self.stride)
            )

    def __len__(self) -> int:
        return len(self.window_start_positions)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = self.window_start_positions[index]
        window = self.token_stream[start : start + self.window_length]
        tensor = torch.tensor(window, dtype=torch.long)
        return {
            "input_tokens": tensor[:-1],
            "target_tokens": tensor[1:],
        }


def collate_sequences(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    input_stack = torch.stack([item["input_tokens"] for item in batch], dim=0)
    target_stack = torch.stack([item["target_tokens"] for item in batch], dim=0)
    return {"input_tokens": input_stack, "target_tokens": target_stack}


class ChunkedSlidingWindowDataset(Dataset):
    """Windows of `chunks_per_window + 1` consecutive K-char chunks.

    Each sample yields T input chunks and T target chunks where the
    target at chunk index i equals the input at chunk index i+1. The
    outer HIRPA runs T forwards per window (one per chunk), predicting
    the next chunk in parallel at each step — see `ChunkDecoder`.
    """

    def __init__(
        self,
        corpus_path: str,
        chunks_per_window: int,
        chunk_size: int,
        stride: int | None = None,
    ):
        if chunks_per_window < 1 or chunk_size < 1:
            raise ValueError("chunks_per_window and chunk_size must be >= 1")
        self.token_stream = concatenate_corpus(corpus_path)
        self.chunks_per_window = chunks_per_window
        self.chunk_size = chunk_size
        self.window_char_length = (chunks_per_window + 1) * chunk_size
        self.stride = stride if stride is not None else chunk_size
        usable_length = len(self.token_stream) - self.window_char_length
        if usable_length < 0:
            self.window_start_positions: list[int] = []
        else:
            self.window_start_positions = list(
                range(0, usable_length + 1, self.stride)
            )

    def __len__(self) -> int:
        return len(self.window_start_positions)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = self.window_start_positions[index]
        window = self.token_stream[start : start + self.window_char_length]
        tensor = torch.tensor(window, dtype=torch.long)
        chunked = tensor.view(self.chunks_per_window + 1, self.chunk_size)
        return {
            "input_chunks": chunked[:-1],
            "target_chunks": chunked[1:],
        }


def collate_chunk_sequences(
    batch: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    input_stack = torch.stack([item["input_chunks"] for item in batch], dim=0)
    target_stack = torch.stack([item["target_chunks"] for item in batch], dim=0)
    return {"input_chunks": input_stack, "target_chunks": target_stack}
