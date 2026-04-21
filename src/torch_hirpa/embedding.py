"""Tied-embedding text encoder and decoder for the PyTorch HIRPA.

Mirrors `src/model/signals/text.py` semantics: one embedding table per
vocab, shared by encoder (lookup) and decoder (argmax over dot-product
with `u_0`). Non-ASCII graphemes register through a
`GraphemeTokenizer` (a pure-Python reimplementation of the Mojo one so
training-time data paths don't depend on Mojo at runtime).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TiedCharacterEmbedding(nn.Module):
    """Embedding table shared between encoder and tied decoder.

    Forward (encode): `token_ids → [B, d]` mean-pooled if multiple ids.
    `decode_logits(u_0) → [B, vocab_size]` gives tied dot-product logits
    a caller hands into cross-entropy loss.
    """

    def __init__(self, vocab_size: int, slot_dimension: int, initialization_scale: float = 0.02):
        super().__init__()
        self.vocab_size = vocab_size
        self.slot_dimension = slot_dimension
        self.table = nn.Parameter(
            torch.empty(vocab_size, slot_dimension).uniform_(
                -initialization_scale, initialization_scale
            )
        )

    def encode_mean_pool(self, token_ids: torch.Tensor) -> torch.Tensor:
        """`token_ids` of shape `[B, T]` → `[B, d]`."""
        embeddings = self.table[token_ids]  # [B, T, d]
        return embeddings.mean(dim=1)

    def encode_sequence(self, token_ids: torch.Tensor) -> torch.Tensor:
        """`token_ids` of shape `[B, T]` → per-token embeddings `[B, T, d]`."""
        return self.table[token_ids]

    def decode_logits(self, u_0: torch.Tensor) -> torch.Tensor:
        """`u_0` of shape `[B, d]` → `[B, vocab_size]` tied-embedding logits."""
        return u_0 @ self.table.T
