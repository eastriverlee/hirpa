"""Parallel K-character chunk decoder.

One HIRPA forward produces a single `u_0` vector which this module
decodes into K characters in parallel — broadcasting `u_0` across K
learned position offsets and reusing the tied character embedding
table for the per-position projection. Net effect: each outer step
predicts a K-character chunk, giving K× denser supervision per
forward and K× fewer forwards per sentence (less BPTT depth).

At inference, callers can run all K predictions and truncate to the
confident prefix (confidence threshold on the per-position softmax
max-probability) to realize the "sometimes one token, sometimes
many" behaviour from the user's design note.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ChunkDecoder(nn.Module):
    """`u_0` of shape [B, d] → logits of shape [B, K, vocab].

    Parameters are just `chunk_size × slot_dimension` position offsets;
    the vocab projection is tied to `embedding_table` passed at call
    time, so this module adds no vocab-sized weights of its own.
    """

    def __init__(
        self,
        slot_dimension: int,
        chunk_size: int,
        initialization_scale: float = 0.05,
    ) -> None:
        super().__init__()
        self.slot_dimension = slot_dimension
        self.chunk_size = chunk_size
        self.position_offsets = nn.Parameter(
            torch.empty(chunk_size, slot_dimension).uniform_(
                -initialization_scale, initialization_scale
            )
        )

    def forward(
        self, u_0: torch.Tensor, embedding_table: torch.Tensor
    ) -> torch.Tensor:
        per_position = u_0.unsqueeze(1) + self.position_offsets.unsqueeze(0)
        return per_position @ embedding_table.T
