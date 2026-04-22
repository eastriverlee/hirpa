"""Fractal recursive HIRPA: outer processes chunks, inner decodes chars.

Implements `architecture.md` §2.2 fractal structure — the inner level
is the SAME HIRPA instance used at the outer level, applied
recursively to chunk-internal char sequences. One shared core
`BaseHIRPA` handles both scales:

    outer: chunk_input → u_0_outer (long-range state in outer slots)
    inner: u_0_outer → char[0], char[0] → char[1], ..., char[K-2] → char[K-1]

Inner slots reset per chunk (fresh scratch state); outer slots chain
across chunks (the long-range memory array).

Weight sharing is the fractal purity choice — same structural
primitive applied at every scale. If training stability or capacity
needs differ materially between scales, `FractalHIRPA(shared=False)`
will split into two independent `BaseHIRPA` instances.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.torch_hirpa.config import HIRPAConfig
from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.model import BaseHIRPA


class FractalHIRPA(nn.Module):
    """Two-level HIRPA composition for chunk-parallel training."""

    def __init__(self, config: HIRPAConfig, shared: bool = True):
        super().__init__()
        self.config = config
        self.shared = shared
        self.outer = BaseHIRPA(config)
        self.inner = self.outer if shared else BaseHIRPA(config)

    @property
    def slot_count(self) -> int:
        return self.outer.slot_count

    @property
    def slot_dimension(self) -> int:
        return self.outer.slot_dimension

    def forward_chunk(
        self,
        chunk_input_tokens: torch.Tensor,
        chunk_target_tokens: torch.Tensor,
        outer_slots: torch.Tensor,
        embedding: TiedCharacterEmbedding,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One outer step + K inner steps for a single chunk.

        Args:
            chunk_input_tokens: [B, K] — current chunk (input side).
            chunk_target_tokens: [B, K] — next chunk (teacher-forced
                for inner positions 1..K-1 during training).
            outer_slots: [B, N, d] — long-range memory carried across chunks.
            embedding: tied character embedding.

        Returns:
            (new_outer_slots, chunk_logits, p_halt)
              new_outer_slots: [B, N, d]
              chunk_logits:    [B, K, vocab]
              p_halt:          [B] from the outer step
        """
        batch_size = chunk_input_tokens.shape[0]
        chunk_size = chunk_target_tokens.shape[1]

        chunk_input_embeddings = embedding.table[chunk_input_tokens]
        v_0_outer = chunk_input_embeddings.mean(dim=1)

        new_outer_slots, u_0_outer, p_halt, _ = self.outer(v_0_outer, outer_slots)

        inner_slots = torch.zeros(
            batch_size,
            self.inner.slot_count,
            self.inner.slot_dimension,
            device=outer_slots.device,
            dtype=outer_slots.dtype,
        )

        chunk_logits_list: list[torch.Tensor] = []
        for position in range(chunk_size):
            if position == 0:
                v_0_inner = u_0_outer
            else:
                v_0_inner = embedding.table[chunk_target_tokens[:, position - 1]]
            inner_slots, u_0_inner, _, _ = self.inner(v_0_inner, inner_slots)
            chunk_logits_list.append(embedding.decode_logits(u_0_inner))

        chunk_logits = torch.stack(chunk_logits_list, dim=1)
        return new_outer_slots, chunk_logits, p_halt
