"""Minimum-viable discriminator for the Phase 2 D-sanity pass.

This is NOT the full `CrossAttentionPairCritic` from `docs/phase2_design.md`
§2.2 — we need a simpler, faster baseline first to answer: "can any
classifier tell real TinyStories from fix3-generated text?"

Architecture: frozen outer HIRPA encoder (Phase 1) + small MLP head.
  1. Mean-pool the text's byte stream through the frozen outer HIRPA
     chunk-by-chunk → final `u_0_outer` [B, d]
  2. Small MLP [d → 128 → 1] produces a real/fake logit
  3. BCE with logits against the ground-truth label

If this simple setup hits >70% eval accuracy in 1000 steps, the
Phase 1 representation carries enough signal to discriminate — which
means the CrossAttentionPairCritic (which conditions on paired
utterances) will work too. If it fails, Phase 2 is not viable with
these weights.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.fractal import FractalHIRPA


class SimpleDiscriminator(nn.Module):
    """Frozen-encoder + MLP head classifier for D-sanity."""

    def __init__(self, slot_dimension: int, hidden_dimension: int = 128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(slot_dimension, hidden_dimension),
            nn.GELU(),
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.GELU(),
            nn.Linear(hidden_dimension, 1),
        )

    def forward(self, pooled_representation: torch.Tensor) -> torch.Tensor:
        """Args:
            pooled_representation: [B, slot_dimension]
        Returns:
            logits: [B] real/fake binary logit
        """
        return self.head(pooled_representation).squeeze(-1)


@torch.no_grad()
def encode_text_through_outer(
    fractal_model: FractalHIRPA,
    embedding: TiedCharacterEmbedding,
    input_tokens: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Run text through the frozen outer HIRPA, chunk-pool, return final u_0.

    Args:
        input_tokens: [B, T] token IDs. T must be a multiple of chunk_size.
    Returns:
        [B, slot_dimension] final u_0 after all chunks consumed.
    """
    batch_size, total_length = input_tokens.shape
    assert total_length % chunk_size == 0, (
        f"input length {total_length} not divisible by chunk_size {chunk_size}"
    )
    chunk_count = total_length // chunk_size
    outer_slots = torch.zeros(
        batch_size,
        fractal_model.slot_count,
        fractal_model.slot_dimension,
        device=input_tokens.device,
        dtype=embedding.table.dtype,
    )
    u_0_final = torch.zeros(
        batch_size, fractal_model.slot_dimension,
        device=input_tokens.device, dtype=embedding.table.dtype,
    )
    for chunk_index in range(chunk_count):
        start = chunk_index * chunk_size
        end = start + chunk_size
        chunk_tokens = input_tokens[:, start:end]
        chunk_embeddings = embedding.table[chunk_tokens]
        v_0 = chunk_embeddings.mean(dim=1)
        outer_slots, u_0_final, _p_halt, _h = fractal_model.outer(
            v_0, outer_slots
        )
    return u_0_final
