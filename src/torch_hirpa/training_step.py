"""Single forward + loss + backward + optimizer step for PyTorch HIRPA.

This is the minimum training primitive — one call advances the model by
one gradient step on a single (input_tokens, target_token) batch.
Higher-level training loops (`train_phase0.py`) compose this with data
loading, scheduling, and checkpointing.

Training signal: cross-entropy between the tied-embedding logits of the
model's `u_0` output and the target token id. This is the standard
next-token prediction objective for char-level models — works for both
Phase 0 autoencoder (target = echo input) and Phase 1 MLE (target =
next token in sequence).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.model import BaseHIRPA


@dataclass
class StepResult:
    loss_value: float
    halt_mean: float
    gradient_norm_pre_clip: float


def cosine_with_warmup_factor(
    current_step: int, warmup_steps: int, total_steps: int
) -> float:
    """Multiplicative factor applied to the peak learning rate.

    - Linear warmup from 0 → 1 over `warmup_steps`.
    - Cosine decay from 1 → 0 over the remaining `total_steps - warmup_steps`.
    """
    if warmup_steps > 0 and current_step < warmup_steps:
        return float(current_step) / float(max(1, warmup_steps))
    decay_length = max(1, total_steps - warmup_steps)
    decay_progress = float(current_step - warmup_steps) / float(decay_length)
    decay_progress = min(max(decay_progress, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * decay_progress))


def training_step(
    model: BaseHIRPA,
    embedding: TiedCharacterEmbedding,
    input_token_ids: torch.Tensor,
    target_token_ids: torch.Tensor,
    slots: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    gradient_clip_global: float = 1.0,
) -> StepResult:
    """Run one HIRPA training step.

    Args:
        model: `BaseHIRPA` module.
        embedding: tied character embedding (encoder + decoder).
        input_token_ids: `[B, T]` source tokens to embed into `v_0`.
        target_token_ids: `[B]` target token ids for the CE loss.
        slots: `[B, N, d]` initial slot state (zeros for fresh turns).
        optimizer: PyTorch optimizer over `model.parameters() +
            embedding.parameters()`.
        gradient_clip_global: clip `nn.utils.clip_grad_norm_` threshold.

    Returns:
        `StepResult` with scalar diagnostics.
    """
    optimizer.zero_grad(set_to_none=True)

    v_0 = embedding.encode_mean_pool(input_token_ids)
    _new_slots, u_0, p_halt, _new_hebbian = model(v_0, slots)
    logits = embedding.decode_logits(u_0)
    loss = F.cross_entropy(logits, target_token_ids)
    loss.backward()

    # Measure gradient norm before clipping
    gradient_norm_pre_clip = nn.utils.clip_grad_norm_(
        list(model.parameters()) + list(embedding.parameters()),
        gradient_clip_global,
    )

    optimizer.step()

    return StepResult(
        loss_value=loss.item(),
        halt_mean=p_halt.mean().item(),
        gradient_norm_pre_clip=gradient_norm_pre_clip.item(),
    )
