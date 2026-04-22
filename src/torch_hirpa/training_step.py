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

from src.torch_hirpa.chunk_decoder import ChunkDecoder
from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.fractal import FractalHIRPA
from src.torch_hirpa.model import BaseHIRPA


def build_optimizer(
    model: BaseHIRPA,
    embedding: TiedCharacterEmbedding,
    learning_rate: float,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    """AdamW with weight decay applied only to matrix parameters.

    RMSNorm scales (`ln_input`, `ln_slot`, `ln_output`), gate/read
    biases, and 1D parameters (`w_halt`, `hebbian_eta_raw_per_slot`,
    `gate_bias_raw`, `read_bias_raw`, f_mod biases) are excluded from
    decay — standard practice for these kinds of scaling params where
    shrinking toward zero would erase the normalization scale.
    """
    decayed_parameters = []
    undecayed_parameters = []
    for name, parameter in list(model.named_parameters()) + [
        (f"embedding.{n}", p) for n, p in embedding.named_parameters()
    ]:
        if parameter.dim() < 2:
            undecayed_parameters.append(parameter)
        else:
            decayed_parameters.append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decayed_parameters, "weight_decay": weight_decay},
            {"params": undecayed_parameters, "weight_decay": 0.0},
        ],
        lr=learning_rate,
    )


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


def autoregressive_training_step(
    model: BaseHIRPA,
    embedding: TiedCharacterEmbedding,
    input_tokens: torch.Tensor,
    target_tokens: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    gradient_clip_global: float = 1.0,
) -> StepResult:
    """Unroll HIRPA as an RNN-like sequence model for next-token prediction.

    Feeds `input_tokens` one at a time through `model.forward`, using each
    slot-state update as a causal state transition. Decodes `u_0` at each
    step into logits and accumulates cross-entropy against the target
    token at that position. Backprop runs through the full unroll (BPTT).

    Args:
        input_tokens: `[B, T]` source tokens (each position conditions the
            prediction at the same position).
        target_tokens: `[B, T]` next-token targets (same shape as input).
        optimizer: optimizer over `model.parameters() + embedding.parameters()`.
        gradient_clip_global: `clip_grad_norm_` threshold before the step.

    Returns:
        StepResult with mean loss across positions, mean halt prob at the
        final step, and pre-clip gradient norm.
    """
    optimizer.zero_grad(set_to_none=True)

    batch_size, sequence_length = input_tokens.shape
    slot_count = model.slot_count
    slot_dimension = model.slot_dimension
    slots = torch.zeros(
        batch_size, slot_count, slot_dimension,
        device=input_tokens.device, dtype=embedding.table.dtype,
    )

    total_loss = torch.zeros((), device=input_tokens.device)
    halt_accumulator = torch.zeros((), device=input_tokens.device)
    for position in range(sequence_length):
        v_0 = embedding.table[input_tokens[:, position]]
        slots, u_0, p_halt, _new_hebbian = model(v_0, slots)
        logits = embedding.decode_logits(u_0)
        total_loss = total_loss + F.cross_entropy(
            logits, target_tokens[:, position]
        )
        halt_accumulator = halt_accumulator + p_halt.mean()
    mean_loss = total_loss / sequence_length
    mean_halt = halt_accumulator / sequence_length

    mean_loss.backward()

    gradient_norm_pre_clip = nn.utils.clip_grad_norm_(
        list(model.parameters()) + list(embedding.parameters()),
        gradient_clip_global,
    )

    optimizer.step()

    return StepResult(
        loss_value=mean_loss.item(),
        halt_mean=mean_halt.item(),
        gradient_norm_pre_clip=gradient_norm_pre_clip.item(),
    )


def fractal_chunk_training_step(
    fractal_model: FractalHIRPA,
    embedding: TiedCharacterEmbedding,
    input_chunks: torch.Tensor,
    target_chunks: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    gradient_clip_global: float = 0.5,
) -> StepResult:
    """Train with outer-chunk + inner-char fractal recursion.

    Outer HIRPA runs `T` forwards over mean-pooled chunks. For each
    chunk, inner HIRPA runs `K` forwards over the chunk's characters
    (teacher-forced from the target chunk). Loss is mean CE across
    all T × K inner predictions. Outer slots chain across chunks;
    inner slots reset per chunk.
    """
    optimizer.zero_grad(set_to_none=True)

    batch_size, chunks_per_window, chunk_size = input_chunks.shape
    outer_slots = torch.zeros(
        batch_size, fractal_model.slot_count, fractal_model.slot_dimension,
        device=input_chunks.device, dtype=embedding.table.dtype,
    )

    total_loss = torch.zeros((), device=input_chunks.device)
    halt_accumulator = torch.zeros((), device=input_chunks.device)
    for chunk_index in range(chunks_per_window):
        input_chunk = input_chunks[:, chunk_index, :]
        target_chunk = target_chunks[:, chunk_index, :]

        outer_slots, chunk_logits, p_halt = fractal_model.forward_chunk(
            input_chunk, target_chunk, outer_slots, embedding
        )
        total_loss = total_loss + F.cross_entropy(
            chunk_logits.reshape(-1, chunk_logits.shape[-1]),
            target_chunk.reshape(-1),
        )
        halt_accumulator = halt_accumulator + p_halt.mean()

    mean_loss = total_loss / chunks_per_window
    mean_halt = halt_accumulator / chunks_per_window

    mean_loss.backward()

    gradient_norm_pre_clip = nn.utils.clip_grad_norm_(
        list(fractal_model.parameters()) + list(embedding.parameters()),
        gradient_clip_global,
    )

    optimizer.step()

    return StepResult(
        loss_value=mean_loss.item(),
        halt_mean=mean_halt.item(),
        gradient_norm_pre_clip=gradient_norm_pre_clip.item(),
    )


def autoregressive_chunk_training_step(
    model: BaseHIRPA,
    embedding: TiedCharacterEmbedding,
    chunk_decoder: ChunkDecoder,
    input_chunks: torch.Tensor,
    target_chunks: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    gradient_clip_global: float = 0.5,
) -> StepResult:
    """Train with K-char chunk output per forward.

    Input and target are both `[B, T, K]`. At each chunk index `t`,
    the K-char input chunk is mean-pooled into `v_0`, the HIRPA
    forward produces `u_0`, and the `ChunkDecoder` predicts the next
    chunk's K characters in parallel. Loss is the mean cross-entropy
    over all T × K target positions.

    This collapses T forwards to cover T × K characters, so effective
    BPTT depth scales with `T` (chunk count) rather than character
    count — the activation-cascade instability that limited the
    per-character Phase 1 loop should be proportionally reduced.
    """
    optimizer.zero_grad(set_to_none=True)

    batch_size, chunks_per_window, chunk_size = input_chunks.shape
    slots = torch.zeros(
        batch_size, model.slot_count, model.slot_dimension,
        device=input_chunks.device, dtype=embedding.table.dtype,
    )

    total_loss = torch.zeros((), device=input_chunks.device)
    halt_accumulator = torch.zeros((), device=input_chunks.device)
    for chunk_index in range(chunks_per_window):
        input_chunk = input_chunks[:, chunk_index, :]
        target_chunk = target_chunks[:, chunk_index, :]

        chunk_embeddings = embedding.table[input_chunk]
        v_0 = chunk_embeddings.mean(dim=1)

        slots, u_0, p_halt, _new_hebbian = model(v_0, slots)
        chunk_logits = chunk_decoder(u_0, embedding.table)
        total_loss = total_loss + F.cross_entropy(
            chunk_logits.reshape(-1, chunk_logits.shape[-1]),
            target_chunk.reshape(-1),
        )
        halt_accumulator = halt_accumulator + p_halt.mean()

    mean_loss = total_loss / chunks_per_window
    mean_halt = halt_accumulator / chunks_per_window

    mean_loss.backward()

    gradient_norm_pre_clip = nn.utils.clip_grad_norm_(
        list(model.parameters())
        + list(embedding.parameters())
        + list(chunk_decoder.parameters()),
        gradient_clip_global,
    )

    optimizer.step()

    return StepResult(
        loss_value=mean_loss.item(),
        halt_mean=mean_halt.item(),
        gradient_norm_pre_clip=gradient_norm_pre_clip.item(),
    )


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
