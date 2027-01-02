"""Elastic latent recurrence: zero-init loop conditioning, adaptive-delta update, and depth distillation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core.layers import RMSNorm


def _sinusoidal_scalar_embedding(
    value: float,
    dimension: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    half = dimension // 2
    frequencies = torch.exp(
        torch.arange(half, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / max(1, half - 1))
    )
    angles = float(value) * frequencies
    embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if embedding.numel() < dimension:
        embedding = F.pad(embedding, (0, dimension - embedding.numel()))
    return embedding.to(dtype=dtype)


class ElasticLoopAdapter(nn.Module):
    def __init__(
        self,
        model_dimension: int,
        base_loop_count: int = 2,
        max_loops: int = 4,
        conditioning_dimension: int = 64,
        rms_norm_epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        self.model_dimension = int(model_dimension)
        self.base_loop_count = max(1, int(base_loop_count))
        self.max_loops = max(self.base_loop_count, int(max_loops))
        self.conditioning_dimension = int(conditioning_dimension)
        self.scalar_embedding_dimension = max(8, self.conditioning_dimension // 2)

        self.entry_norm = RMSNorm(self.model_dimension, epsilon=rms_norm_epsilon)
        self.conditioner = nn.Sequential(
            nn.Linear(self.scalar_embedding_dimension * 2, self.conditioning_dimension),
            nn.SiLU(),
            nn.Linear(self.conditioning_dimension, self.conditioning_dimension),
        )
        self.entry_scale = nn.Linear(self.conditioning_dimension, self.model_dimension)
        self.entry_shift = nn.Linear(self.conditioning_dimension, self.model_dimension)
        self.input_reinjection = nn.Linear(self.conditioning_dimension, self.model_dimension)
        self.exit_scale = nn.Linear(self.conditioning_dimension, self.model_dimension)

        self.delta_gate_proj = nn.Linear(self.model_dimension, self.model_dimension)
        self.delta_base_rate = nn.Parameter(torch.zeros(self.model_dimension))
        self._zero_initialize_modulation_heads()

    def _zero_initialize_modulation_heads(self) -> None:
        for head in (
            self.entry_scale,
            self.entry_shift,
            self.input_reinjection,
            self.exit_scale,
            self.delta_gate_proj,
        ):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def loop_conditioning(
        self,
        pass_index: int,
        loop_count: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        progress = float(pass_index + 1) / float(max(1, loop_count))
        budget = float(loop_count) / float(max(1, self.max_loops))
        progress_embedding = _sinusoidal_scalar_embedding(
            progress, self.scalar_embedding_dimension, device, dtype
        )
        budget_embedding = _sinusoidal_scalar_embedding(
            budget, self.scalar_embedding_dimension, device, dtype
        )
        return self.conditioner(torch.cat([progress_embedding, budget_embedding], dim=-1))

    def prepare_entry(
        self,
        state: torch.Tensor,
        initial_hidden: torch.Tensor,
        pass_index: int,
        loop_count: int,
    ) -> torch.Tensor:
        if pass_index == 0:
            return state
        conditioning = self.loop_conditioning(pass_index, loop_count, state.device, state.dtype)
        scale = self.entry_scale(conditioning).view(1, 1, -1)
        shift = self.entry_shift(conditioning).view(1, 1, -1)
        reinjection = self.input_reinjection(conditioning).view(1, 1, -1)
        return state + scale * self.entry_norm(state) + shift + reinjection * initial_hidden

    def apply_delta(
        self,
        previous_state: torch.Tensor,
        block_output: torch.Tensor,
        entry_state: torch.Tensor,
        pass_index: int,
        loop_count: int,
    ) -> torch.Tensor:
        conditioning = self.loop_conditioning(
            pass_index, loop_count, previous_state.device, previous_state.dtype
        )
        adaptive_gate = torch.sigmoid(self.delta_gate_proj(entry_state)) * F.softplus(
            self.delta_base_rate
        ).view(1, 1, -1)
        exit_factor = self.exit_scale(conditioning).view(1, 1, -1)
        if pass_index < self.base_loop_count:
            step = 1.0 - exit_factor * adaptive_gate
        else:
            step = exit_factor * adaptive_gate
        return previous_state + step * (block_output - previous_state)


def detect_elastic_loop(state_dict: dict[str, torch.Tensor]) -> bool:
    return any(key.startswith("elastic_loop.") for key in state_dict)


def compute_depth_distillation_loss(
    model: nn.Module,
    token_ids: torch.Tensor,
    student_loops: int = 1,
    teacher_loops: int = 2,
    teacher_model: nn.Module | None = None,
    loss_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    if teacher_loops <= student_loops:
        raise ValueError(
            f"teacher_loops ({teacher_loops}) must exceed student_loops ({student_loops})"
        )
    inputs = token_ids[:, :-1]
    targets = token_ids[:, 1:]

    student_logits = model(inputs, loop_count=student_loops).float()
    student_log_probabilities = F.log_softmax(student_logits, dim=-1)
    student_target_log_probability = student_log_probabilities.gather(
        -1, targets.unsqueeze(-1)
    ).squeeze(-1)

    teacher_source = teacher_model if teacher_model is not None else model
    with torch.no_grad():
        teacher_logits = teacher_source(inputs, loop_count=teacher_loops).float()
        teacher_log_probabilities = F.log_softmax(teacher_logits, dim=-1)
        teacher_target_log_probability = teacher_log_probabilities.gather(
            -1, targets.unsqueeze(-1)
        ).squeeze(-1)
        advantage = (teacher_target_log_probability - student_target_log_probability).detach()
        token_kl = F.kl_div(
            student_log_probabilities.detach(),
            teacher_log_probabilities.exp(),
            reduction="none",
        ).sum(dim=-1)

    per_token_loss = -(advantage * student_target_log_probability)
    if loss_weights is not None:
        weights = loss_weights[:, 1:].float()
        denominator = weights.sum().clamp_min(1.0)
        loss = (per_token_loss * weights).sum() / denominator
        mean_kl = float((token_kl * weights).sum().item() / denominator.item())
        mean_advantage = float((advantage * weights).sum().item() / denominator.item())
    else:
        loss = per_token_loss.mean()
        mean_kl = float(token_kl.mean().item())
        mean_advantage = float(advantage.mean().item())

    return loss, {
        "depth_distill_loss": float(loss.item()),
        "depth_distill_kl": mean_kl,
        "depth_distill_advantage": mean_advantage,
    }
