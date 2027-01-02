"""Split Muon (2D hidden projections) + AdamW (gates, trust, decay, embeddings) optimizer."""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn

EXCLUDED_MUON_SUBSTRINGS: tuple[str, ...] = (
    "embedding",
    "lm_head",
    "trust_logits",
    "write_gate_logits",
    "trust_alpha_logit",
    "decay_step_raw",
    "a_log",
    "a_proj",
    "b_proj",
    "conv",
    "norm",
    "exit_gate",
    "bias",
    "visual_cortex",
)


def is_muon_parameter(name: str, parameter: torch.Tensor) -> bool:
    if parameter.ndim != 2:
        return False
    lowered = name.lower()
    if any(token in lowered for token in EXCLUDED_MUON_SUBSTRINGS):
        return False
    return min(parameter.shape) >= 16


def newton_schulz_orthogonalize(gradient_matrix: torch.Tensor, steps: int = 5) -> torch.Tensor:
    transposed = gradient_matrix.shape[0] > gradient_matrix.shape[1]
    matrix = gradient_matrix.T if transposed else gradient_matrix
    use_bf16 = matrix.is_cuda and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if matrix.is_cuda else torch.float32)
    matrix_work = matrix.float()
    norm = matrix_work.norm().clamp_min(1e-7)
    matrix_work = (matrix_work / norm).to(compute_dtype)
    for _ in range(steps):
        gram = matrix_work @ matrix_work.T
        polynomial = -4.7750 * gram + 2.0315 * (gram @ gram)
        matrix_work = 3.4445 * matrix_work + polynomial @ matrix_work
    result = matrix_work.T if transposed else matrix_work
    return result.to(gradient_matrix.dtype)


class SplitMuonAdamW(torch.optim.Optimizer):
    """Applies Newton-Schulz Muon strictly to hidden 2D projections and AdamW to all other params."""

    def __init__(
        self,
        named_parameters: Iterable[tuple[str, nn.Parameter]],
        muon_learning_rate: float = 0.02,
        adamw_learning_rate: float = 3e-4,
        weight_decay: float = 0.01,
        muon_momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        epsilon: float = 1e-8,
        newton_schulz_steps: int = 5,
    ):
        muon_params: list[nn.Parameter] = []
        adamw_decay_params: list[nn.Parameter] = []
        adamw_no_decay_params: list[nn.Parameter] = []
        self.muon_names: list[str] = []
        self.adamw_names: list[str] = []

        for name, parameter in named_parameters:
            if not parameter.requires_grad:
                continue
            if is_muon_parameter(name, parameter):
                muon_params.append(parameter)
                self.muon_names.append(name)
            else:
                self.adamw_names.append(name)
                if parameter.ndim >= 2 and "embedding" not in name.lower():
                    adamw_decay_params.append(parameter)
                else:
                    adamw_no_decay_params.append(parameter)

        param_groups = [
            {
                "params": muon_params,
                "lr": muon_learning_rate,
                "weight_decay": weight_decay,
                "is_muon": True,
                "momentum": muon_momentum,
                "newton_schulz_steps": newton_schulz_steps,
            },
            {
                "params": adamw_decay_params,
                "lr": adamw_learning_rate,
                "weight_decay": weight_decay,
                "is_muon": False,
                "betas": betas,
                "eps": epsilon,
            },
            {
                "params": adamw_no_decay_params,
                "lr": adamw_learning_rate,
                "weight_decay": 0.0,
                "is_muon": False,
                "betas": betas,
                "eps": epsilon,
            },
        ]
        super().__init__(param_groups, defaults={})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            learning_rate = float(group["lr"])
            weight_decay = float(group["weight_decay"])
            if group["is_muon"]:
                momentum = float(group["momentum"])
                ns_steps = int(group["newton_schulz_steps"])
                for parameter in group["params"]:
                    if parameter.grad is None:
                        continue
                    gradient = parameter.grad
                    state = self.state[parameter]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(parameter)
                    buffer = state["momentum_buffer"]
                    buffer.mul_(momentum).add_(gradient)
                    nesterov = gradient.add(buffer, alpha=momentum)
                    orthogonal = newton_schulz_orthogonalize(nesterov, steps=ns_steps)
                    aspect_scale = math.sqrt(
                        max(1.0, float(parameter.shape[0]) / float(max(1, parameter.shape[1])))
                    )
                    if weight_decay > 0.0:
                        parameter.mul_(1.0 - learning_rate * weight_decay)
                    parameter.add_(orthogonal, alpha=-learning_rate * aspect_scale)
            else:
                beta1, beta2 = group["betas"]
                epsilon = float(group["eps"])
                for parameter in group["params"]:
                    if parameter.grad is None:
                        continue
                    gradient = parameter.grad
                    state = self.state[parameter]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(parameter)
                        state["exp_avg_sq"] = torch.zeros_like(parameter)
                    state["step"] += 1
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(gradient, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(gradient, gradient, value=1.0 - beta2)
                    bias_correction_1 = 1.0 - beta1 ** state["step"]
                    bias_correction_2 = 1.0 - beta2 ** state["step"]
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction_2)).add_(epsilon)
                    if weight_decay > 0.0:
                        parameter.mul_(1.0 - learning_rate * weight_decay)
                    parameter.addcdiv_(exp_avg, denom, value=-learning_rate / bias_correction_1)
        return loss


def compute_wsd_scale(
    step_index: int,
    total_steps: int,
    min_scale: float = 0.1,
    warmup_fraction: float = 0.05,
    decay_fraction: float = 0.15,
) -> float:
    warmup_steps = max(1, int(total_steps * warmup_fraction))
    decay_steps = max(1, int(total_steps * decay_fraction))
    stable_end = max(warmup_steps, total_steps - decay_steps)
    if step_index < warmup_steps:
        return float(step_index + 1) / float(warmup_steps)
    if step_index < stable_end:
        return 1.0
    progress = min(1.0, max(0.0, float(step_index - stable_end) / float(decay_steps)))
    return 1.0 + (min_scale - 1.0) * progress
