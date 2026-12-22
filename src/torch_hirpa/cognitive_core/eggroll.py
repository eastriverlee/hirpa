"""EGGROLL-lite low-rank Evolution Strategies post-trainer.

Implements `ideas/eggroll-low-rank-es.md` (arXiv:2511.16652):
    E = (1 / sqrt(r)) * A @ B^T
with antithetic (+epsilon / -epsilon) pairs over non-embedding matrices only.
Optimizes non-differentiable cognitive-core rewards (long-range nonce memory,
Q1 override, Q3 abstention) anchored by `-CE_eval` to prevent reward hacking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

EXCLUDED_NAME_SUBSTRINGS: tuple[str, ...] = ("embedding", "lm_head", "byte_embedding")


@dataclass
class EggrollConfig:
    rank: int = 1
    population_pairs: int = 4
    sigma: float = 0.005
    learning_rate: float = 0.01
    seed: int = 0


@dataclass
class EggrollStepMetrics:
    base_fitness: float
    mean_pair_fitness: float
    max_fitness: float
    min_fitness: float
    perturbed_tensor_count: int


def eligible_matrix_parameters(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """Select 2D non-embedding matrices for safe low-rank ES perturbation."""
    selected: list[tuple[str, nn.Parameter]] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or parameter.ndim != 2:
            continue
        if any(token in name for token in EXCLUDED_NAME_SUBSTRINGS):
            continue
        selected.append((name, parameter))
    return selected


def _sample_low_rank_noise(
    shape: tuple[int, int],
    rank: int,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    rows, cols = shape
    factor_a = torch.randn(rows, rank, generator=generator, device=device, dtype=dtype)
    factor_b = torch.randn(cols, rank, generator=generator, device=device, dtype=dtype)
    return (factor_a @ factor_b.T) / math.sqrt(float(rank))


def eggroll_es_step(
    model: nn.Module,
    evaluate_fitness: Callable[[nn.Module], float],
    config: EggrollConfig,
) -> EggrollStepMetrics:
    """Run one antithetic rank-r ES update in place with zero autograd memory."""
    targets = eligible_matrix_parameters(model)
    if not targets:
        raise ValueError("No eligible 2D non-embedding matrices found for EGGROLL-lite.")

    device = targets[0][1].device
    dtype = targets[0][1].dtype
    generator = torch.Generator(device=device)
    generator.manual_seed(config.seed)

    base_fitness = float(evaluate_fitness(model))
    accumulated_updates = [torch.zeros_like(param) for _, param in targets]
    fitness_values: list[float] = []

    with torch.no_grad():
        for _pair_index in range(config.population_pairs):
            perturbations = [
                _sample_low_rank_noise(
                    (param.shape[0], param.shape[1]),
                    config.rank,
                    generator,
                    device,
                    dtype,
                )
                for _, param in targets
            ]
            for (_, param), noise in zip(targets, perturbations):
                param.add_(noise, alpha=config.sigma)
            positive_fitness = float(evaluate_fitness(model))

            for (_, param), noise in zip(targets, perturbations):
                param.add_(noise, alpha=-2.0 * config.sigma)
            negative_fitness = float(evaluate_fitness(model))

            # Restore exact baseline weight before next antithetic pair.
            for (_, param), noise in zip(targets, perturbations):
                param.add_(noise, alpha=config.sigma)

            fitness_values.extend([positive_fitness, negative_fitness])
            delta_weight = positive_fitness - negative_fitness
            for accum, noise in zip(accumulated_updates, perturbations):
                accum.add_(noise, alpha=delta_weight)

        # Normalized ES gradient: fitness-std normalization cancels sigma scale.
        mean_fit = sum(fitness_values) / len(fitness_values)
        variance = sum((v - mean_fit) ** 2 for v in fitness_values) / len(fitness_values)
        normalizer = max(math.sqrt(variance), 1e-6) * (2.0 * config.population_pairs)
        scale = config.learning_rate / normalizer
        for (_, param), accum in zip(targets, accumulated_updates):
            param.add_(accum, alpha=scale)

    return EggrollStepMetrics(
        base_fitness=base_fitness,
        mean_pair_fitness=mean_fit,
        max_fitness=max(fitness_values),
        min_fitness=min(fitness_values),
        perturbed_tensor_count=len(targets),
    )
