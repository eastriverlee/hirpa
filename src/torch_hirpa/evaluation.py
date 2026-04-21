"""Held-out evaluation for PyTorch HIRPA during training.

Runs in `torch.no_grad` mode, returns mean loss + perplexity over a
fixed eval DataLoader. Train loop calls `evaluate_perplexity` every N
steps to watch for overfit / plateau.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.model import BaseHIRPA


@dataclass
class EvaluationResult:
    mean_loss: float
    perplexity: float
    example_count: int


@torch.no_grad()
def evaluate_perplexity(
    model: BaseHIRPA,
    embedding: TiedCharacterEmbedding,
    eval_loader: DataLoader,
    device: torch.device,
) -> EvaluationResult:
    model.eval()
    embedding.eval()
    total_loss_sum = 0.0
    total_example_count = 0
    for batch in eval_loader:
        question_tokens = batch["question_tokens"].to(device)
        first_answer_token = batch["first_answer_token"].to(device)
        batch_size = question_tokens.shape[0]
        slots = torch.zeros(
            batch_size, model.slot_count, model.slot_dimension, device=device
        )
        v_0 = embedding.encode_mean_pool(question_tokens)
        _new_slots, u_0, _p_halt, _new_hebbian = model(v_0, slots)
        logits = embedding.decode_logits(u_0)
        loss = F.cross_entropy(logits, first_answer_token, reduction="sum")
        total_loss_sum += loss.item()
        total_example_count += batch_size
    model.train()
    embedding.train()
    mean_loss = total_loss_sum / max(1, total_example_count)
    return EvaluationResult(
        mean_loss=mean_loss,
        perplexity=math.exp(mean_loss),
        example_count=total_example_count,
    )
