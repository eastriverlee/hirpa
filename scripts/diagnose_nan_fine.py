"""Finer-grained NaN diagnostic — inspects pre-CE logits and param
gradient accumulation.

Module forward hooks alone missed the issue. This version runs the
training step manually, inlining each intermediate tensor check:
  chunk_logits min/max before CE
  per-parameter gradient hook (detects which .grad turned NaN first
  during backward)

Usage:
    pixi run -e train python scripts/diagnose_nan_fine.py \\
        --checkpoint .../last_good --corpus .../corpus.txt \\
        --max-batches 100
"""

from __future__ import annotations

import argparse
import json
import math
import os

import torch
from torch.utils.data import DataLoader

from src.torch_hirpa.config import HIRPAConfig
from src.torch_hirpa.checkpoint import load_fractal_checkpoint
from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.fractal import FractalHIRPA
from src.torch_hirpa.sequence_dataset import (
    ChunkedSlidingWindowDataset,
    collate_chunk_sequences,
)
from src.torch_hirpa.training_step import build_optimizer


def select_device(device_preference: str) -> torch.device:
    if device_preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_preference)


def format_tensor_stats(label: str, tensor: torch.Tensor) -> str:
    is_nan = bool(torch.isnan(tensor).any().item())
    is_inf = bool(torch.isinf(tensor).any().item())
    finite = tensor[torch.isfinite(tensor)]
    if finite.numel() == 0:
        return f"{label}: ALL non-finite"
    return (
        f"{label}: shape={tuple(tensor.shape)} "
        f"min={finite.min().item():.3g} max={finite.max().item():.3g} "
        f"abs_max={finite.abs().max().item():.3g} "
        f"mean={finite.mean().item():.3g} "
        f"nan={is_nan} inf={is_inf}"
    )


def register_grad_hooks(
    fractal_model, embedding, grad_findings: list[str]
) -> list:
    handles: list = []
    named = (
        list(fractal_model.named_parameters())
        + [(f"embedding.{n}", p) for n, p in embedding.named_parameters()]
    )
    for parameter_name, parameter in named:
        def closure(name):
            def hook(grad):
                if grad is None:
                    return
                nan_here = bool(torch.isnan(grad).any().item())
                inf_here = bool(torch.isinf(grad).any().item())
                if nan_here or inf_here:
                    finite = grad[torch.isfinite(grad)]
                    max_finite = (
                        float(finite.abs().max().item())
                        if finite.numel() > 0 else float("nan")
                    )
                    grad_findings.append(
                        f"GRAD {name} NON-FINITE  nan={nan_here} "
                        f"inf={inf_here}  finite_abs_max={max_finite:.3g}"
                    )
                return None
            return hook
        handle = parameter.register_hook(closure(parameter_name))
        handles.append(handle)
    return handles


def run_training_step_instrumented(
    fractal_model: FractalHIRPA,
    embedding: TiedCharacterEmbedding,
    input_chunks: torch.Tensor,
    target_chunks: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    gradient_clip_global: float,
    grad_findings: list[str],
) -> tuple[float, list[str]]:
    """Mirror of fractal_chunk_training_step but with inline logging."""
    trace: list[str] = []
    optimizer.zero_grad(set_to_none=True)

    batch_size, chunks_per_window, chunk_size = input_chunks.shape
    outer_slots = torch.zeros(
        batch_size,
        fractal_model.slot_count,
        fractal_model.slot_dimension,
        device=input_chunks.device,
        dtype=embedding.table.dtype,
    )

    total_loss = torch.zeros((), device=input_chunks.device)
    first_nan_chunk = -1
    for chunk_index in range(chunks_per_window):
        input_chunk = input_chunks[:, chunk_index, :]
        target_chunk = target_chunks[:, chunk_index, :]
        outer_slots, chunk_logits, _p_halt = fractal_model.forward_chunk(
            input_chunk, target_chunk, outer_slots, embedding
        )
        if torch.isnan(chunk_logits).any() or torch.isinf(chunk_logits).any():
            if first_nan_chunk < 0:
                first_nan_chunk = chunk_index
            trace.append(format_tensor_stats(
                f"chunk_logits[chunk={chunk_index}] (NON-FINITE)",
                chunk_logits,
            ))
            trace.append(format_tensor_stats(
                f"outer_slots[chunk={chunk_index}]", outer_slots,
            ))
        chunk_loss = torch.nn.functional.cross_entropy(
            chunk_logits.reshape(-1, chunk_logits.shape[-1]),
            target_chunk.reshape(-1),
        )
        if torch.isnan(chunk_loss) or torch.isinf(chunk_loss):
            trace.append(format_tensor_stats(
                f"chunk_logits[chunk={chunk_index}] (preceded NaN loss)",
                chunk_logits,
            ))
            trace.append(format_tensor_stats(
                f"target_chunk[chunk={chunk_index}]",
                target_chunk.float(),
            ))
            trace.append(f"chunk_loss[chunk={chunk_index}] = {chunk_loss.item()}")
        total_loss = total_loss + chunk_loss
    mean_loss = total_loss / chunks_per_window
    trace.append(f"mean_loss = {mean_loss.item()}")

    mean_loss.backward()

    torch.nn.utils.clip_grad_norm_(
        list(fractal_model.parameters()) + list(embedding.parameters()),
        gradient_clip_global,
    )

    optimizer.step()
    return mean_loss.item(), trace


def diagnose_nan_fine(
    checkpoint_path: str,
    corpus_path: str,
    chunks_per_window: int,
    chunk_size: int,
    batch_size: int,
    max_batches: int,
    device_preference: str,
    learning_rate: float,
) -> None:
    device = select_device(device_preference)
    print(f"device: {device}")

    with open(os.path.join(checkpoint_path, "config.json")) as handle:
        raw = json.load(handle)
    shared_flag = bool(raw.pop("_fractal_shared", True))
    config = HIRPAConfig(**raw)

    fractal_model = FractalHIRPA(config, shared=shared_flag).to(device)
    embedding = TiedCharacterEmbedding(
        vocab_size=config.vocab_size,
        slot_dimension=config.slot_dimension,
        initialization_scale=config.initialization_scale,
    ).to(device)
    load_fractal_checkpoint(checkpoint_path, fractal_model, embedding)
    print(f"loaded {checkpoint_path}")

    optimizer = build_optimizer(
        fractal_model, embedding,
        learning_rate=learning_rate, weight_decay=0.1,
    )

    dataset = ChunkedSlidingWindowDataset(
        corpus_path,
        chunks_per_window=chunks_per_window,
        chunk_size=chunk_size,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_chunk_sequences, drop_last=True,
    )

    grad_findings: list[str] = []
    handles = register_grad_hooks(fractal_model, embedding, grad_findings)

    for batch_index, batch in enumerate(loader):
        if batch_index >= max_batches:
            break
        grad_findings.clear()
        input_chunks = batch["input_chunks"].to(device)
        target_chunks = batch["target_chunks"].to(device)
        loss_value, trace = run_training_step_instrumented(
            fractal_model, embedding,
            input_chunks, target_chunks,
            optimizer, gradient_clip_global=0.5,
            grad_findings=grad_findings,
        )
        if math.isnan(loss_value) or math.isinf(loss_value):
            print(f"\n=== batch {batch_index} NaN/Inf loss={loss_value} ===")
            for line in trace:
                print(line)
            if grad_findings:
                print("\nGradient hooks that fired non-finite (in backward order):")
                for finding in grad_findings[:30]:
                    print(finding)
            else:
                print("\n(no .grad hook fired non-finite — NaN arose after clip/step)")
            for handle in handles:
                handle.remove()
            return
        if batch_index % 10 == 0:
            print(f"batch {batch_index}: loss={loss_value:.4f}")

    for handle in handles:
        handle.remove()
    print("no NaN triggered in the window — rerun with different seed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--chunks-per-window", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "mps", "cuda"]
    )
    arguments = parser.parse_args()

    diagnose_nan_fine(
        checkpoint_path=arguments.checkpoint,
        corpus_path=arguments.corpus,
        chunks_per_window=arguments.chunks_per_window,
        chunk_size=arguments.chunk_size,
        batch_size=arguments.batch_size,
        max_batches=arguments.max_batches,
        device_preference=arguments.device,
        learning_rate=arguments.learning_rate,
    )


if __name__ == "__main__":
    main()
