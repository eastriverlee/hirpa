"""Pinpoint the batch and mechanism by which embedding.table gets NaN.

Runs training step-by-step, logs embedding.table finiteness and
`.grad` non-finite status BEFORE and AFTER every step. First
transition from finite to non-finite reveals which batch's backward
produced the NaN gradient, and whether it's in the grad itself or
somewhere else in the path (tied decoder vs encoder lookup).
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
from src.torch_hirpa.training_step import (
    fractal_chunk_training_step, build_optimizer,
)


def select_device(device_preference: str) -> torch.device:
    if device_preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_preference)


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

    device = select_device(arguments.device)

    with open(os.path.join(arguments.checkpoint, "config.json")) as handle:
        raw = json.load(handle)
    shared_flag = bool(raw.pop("_fractal_shared", True))
    config = HIRPAConfig(**raw)

    fractal_model = FractalHIRPA(config, shared=shared_flag).to(device)
    embedding = TiedCharacterEmbedding(
        vocab_size=config.vocab_size,
        slot_dimension=config.slot_dimension,
        initialization_scale=config.initialization_scale,
    ).to(device)
    load_fractal_checkpoint(
        arguments.checkpoint, fractal_model, embedding,
    )

    optimizer = build_optimizer(
        fractal_model, embedding,
        learning_rate=arguments.learning_rate, weight_decay=0.1,
    )

    dataset = ChunkedSlidingWindowDataset(
        arguments.corpus,
        chunks_per_window=arguments.chunks_per_window,
        chunk_size=arguments.chunk_size,
    )
    loader = DataLoader(
        dataset, batch_size=arguments.batch_size, shuffle=True,
        collate_fn=collate_chunk_sequences, drop_last=True,
    )

    table = embedding.table
    for batch_index, batch in enumerate(loader):
        if batch_index >= arguments.max_batches:
            break
        input_chunks = batch["input_chunks"].to(device)
        target_chunks = batch["target_chunks"].to(device)

        # BEFORE the step
        pre_nan = bool(torch.isnan(table).any().item())
        pre_nan_rows = (
            int(torch.isnan(table).any(dim=-1).sum().item())
            if pre_nan else 0
        )

        result = fractal_chunk_training_step(
            fractal_model, embedding,
            input_chunks, target_chunks,
            optimizer, gradient_clip_global=0.5,
        )

        # AFTER the step
        post_nan = bool(torch.isnan(table).any().item())
        post_nan_rows = (
            int(torch.isnan(table).any(dim=-1).sum().item())
            if post_nan else 0
        )
        grad_nan = (
            bool(torch.isnan(table.grad).any().item())
            if table.grad is not None else False
        )
        grad_inf = (
            bool(torch.isinf(table.grad).any().item())
            if table.grad is not None else False
        )
        grad_abs_max = (
            table.grad[torch.isfinite(table.grad)].abs().max().item()
            if table.grad is not None
               and torch.isfinite(table.grad).any() else float("nan")
        )

        print(
            f"batch {batch_index:3d}: loss={result.loss_value:.4f} "
            f"pre_nan_rows={pre_nan_rows} post_nan_rows={post_nan_rows} "
            f"grad_nan={grad_nan} grad_inf={grad_inf} "
            f"grad_finite_abs_max={grad_abs_max:.3g}"
        )

        if not pre_nan and post_nan:
            print("  >>> embedding.table BECAME NaN on this step <<<")
            # Which rows?
            row_mask = torch.isnan(table).any(dim=-1)
            nan_row_indices = row_mask.nonzero().flatten().tolist()
            print(
                f"  {len(nan_row_indices)} NaN rows; "
                f"first 40: {nan_row_indices[:40]}"
            )
            # Which tokens were in this batch?
            touched_tokens = sorted(set(
                int(x) for x in input_chunks.flatten().tolist()
            ) | set(
                int(x) for x in target_chunks.flatten().tolist()
            ))
            print(f"  batch touched tokens: {touched_tokens[:40]}")
            return

    print("no NaN transition observed")


if __name__ == "__main__":
    main()
