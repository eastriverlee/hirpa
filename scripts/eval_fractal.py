"""Standalone eval for a fractal HIRPA checkpoint.

Extracted from `modal_train_phase1_fractal.py::eval_checkpoint_ppl`
so that non-Modal runtimes (RunPod Serverless, local, etc.) can call
it directly as a subprocess. Same logic, same numerics.

Usage:
    pixi run -e train python scripts/eval_fractal.py \\
        --checkpoint out/phase1_fractal/final \\
        --corpus data/mixed/phase1_v2.txt \\
        --chunks-per-window 8 --chunk-size 8 \\
        --batch-size 4 --max-batches 20 --device auto
"""

from __future__ import annotations

import argparse
import json
import math
import os

import torch
from torch.utils.data import DataLoader, Subset

from src.torch_hirpa.checkpoint import load_fractal_checkpoint
from src.torch_hirpa.config import HIRPAConfig
from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.fractal import FractalHIRPA
from src.torch_hirpa.sequence_dataset import (
    ChunkedSlidingWindowDataset, collate_chunk_sequences,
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
    parser.add_argument("--max-batches", type=int, default=20)
    parser.add_argument("--eval-fraction", type=float, default=0.02)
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
    load_fractal_checkpoint(arguments.checkpoint, fractal_model, embedding)
    fractal_model.eval()
    embedding.eval()

    dataset = ChunkedSlidingWindowDataset(
        arguments.corpus,
        chunks_per_window=arguments.chunks_per_window,
        chunk_size=arguments.chunk_size,
    )
    total = len(dataset)
    eval_count = max(1, int(total * arguments.eval_fraction))
    overlap_gap = max(0, arguments.chunks_per_window)
    eval_start = min(total - 1, (total - eval_count) + overlap_gap)
    non_overlapping_indices = list(range(eval_start, total))
    max_windows = max(1, arguments.max_batches * arguments.batch_size)
    if len(non_overlapping_indices) > max_windows:
        step = max(1, len(non_overlapping_indices) // max_windows)
        eval_indices = non_overlapping_indices[::step][:max_windows]
    else:
        eval_indices = non_overlapping_indices
    eval_subset = Subset(dataset, eval_indices)
    loader = DataLoader(
        eval_subset, batch_size=arguments.batch_size, shuffle=False,
        collate_fn=collate_chunk_sequences, drop_last=False,
    )

    loss_accumulator = 0.0
    batch_counter = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if batch_index >= arguments.max_batches:
                break
            input_chunks = batch["input_chunks"].to(device)
            target_chunks = batch["target_chunks"].to(device)
            batch_size, chunks_per_window, _ = input_chunks.shape
            outer_slots = torch.zeros(
                batch_size, fractal_model.slot_count, fractal_model.slot_dimension,
                device=device, dtype=embedding.table.dtype,
            )
            batch_loss = 0.0
            for chunk_index in range(chunks_per_window):
                input_chunk = input_chunks[:, chunk_index, :]
                target_chunk = target_chunks[:, chunk_index, :]
                outer_slots, chunk_logits, _ = fractal_model.forward_chunk(
                    input_chunk, target_chunk, outer_slots, embedding
                )
                batch_loss += torch.nn.functional.cross_entropy(
                    chunk_logits.reshape(-1, chunk_logits.shape[-1]),
                    target_chunk.reshape(-1),
                ).item()
            loss_accumulator += batch_loss / chunks_per_window
            batch_counter += 1

    mean_loss = loss_accumulator / max(1, batch_counter)
    result = {
        "checkpoint": arguments.checkpoint,
        "loss": mean_loss,
        "ppl": math.exp(mean_loss),
        "batches": batch_counter,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
