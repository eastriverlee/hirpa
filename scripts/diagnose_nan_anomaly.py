"""Catch the first autograd op that produces NaN using anomaly mode.

Runs training step-by-step until NaN appears. At that point
torch.autograd.set_detect_anomaly prints the full stack trace of the
operation that first produced a non-finite value. That tells us the
specific line of BaseHIRPA forward (or some internal op) responsible.

Also snapshots parameter stats right before and after the offending
batch so we see how weights drift across the ~91 batches leading in.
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


def dump_parameter_stats(fractal_model, embedding, label: str) -> None:
    print(f"\n--- {label} ---")
    for name, param in (
        list(fractal_model.named_parameters())
        + [(f"embedding.{n}", p) for n, p in embedding.named_parameters()]
    ):
        finite = param[torch.isfinite(param)]
        if finite.numel() == 0:
            print(f"{name}: all non-finite")
            continue
        print(
            f"{name}: shape={tuple(param.shape)} "
            f"abs_max={finite.abs().max().item():.3g} "
            f"abs_mean={finite.abs().mean().item():.3g}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--chunks-per-window", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "mps", "cuda"]
    )
    arguments = parser.parse_args()

    device = select_device(arguments.device)
    print(f"device: {device}")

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
        arguments.checkpoint, fractal_model, embedding
    )
    print(f"loaded {arguments.checkpoint}")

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

    for batch_index, batch in enumerate(loader):
        if batch_index >= arguments.max_batches:
            break
        input_chunks = batch["input_chunks"].to(device)
        target_chunks = batch["target_chunks"].to(device)

        # Anomaly mode is expensive — turn it on for the last few
        # batches where NaN appears in earlier runs.
        if batch_index >= max(0, arguments.max_batches - 5):
            torch.autograd.set_detect_anomaly(True)
            dump_parameter_stats(
                fractal_model, embedding, f"before batch {batch_index}",
            )

        try:
            result = fractal_chunk_training_step(
                fractal_model, embedding,
                input_chunks, target_chunks,
                optimizer,
                gradient_clip_global=0.5,
            )
        except RuntimeError as exc:
            print(f"\n=== batch {batch_index} anomaly RuntimeError ===")
            print(str(exc)[:3000])
            return

        if math.isnan(result.loss_value) or math.isinf(result.loss_value):
            print(f"\n=== batch {batch_index} silent NaN loss (anomaly did not raise) ===")
            dump_parameter_stats(
                fractal_model, embedding, f"after batch {batch_index}",
            )
            return
        if batch_index % 10 == 0:
            print(f"batch {batch_index}: loss={result.loss_value:.4f}")

    print("no NaN")


if __name__ == "__main__":
    main()
