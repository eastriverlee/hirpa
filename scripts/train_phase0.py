"""Phase 0 autoencoder / MLE training loop runnable from CLI.

Reads a TokenizedExample TSV (produced by the Mojo pipeline via
`src/data/pipeline.mojo`), trains HIRPA for N steps with Adam,
checkpoints periodically, and logs running loss / perplexity.

This is the M5 Phase 0 entry point per architecture.md §9.2 —
designed to run either locally (Mac MPS, small sanity batch) or on
Colab (L4/A100, main training run) without code changes.

Usage:
    pixi run -e train python scripts/train_phase0.py \\
        --data-tsv data/tokenized/phase0.tsv \\
        --checkpoint-dir out/phase0 \\
        --max-steps 1000 --batch-size 32 --learning-rate 3e-4
"""

from __future__ import annotations

import argparse
import math
import os
import time

import torch
from torch.utils.data import DataLoader

from src.torch_hirpa import BaseHIRPA, HIRPAConfig
from src.torch_hirpa.checkpoint import save_checkpoint
from src.torch_hirpa.dataset import TokenizedExampleDataset, collate_pad_questions
from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.training_step import training_step


def select_device(device_preference: str) -> torch.device:
    if device_preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_preference)


def build_config(
    slot_dimension: int,
    slot_count: int,
    vocab_size: int,
    batch_size: int,
    learning_rate: float,
) -> HIRPAConfig:
    return HIRPAConfig(
        slot_dimension=slot_dimension,
        slot_count=slot_count,
        batch_size=batch_size,
        vocab_size=vocab_size,
        learning_rate=learning_rate,
    )


def train_phase0(
    data_tsv_path: str,
    checkpoint_directory: str,
    max_steps: int,
    batch_size: int,
    slot_dimension: int,
    slot_count: int,
    vocab_size: int,
    learning_rate: float,
    checkpoint_every: int,
    device_preference: str,
) -> None:
    device = select_device(device_preference)
    print(f"device: {device}")

    config = build_config(
        slot_dimension=slot_dimension,
        slot_count=slot_count,
        vocab_size=vocab_size,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )
    model = BaseHIRPA(config).to(device)
    embedding = TiedCharacterEmbedding(
        vocab_size=vocab_size, slot_dimension=slot_dimension
    ).to(device)
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(embedding.parameters()),
        lr=learning_rate,
    )

    dataset = TokenizedExampleDataset(data_tsv_path)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_pad_questions,
        drop_last=True,
    )
    print(f"dataset: {len(dataset)} examples")

    running_loss_sum = 0.0
    running_loss_count = 0
    step = 0
    training_start = time.monotonic()

    while step < max_steps:
        for batch in loader:
            if step >= max_steps:
                break
            question_tokens = batch["question_tokens"].to(device)
            first_answer_token = batch["first_answer_token"].to(device)
            slots = torch.zeros(
                question_tokens.shape[0],
                config.slot_count,
                config.slot_dimension,
                device=device,
            )
            result = training_step(
                model, embedding,
                question_tokens, first_answer_token,
                slots, optimizer,
                gradient_clip_global=config.gradient_clip_global,
            )
            running_loss_sum += result.loss_value
            running_loss_count += 1

            if (step + 1) % 100 == 0:
                mean_loss = running_loss_sum / running_loss_count
                elapsed_seconds = time.monotonic() - training_start
                print(
                    f"step {step + 1}: loss={mean_loss:.4f} "
                    f"ppl={math.exp(mean_loss):.2f} "
                    f"grad_norm={result.gradient_norm_pre_clip:.6e} "
                    f"halt_mean={result.halt_mean:.3f} "
                    f"t={elapsed_seconds:.1f}s"
                )
                running_loss_sum = 0.0
                running_loss_count = 0

            if (step + 1) % checkpoint_every == 0:
                snapshot_dir = os.path.join(
                    checkpoint_directory, f"step_{step + 1}"
                )
                save_checkpoint(snapshot_dir, model, embedding, config)
                print(f"checkpoint → {snapshot_dir}")

            step += 1

    final_dir = os.path.join(checkpoint_directory, "final")
    save_checkpoint(final_dir, model, embedding, config)
    print(f"training complete; final checkpoint → {final_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-tsv", required=True)
    parser.add_argument("--checkpoint-dir", default="out/phase0")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--slot-dimension", type=int, default=256)
    parser.add_argument("--slot-count", type=int, default=8)
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "mps", "cuda"]
    )
    arguments = parser.parse_args()

    train_phase0(
        data_tsv_path=arguments.data_tsv,
        checkpoint_directory=arguments.checkpoint_dir,
        max_steps=arguments.max_steps,
        batch_size=arguments.batch_size,
        slot_dimension=arguments.slot_dimension,
        slot_count=arguments.slot_count,
        vocab_size=arguments.vocab_size,
        learning_rate=arguments.learning_rate,
        checkpoint_every=arguments.checkpoint_every,
        device_preference=arguments.device,
    )


if __name__ == "__main__":
    main()
