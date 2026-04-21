"""Phase 0 autoencoder / MLE training loop runnable from CLI.

Reads a TokenizedExample TSV (produced by the Mojo pipeline via
`src/data/pipeline.mojo`), trains HIRPA for N steps with Adam on a
cosine-with-warmup schedule, periodically logs held-out perplexity,
and checkpoints weights + optimizer state so Colab session drops are
recoverable via `--resume-from`.

This is the M5 Phase 0 entry point per architecture.md §9.2 — designed
to run either locally (Mac MPS, small sanity batch) or on Colab
(L4/A100, main training run) without code changes.

Usage — cold start:
    pixi run -e train python scripts/train_phase0.py \\
        --data-tsv data/tokenized/phase0.tsv \\
        --checkpoint-dir out/phase0 \\
        --max-steps 10000 --batch-size 32 --learning-rate 3e-4 \\
        --warmup-steps 500 --eval-fraction 0.1 --eval-every 500

Usage — resume:
    pixi run -e train python scripts/train_phase0.py \\
        --data-tsv data/tokenized/phase0.tsv \\
        --checkpoint-dir out/phase0 \\
        --resume-from out/phase0/step_5000 \\
        --max-steps 10000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
from torch.utils.data import DataLoader, Subset

from src.torch_hirpa import BaseHIRPA, HIRPAConfig
from src.torch_hirpa.checkpoint import (
    load_checkpoint,
    load_training_state,
    save_checkpoint,
    save_training_state,
)
from src.torch_hirpa.dataset import TokenizedExampleDataset, collate_pad_questions
from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.evaluation import evaluate_perplexity
from src.torch_hirpa.training_step import cosine_with_warmup_factor, training_step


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
    initialization_scale: float,
) -> HIRPAConfig:
    return HIRPAConfig(
        slot_dimension=slot_dimension,
        slot_count=slot_count,
        batch_size=batch_size,
        vocab_size=vocab_size,
        learning_rate=learning_rate,
        initialization_scale=initialization_scale,
    )


def split_dataset(
    dataset: TokenizedExampleDataset, eval_fraction: float
) -> tuple[Subset, Subset]:
    total_count = len(dataset)
    eval_count = max(1, int(total_count * eval_fraction))
    train_count = total_count - eval_count
    train_indices = list(range(0, train_count))
    eval_indices = list(range(train_count, total_count))
    return Subset(dataset, train_indices), Subset(dataset, eval_indices)


def train_phase0(
    data_tsv_path: str,
    checkpoint_directory: str,
    resume_from_directory: str | None,
    max_steps: int,
    batch_size: int,
    slot_dimension: int,
    slot_count: int,
    vocab_size: int,
    learning_rate: float,
    warmup_steps: int,
    eval_fraction: float,
    eval_every: int,
    checkpoint_every: int,
    device_preference: str,
    initialization_scale: float,
) -> None:
    device = select_device(device_preference)
    print(f"device: {device}")

    if resume_from_directory is not None:
        with open(os.path.join(resume_from_directory, "config.json")) as file_handle:
            config_data = json.load(file_handle)
        config = HIRPAConfig(**config_data)
    else:
        config = build_config(
            slot_dimension=slot_dimension,
            slot_count=slot_count,
            vocab_size=vocab_size,
            batch_size=batch_size,
            learning_rate=learning_rate,
            initialization_scale=initialization_scale,
        )

    model = BaseHIRPA(config).to(device)
    embedding = TiedCharacterEmbedding(
        vocab_size=config.vocab_size, slot_dimension=config.slot_dimension
    ).to(device)
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(embedding.parameters()),
        lr=config.learning_rate,
    )

    starting_step = 0
    if resume_from_directory is not None:
        load_checkpoint(resume_from_directory, model, embedding)
        starting_step = load_training_state(
            resume_from_directory, optimizer, device
        )
        print(f"resumed from {resume_from_directory} at step {starting_step}")

    def lr_lambda(step: int) -> float:
        return cosine_with_warmup_factor(step, warmup_steps, max_steps)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    for _ in range(starting_step):
        scheduler.step()

    dataset = TokenizedExampleDataset(data_tsv_path)
    train_subset, eval_subset = split_dataset(dataset, eval_fraction)
    train_loader = DataLoader(
        train_subset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_pad_questions,
        drop_last=True,
    )
    eval_loader = DataLoader(
        eval_subset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_pad_questions,
        drop_last=False,
    )
    print(f"train: {len(train_subset)}  eval: {len(eval_subset)}")

    running_loss_sum = 0.0
    running_loss_count = 0
    step = starting_step
    training_start = time.monotonic()

    while step < max_steps:
        for batch in train_loader:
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
            scheduler.step()
            running_loss_sum += result.loss_value
            running_loss_count += 1
            step += 1

            if step % 100 == 0:
                mean_loss = running_loss_sum / max(1, running_loss_count)
                elapsed_seconds = time.monotonic() - training_start
                current_lr = scheduler.get_last_lr()[0]
                print(
                    f"step {step}: train_loss={mean_loss:.4f} "
                    f"ppl={math.exp(mean_loss):.2f} "
                    f"lr={current_lr:.3e} "
                    f"grad={result.gradient_norm_pre_clip:.2e} "
                    f"halt={result.halt_mean:.3f} "
                    f"t={elapsed_seconds:.1f}s"
                )
                running_loss_sum = 0.0
                running_loss_count = 0

            if eval_every > 0 and step % eval_every == 0 and len(eval_subset) > 0:
                eval_result = evaluate_perplexity(
                    model, embedding, eval_loader, device
                )
                print(
                    f"  [eval @ {step}] loss={eval_result.mean_loss:.4f} "
                    f"ppl={eval_result.perplexity:.2f} "
                    f"n={eval_result.example_count}"
                )

            if step % checkpoint_every == 0:
                snapshot_directory = os.path.join(
                    checkpoint_directory, f"step_{step}"
                )
                save_checkpoint(snapshot_directory, model, embedding, config)
                save_training_state(snapshot_directory, optimizer, step)
                print(f"checkpoint → {snapshot_directory}")

    final_directory = os.path.join(checkpoint_directory, "final")
    save_checkpoint(final_directory, model, embedding, config)
    save_training_state(final_directory, optimizer, step)
    print(f"training complete; final checkpoint → {final_directory}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-tsv", required=True)
    parser.add_argument("--checkpoint-dir", default="out/phase0")
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--slot-dimension", type=int, default=256)
    parser.add_argument("--slot-count", type=int, default=8)
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--initialization-scale", type=float, default=0.3)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-fraction", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "mps", "cuda"]
    )
    arguments = parser.parse_args()

    train_phase0(
        data_tsv_path=arguments.data_tsv,
        checkpoint_directory=arguments.checkpoint_dir,
        resume_from_directory=arguments.resume_from,
        max_steps=arguments.max_steps,
        batch_size=arguments.batch_size,
        slot_dimension=arguments.slot_dimension,
        slot_count=arguments.slot_count,
        vocab_size=arguments.vocab_size,
        learning_rate=arguments.learning_rate,
        warmup_steps=arguments.warmup_steps,
        eval_fraction=arguments.eval_fraction,
        eval_every=arguments.eval_every,
        checkpoint_every=arguments.checkpoint_every,
        device_preference=arguments.device,
        initialization_scale=arguments.initialization_scale,
    )


if __name__ == "__main__":
    main()
