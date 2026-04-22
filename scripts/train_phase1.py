"""Phase 1 autoregressive MLE warm-up training loop.

Takes a plain-text corpus and unrolls HIRPA as an RNN-style causal
language model via `autoregressive_training_step`. At each position in
a fixed-length window the model consumes one token, updates slot state,
decodes next-token logits, and accumulates cross-entropy against the
target. BPTT runs through the entire window.

This is the real LM objective — §4.2 Phase 1 MLE. Phase 0's earlier
first-token classification was a sanity check; this is the actual
next-token-prediction loop per architecture.md §2.7 (outer reaction
loop used as the sequential state carrier, pending fractal inner).

Usage:
    pixi run -e train python scripts/train_phase1.py \\
        --corpus data/real/en.txt \\
        --checkpoint-dir out/phase1 \\
        --window-length 128 \\
        --max-steps 5000 \\
        --batch-size 16 \\
        --slot-dimension 1024 \\
        --vocab-size 34500 \\
        --initialization-scale 0.05 \\
        --learning-rate 3e-4 \\
        --warmup-steps 500 \\
        --device auto
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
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
from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.sequence_dataset import SlidingWindowDataset, collate_sequences
from src.torch_hirpa.training_step import (
    autoregressive_training_step,
    build_optimizer,
    cosine_with_warmup_factor,
)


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


def mirror_to_drive(
    source_snapshot_dir: str, drive_latest_dir: str
) -> None:
    """Atomically overwrite `{drive_latest_dir}` with the contents of
    `source_snapshot_dir`. Used to keep exactly one current checkpoint
    on Drive while the per-step snapshots accumulate on local scratch."""
    staging_directory = drive_latest_dir + ".staging"
    if os.path.exists(staging_directory):
        shutil.rmtree(staging_directory)
    shutil.copytree(source_snapshot_dir, staging_directory)
    if os.path.exists(drive_latest_dir):
        shutil.rmtree(drive_latest_dir)
    os.rename(staging_directory, drive_latest_dir)


def prune_local_snapshots(
    checkpoint_directory: str, keep_last_n: int
) -> None:
    """Delete all but the most recent `keep_last_n` step_N snapshots."""
    if keep_last_n <= 0:
        return
    snapshot_names = [
        name for name in os.listdir(checkpoint_directory)
        if name.startswith("step_")
    ]
    snapshots_by_step = sorted(
        snapshot_names,
        key=lambda name: int(name.split("_")[1]),
    )
    for stale_name in snapshots_by_step[:-keep_last_n]:
        shutil.rmtree(os.path.join(checkpoint_directory, stale_name))


def split_dataset(
    dataset: SlidingWindowDataset, eval_fraction: float
) -> tuple[Subset, Subset]:
    total_count = len(dataset)
    eval_count = max(1, int(total_count * eval_fraction))
    train_count = total_count - eval_count
    train_indices = list(range(0, train_count))
    eval_indices = list(range(train_count, total_count))
    return Subset(dataset, train_indices), Subset(dataset, eval_indices)


def evaluate_autoregressive_perplexity(
    model: BaseHIRPA,
    embedding: TiedCharacterEmbedding,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[float, int]:
    """Mean per-position CE over the loader; returns (mean_loss, batch_count)."""
    model.eval()
    embedding.eval()
    loss_accumulator = 0.0
    batch_counter = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            input_tokens = batch["input_tokens"].to(device)
            target_tokens = batch["target_tokens"].to(device)
            batch_size, sequence_length = input_tokens.shape
            slots = torch.zeros(
                batch_size, model.slot_count, model.slot_dimension,
                device=device, dtype=embedding.table.dtype,
            )
            total_position_loss = 0.0
            for position in range(sequence_length):
                v_0 = embedding.table[input_tokens[:, position]]
                slots, u_0, _p_halt, _h = model(v_0, slots)
                logits = embedding.decode_logits(u_0)
                total_position_loss += torch.nn.functional.cross_entropy(
                    logits, target_tokens[:, position]
                ).item()
            loss_accumulator += total_position_loss / sequence_length
            batch_counter += 1
    model.train()
    embedding.train()
    return loss_accumulator / max(1, batch_counter), batch_counter


def train_phase1(
    corpus_path: str,
    checkpoint_directory: str,
    resume_from_directory: str | None,
    max_steps: int,
    batch_size: int,
    window_length: int,
    slot_dimension: int,
    slot_count: int,
    vocab_size: int,
    learning_rate: float,
    initialization_scale: float,
    warmup_steps: int,
    eval_fraction: float,
    eval_every: int,
    eval_max_batches: int,
    checkpoint_every: int,
    device_preference: str,
    drive_mirror_directory: str | None,
    keep_last_local: int,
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
        vocab_size=config.vocab_size,
        slot_dimension=config.slot_dimension,
        initialization_scale=config.initialization_scale,
    ).to(device)
    optimizer = build_optimizer(
        model, embedding,
        learning_rate=config.learning_rate,
        weight_decay=0.01,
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

    dataset = SlidingWindowDataset(corpus_path, window_length=window_length)
    train_subset, eval_subset = split_dataset(dataset, eval_fraction)
    train_loader = DataLoader(
        train_subset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_sequences,
        drop_last=True,
    )
    eval_loader = DataLoader(
        eval_subset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_sequences,
        drop_last=False,
    )
    print(f"train windows: {len(train_subset)}  eval windows: {len(eval_subset)}")

    running_loss_sum = 0.0
    running_loss_count = 0
    step = starting_step
    training_start = time.monotonic()

    while step < max_steps:
        for batch in train_loader:
            if step >= max_steps:
                break
            input_tokens = batch["input_tokens"].to(device)
            target_tokens = batch["target_tokens"].to(device)
            result = autoregressive_training_step(
                model, embedding,
                input_tokens, target_tokens,
                optimizer,
                gradient_clip_global=config.gradient_clip_global,
            )
            scheduler.step()
            running_loss_sum += result.loss_value
            running_loss_count += 1
            step += 1

            if step % 50 == 0:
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
                eval_loss, evaluated_batches = evaluate_autoregressive_perplexity(
                    model, embedding, eval_loader, device,
                    max_batches=eval_max_batches,
                )
                print(
                    f"  [eval @ {step}] loss={eval_loss:.4f} "
                    f"ppl={math.exp(eval_loss):.2f} "
                    f"batches={evaluated_batches}"
                )

            if step % checkpoint_every == 0:
                snapshot_directory = os.path.join(
                    checkpoint_directory, f"step_{step}"
                )
                save_checkpoint(snapshot_directory, model, embedding, config)
                save_training_state(snapshot_directory, optimizer, step)
                print(f"checkpoint → {snapshot_directory}")
                if drive_mirror_directory is not None:
                    mirror_destination = os.path.join(
                        drive_mirror_directory, "latest"
                    )
                    mirror_to_drive(snapshot_directory, mirror_destination)
                    print(f"drive mirror → {mirror_destination}")
                prune_local_snapshots(checkpoint_directory, keep_last_local)

    final_directory = os.path.join(checkpoint_directory, "final")
    save_checkpoint(final_directory, model, embedding, config)
    save_training_state(final_directory, optimizer, step)
    print(f"training complete; final checkpoint → {final_directory}")
    if drive_mirror_directory is not None:
        final_mirror = os.path.join(drive_mirror_directory, "final")
        mirror_to_drive(final_directory, final_mirror)
        print(f"drive mirror → {final_mirror}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--checkpoint-dir", default="out/phase1")
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--window-length", type=int, default=64)
    parser.add_argument("--slot-dimension", type=int, default=1024)
    parser.add_argument("--slot-count", type=int, default=8)
    parser.add_argument("--vocab-size", type=int, default=34500)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--initialization-scale", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-fraction", type=float, default=0.02)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-max-batches", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "mps", "cuda"]
    )
    parser.add_argument("--drive-mirror-dir", default=None,
        help="If set, each checkpoint is also mirrored to {dir}/latest "
             "(single-directory rolling snapshot, safe for small Drive quota).")
    parser.add_argument("--keep-last-local", type=int, default=2,
        help="Number of step_N snapshots to keep on local scratch disk.")
    arguments = parser.parse_args()

    train_phase1(
        corpus_path=arguments.corpus,
        checkpoint_directory=arguments.checkpoint_dir,
        resume_from_directory=arguments.resume_from,
        max_steps=arguments.max_steps,
        batch_size=arguments.batch_size,
        window_length=arguments.window_length,
        slot_dimension=arguments.slot_dimension,
        slot_count=arguments.slot_count,
        vocab_size=arguments.vocab_size,
        learning_rate=arguments.learning_rate,
        initialization_scale=arguments.initialization_scale,
        warmup_steps=arguments.warmup_steps,
        eval_fraction=arguments.eval_fraction,
        eval_every=arguments.eval_every,
        eval_max_batches=arguments.eval_max_batches,
        checkpoint_every=arguments.checkpoint_every,
        device_preference=arguments.device,
        drive_mirror_directory=arguments.drive_mirror_dir,
        keep_last_local=arguments.keep_last_local,
    )


if __name__ == "__main__":
    main()
