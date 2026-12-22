"""Fractal-recursive Phase 1 training (outer chunks + inner chars).

Implements `architecture.md` §2.2 fractal structure. Outer HIRPA
processes chunk-level input (mean-pooled K chars) and emits `u_0`
that seeds an inner HIRPA run of K sequential steps to decode the
next chunk character-by-character (teacher-forced during training).

Outer slots chain across chunks (long-range memory); inner slots
reset each chunk.

Usage:
    pixi run -e train python scripts/train_phase1_fractal.py \\
        --corpus data/real/en.txt \\
        --max-steps 2000 \\
        --chunks-per-window 16 --chunk-size 8 \\
        --slot-dimension 1024 --vocab-size 34500 \\
        --learning-rate 1e-4 --device auto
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

from src.torch_hirpa import HIRPAConfig
from src.torch_hirpa.checkpoint import (
    load_fractal_checkpoint,
    load_training_state,
    save_fractal_checkpoint,
    save_training_state,
)
from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.fractal import FractalHIRPA
from src.torch_hirpa.sequence_dataset import (
    ChunkedSlidingWindowDataset,
    collate_chunk_sequences,
)
from src.torch_hirpa.training_step import (
    cosine_with_warmup_factor,
    fractal_chunk_training_step,
)


def select_device(device_preference: str) -> torch.device:
    if device_preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_preference)


def split_dataset(
    dataset: ChunkedSlidingWindowDataset, eval_fraction: float
) -> tuple[Subset, Subset]:
    total_count = len(dataset)
    eval_count = max(1, int(total_count * eval_fraction))
    train_count = total_count - eval_count
    overlap_gap = max(0, dataset.chunks_per_window)
    eval_start = min(total_count - 1, train_count + overlap_gap)
    return (
        Subset(dataset, list(range(0, train_count))),
        Subset(dataset, list(range(eval_start, total_count))),
    )


def mirror_to_drive(source: str, destination: str) -> None:
    staging = destination + ".staging"
    if os.path.exists(staging):
        shutil.rmtree(staging)
    shutil.copytree(source, staging)
    if os.path.exists(destination):
        shutil.rmtree(destination)
    os.rename(staging, destination)


def prune_local_snapshots(directory: str, keep_last_n: int) -> None:
    if keep_last_n <= 0:
        return
    snapshot_names = [
        name for name in os.listdir(directory) if name.startswith("step_")
    ]
    ordered = sorted(snapshot_names, key=lambda n: int(n.split("_")[1]))
    for stale in ordered[:-keep_last_n]:
        shutil.rmtree(os.path.join(directory, stale))


def evaluate_fractal(
    fractal_model: FractalHIRPA,
    embedding: TiedCharacterEmbedding,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[float, int]:
    fractal_model.eval()
    embedding.eval()
    loss_accumulator = 0.0
    batch_counter = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            input_chunks = batch["input_chunks"].to(device)
            target_chunks = batch["target_chunks"].to(device)
            batch_size, chunks_per_window, chunk_size = input_chunks.shape
            outer_slots = torch.zeros(
                batch_size, fractal_model.slot_count, fractal_model.slot_dimension,
                device=device, dtype=embedding.table.dtype,
            )
            batch_loss = 0.0
            for chunk_index in range(chunks_per_window):
                input_chunk = input_chunks[:, chunk_index, :]
                target_chunk = target_chunks[:, chunk_index, :]
                outer_slots, chunk_logits, _p_halt = fractal_model.forward_chunk(
                    input_chunk, target_chunk, outer_slots, embedding
                )
                batch_loss += torch.nn.functional.cross_entropy(
                    chunk_logits.reshape(-1, chunk_logits.shape[-1]),
                    target_chunk.reshape(-1),
                ).item()
            loss_accumulator += batch_loss / chunks_per_window
            batch_counter += 1
    fractal_model.train()
    embedding.train()
    return loss_accumulator / max(1, batch_counter), batch_counter


def train_phase1_fractal(
    corpus_path: str,
    checkpoint_directory: str,
    resume_from_directory: str | None,
    max_steps: int,
    batch_size: int,
    chunks_per_window: int,
    chunk_size: int,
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
    share_outer_inner: bool,
    warm_start_weights_only: bool,
) -> None:
    device = select_device(device_preference)
    print(f"device: {device}  shared_core: {share_outer_inner}")

    effective_share_outer_inner = share_outer_inner
    if resume_from_directory is not None:
        with open(os.path.join(resume_from_directory, "config.json")) as file_handle:
            config_data = json.load(file_handle)
        saved_shared = config_data.pop("_fractal_shared", None)
        if saved_shared is not None:
            effective_share_outer_inner = bool(saved_shared)
        config = HIRPAConfig(**config_data)
    else:
        config = HIRPAConfig(
            slot_dimension=slot_dimension,
            slot_count=slot_count,
            batch_size=batch_size,
            vocab_size=vocab_size,
            learning_rate=learning_rate,
            initialization_scale=initialization_scale,
        )

    latest_scratch_snapshot: str | None = None
    if os.path.exists(checkpoint_directory):
        snapshot_names = [
            name for name in os.listdir(checkpoint_directory) if name.startswith("step_")
        ]
        if snapshot_names:
            latest_name = max(snapshot_names, key=lambda name: int(name.split("_")[1]))
            latest_scratch_snapshot = os.path.join(checkpoint_directory, latest_name)
    effective_warm_start = (
        warm_start_weights_only and latest_scratch_snapshot is None
    )
    if effective_warm_start:
        config.batch_size = batch_size
        config.learning_rate = learning_rate

    fractal_model = FractalHIRPA(config, shared=effective_share_outer_inner).to(device)
    embedding = TiedCharacterEmbedding(
        vocab_size=config.vocab_size,
        slot_dimension=config.slot_dimension,
        initialization_scale=config.initialization_scale,
    ).to(device)

    decayed_parameters = []
    undecayed_parameters = []
    for _name, parameter in list(fractal_model.named_parameters()) + [
        (f"embedding.{n}", p) for n, p in embedding.named_parameters()
    ]:
        if parameter.dim() < 2:
            undecayed_parameters.append(parameter)
        else:
            decayed_parameters.append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decayed_parameters, "weight_decay": 0.1},
            {"params": undecayed_parameters, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
    )

    lr_multiplier = 1.0

    def lr_lambda(step: int) -> float:
        return lr_multiplier * cosine_with_warmup_factor(step + 1, warmup_steps, max_steps)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    starting_step = 0
    if warm_start_weights_only and latest_scratch_snapshot is not None:
        print(
            "preemption-safe resume: scratch/ already contains snapshots "
            f"from this run, resuming from {latest_scratch_snapshot}."
        )
        load_fractal_checkpoint(latest_scratch_snapshot, fractal_model, embedding)
        starting_step = load_training_state(
            latest_scratch_snapshot, optimizer, device, scheduler=scheduler
        )
    elif resume_from_directory is not None:
        load_fractal_checkpoint(resume_from_directory, fractal_model, embedding)
        if effective_warm_start:
            print(
                f"warm-start from {resume_from_directory} (weights only; "
                "fresh optimizer and scheduler)"
            )
        else:
            starting_step = load_training_state(
                resume_from_directory, optimizer, device, scheduler=scheduler
            )
            print(f"resumed from {resume_from_directory} at step {starting_step}")

    dataset = ChunkedSlidingWindowDataset(
        corpus_path,
        chunks_per_window=chunks_per_window,
        chunk_size=chunk_size,
    )
    train_subset, eval_subset = split_dataset(dataset, eval_fraction)
    train_loader = DataLoader(
        train_subset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_chunk_sequences,
        drop_last=True,
    )
    eval_loader = DataLoader(
        eval_subset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_chunk_sequences,
        drop_last=False,
    )
    print(
        f"train windows: {len(train_subset)}  eval windows: {len(eval_subset)} "
        f"chunks_per_window={chunks_per_window} chunk_size={chunk_size}"
    )

    running_loss_sum = 0.0
    running_loss_count = 0
    step = starting_step
    training_start = time.monotonic()
    nan_rollback_count = 0
    max_rollback_attempts = 20
    last_good_directory = os.path.join(checkpoint_directory, "last_good")
    training_failed = False
    recent_loss_window: list[float] = []
    loss_spike_multiplier = 3.0

    while step < max_steps and not training_failed:
        for batch in train_loader:
            if step >= max_steps:
                break
            input_chunks = batch["input_chunks"].to(device)
            target_chunks = batch["target_chunks"].to(device)
            result = fractal_chunk_training_step(
                fractal_model, embedding,
                input_chunks, target_chunks,
                optimizer,
                gradient_clip_global=config.gradient_clip_global,
            )
            loss_spiked = (
                len(recent_loss_window) >= 20
                and result.loss_value
                > loss_spike_multiplier
                * (sum(recent_loss_window) / len(recent_loss_window))
            )
            if math.isnan(result.loss_value) or loss_spiked:
                if not os.path.exists(last_good_directory):
                    print(f"step {step}: NaN before any checkpoint, stopping")
                    training_failed = True
                    break
                if nan_rollback_count >= max_rollback_attempts:
                    print(
                        f"step {step}: NaN — {max_rollback_attempts} "
                        f"rollbacks exceeded, stopping"
                    )
                    training_failed = True
                    break
                # Peek the last_good step number first — if it is ahead of
                # or equal to the current step, it is a stale directory from
                # a previous run and must not be used.
                with open(os.path.join(last_good_directory, "progress.json")) as peek_handle:
                    peek_step = int(json.load(peek_handle)["step"])
                if peek_step >= step:
                    print(
                        f"step {step}: NaN but stale last_good at step "
                        f"{peek_step} ≥ current step, stopping"
                    )
                    training_failed = True
                    break
                load_fractal_checkpoint(
                    last_good_directory, fractal_model, embedding
                )
                rolled_back_step = load_training_state(
                    last_good_directory, optimizer, device, scheduler=scheduler
                )
                # Persist the halved LR envelope so scheduler.step() does not
                # overwrite it on the next step.
                min_multiplier = 1e-7 / max(config.learning_rate, 1e-12)
                lr_multiplier = max(lr_multiplier * 0.5, min_multiplier)
                for group in optimizer.param_groups:
                    group["lr"] = max(group["lr"] * 0.5, 1e-7)
                recent_loss_window.clear()
                running_loss_sum = 0.0
                running_loss_count = 0
                step = rolled_back_step
                nan_rollback_count += 1
                print(
                    f"step {step}: NaN at {step + 1}, restored last_good, "
                    f"LR → {optimizer.param_groups[0]['lr']:.2e} "
                    f"(rollback {nan_rollback_count}/{max_rollback_attempts})"
                )
                continue
            scheduler.step()
            running_loss_sum += result.loss_value
            running_loss_count += 1
            recent_loss_window.append(result.loss_value)
            if len(recent_loss_window) > 50:
                recent_loss_window.pop(0)
            step += 1

            if step % 25 == 0:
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
                eval_loss, evaluated_batches = evaluate_fractal(
                    fractal_model, embedding, eval_loader, device,
                    max_batches=eval_max_batches,
                )
                print(
                    f"  [eval @ {step}] loss={eval_loss:.4f} "
                    f"ppl={math.exp(eval_loss):.2f} batches={evaluated_batches}"
                )

            if step % checkpoint_every == 0:
                snapshot_directory = os.path.join(
                    checkpoint_directory, f"step_{step}"
                )
                save_fractal_checkpoint(
                    snapshot_directory, fractal_model, embedding, config
                )
                save_training_state(snapshot_directory, optimizer, step, scheduler=scheduler)
                save_fractal_checkpoint(
                    last_good_directory, fractal_model, embedding, config
                )
                save_training_state(last_good_directory, optimizer, step, scheduler=scheduler)
                print(f"checkpoint → {snapshot_directory}")
                if drive_mirror_directory is not None:
                    mirror_to_drive(
                        snapshot_directory,
                        os.path.join(drive_mirror_directory, "latest"),
                    )
                prune_local_snapshots(checkpoint_directory, keep_last_local)

    final_directory = os.path.join(checkpoint_directory, "final")
    save_fractal_checkpoint(final_directory, fractal_model, embedding, config)
    save_training_state(final_directory, optimizer, step, scheduler=scheduler)
    print(f"training complete; final checkpoint → {final_directory}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--checkpoint-dir", default="out/phase1_fractal")
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunks-per-window", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--slot-dimension", type=int, default=1024)
    parser.add_argument("--slot-count", type=int, default=8)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--initialization-scale", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--eval-fraction", type=float, default=0.02)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-max-batches", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "mps", "cuda"]
    )
    parser.add_argument("--drive-mirror-dir", default=None)
    parser.add_argument("--keep-last-local", type=int, default=2)
    parser.add_argument(
        "--separate-outer-inner", action="store_true",
        help="Use independent outer/inner HIRPA weights (default: shared)",
    )
    parser.add_argument(
        "--warm-start-weights-only", action="store_true",
        help="Load weights from --resume-from but start optimizer/scheduler/step fresh",
    )
    arguments = parser.parse_args()

    train_phase1_fractal(
        corpus_path=arguments.corpus,
        checkpoint_directory=arguments.checkpoint_dir,
        resume_from_directory=arguments.resume_from,
        max_steps=arguments.max_steps,
        batch_size=arguments.batch_size,
        chunks_per_window=arguments.chunks_per_window,
        chunk_size=arguments.chunk_size,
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
        share_outer_inner=not arguments.separate_outer_inner,
        warm_start_weights_only=arguments.warm_start_weights_only,
    )


if __name__ == "__main__":
    main()
