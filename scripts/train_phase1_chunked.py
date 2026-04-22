"""Phase 1.5 — chunk-parallel training (K chars per forward).

Same pipeline as `train_phase1.py` but each HIRPA forward predicts a
K-character chunk in parallel instead of the single next character.
Aims to cut BPTT effective depth by a factor of K and speed training
proportionally. See `src/torch_hirpa/chunk_decoder.py`.

Usage:
    pixi run -e train python scripts/train_phase1_chunked.py \\
        --corpus data/real/en.txt \\
        --checkpoint-dir out/phase1_chunked \\
        --chunk-size 8 \\
        --chunks-per-window 16 \\
        --max-steps 3000 \\
        --batch-size 16 \\
        --learning-rate 3e-4 \\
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
from src.torch_hirpa.chunk_decoder import ChunkDecoder
from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.sequence_dataset import (
    ChunkedSlidingWindowDataset,
    collate_chunk_sequences,
)
from src.torch_hirpa.training_step import (
    autoregressive_chunk_training_step,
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


def split_dataset(
    dataset: ChunkedSlidingWindowDataset, eval_fraction: float
) -> tuple[Subset, Subset]:
    total_count = len(dataset)
    eval_count = max(1, int(total_count * eval_fraction))
    train_count = total_count - eval_count
    return (
        Subset(dataset, list(range(0, train_count))),
        Subset(dataset, list(range(train_count, total_count))),
    )


def mirror_to_drive(source: str, destination: str) -> None:
    staging = destination + ".staging"
    if os.path.exists(staging):
        shutil.rmtree(staging)
    shutil.copytree(source, staging)
    if os.path.exists(destination):
        shutil.rmtree(destination)
    os.rename(staging, destination)


def prune_local_snapshots(checkpoint_directory: str, keep_last_n: int) -> None:
    if keep_last_n <= 0:
        return
    snapshot_names = [
        name for name in os.listdir(checkpoint_directory)
        if name.startswith("step_")
    ]
    ordered = sorted(snapshot_names, key=lambda n: int(n.split("_")[1]))
    for stale in ordered[:-keep_last_n]:
        shutil.rmtree(os.path.join(checkpoint_directory, stale))


def evaluate_chunk_perplexity(
    model: BaseHIRPA,
    embedding: TiedCharacterEmbedding,
    chunk_decoder: ChunkDecoder,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[float, int]:
    model.eval()
    embedding.eval()
    chunk_decoder.eval()
    loss_accumulator = 0.0
    batch_counter = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            input_chunks = batch["input_chunks"].to(device)
            target_chunks = batch["target_chunks"].to(device)
            batch_size, chunks_per_window, chunk_size = input_chunks.shape
            slots = torch.zeros(
                batch_size, model.slot_count, model.slot_dimension,
                device=device, dtype=embedding.table.dtype,
            )
            batch_loss = 0.0
            for chunk_index in range(chunks_per_window):
                input_chunk = input_chunks[:, chunk_index, :]
                target_chunk = target_chunks[:, chunk_index, :]
                chunk_embeddings = embedding.table[input_chunk]
                v_0 = chunk_embeddings.mean(dim=1)
                slots, u_0, _p_halt, _h = model(v_0, slots)
                chunk_logits = chunk_decoder(u_0, embedding.table)
                batch_loss += torch.nn.functional.cross_entropy(
                    chunk_logits.reshape(-1, chunk_logits.shape[-1]),
                    target_chunk.reshape(-1),
                ).item()
            loss_accumulator += batch_loss / chunks_per_window
            batch_counter += 1
    model.train()
    embedding.train()
    chunk_decoder.train()
    return loss_accumulator / max(1, batch_counter), batch_counter


def train_phase1_chunked(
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
) -> None:
    device = select_device(device_preference)
    print(f"device: {device}")

    if resume_from_directory is not None:
        with open(os.path.join(resume_from_directory, "config.json")) as file_handle:
            config_data = json.load(file_handle)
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

    model = BaseHIRPA(config).to(device)
    embedding = TiedCharacterEmbedding(
        vocab_size=config.vocab_size,
        slot_dimension=config.slot_dimension,
        initialization_scale=config.initialization_scale,
    ).to(device)
    chunk_decoder = ChunkDecoder(
        slot_dimension=config.slot_dimension,
        chunk_size=chunk_size,
        initialization_scale=config.initialization_scale,
    ).to(device)

    decayed_parameters = []
    undecayed_parameters = []
    named_parameters = (
        list(model.named_parameters())
        + [(f"embedding.{n}", p) for n, p in embedding.named_parameters()]
        + [(f"chunk_decoder.{n}", p) for n, p in chunk_decoder.named_parameters()]
    )
    for _name, parameter in named_parameters:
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

    while step < max_steps:
        for batch in train_loader:
            if step >= max_steps:
                break
            input_chunks = batch["input_chunks"].to(device)
            target_chunks = batch["target_chunks"].to(device)
            result = autoregressive_chunk_training_step(
                model, embedding, chunk_decoder,
                input_chunks, target_chunks,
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
                eval_loss, evaluated_batches = evaluate_chunk_perplexity(
                    model, embedding, chunk_decoder, eval_loader, device,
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--checkpoint-dir", default="out/phase1_chunked")
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunks-per-window", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--slot-dimension", type=int, default=1024)
    parser.add_argument("--slot-count", type=int, default=8)
    parser.add_argument("--vocab-size", type=int, default=34500)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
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
    arguments = parser.parse_args()

    train_phase1_chunked(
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
    )


if __name__ == "__main__":
    main()
