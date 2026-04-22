"""Modal entrypoint for the chunked Phase 1.5 training loop.

Same Volume / image setup as `modal_train_phase1.py` but dispatches
to `scripts/train_phase1_chunked.py` — each forward predicts a K-char
chunk in parallel, so total forwards per window drop by a factor of
`chunk_size`.

Usage:
    modal run scripts/modal_train_phase1_chunked.py
    modal run scripts/modal_train_phase1_chunked.py --chunk-size 16 --max-steps 3000
"""

from __future__ import annotations

import modal


app = modal.App("hirpa-phase1-chunked")

_IGNORE_PATTERNS = [
    ".pixi/**",
    ".git/**",
    "out/**",
    "data/tokenized/**",
    "data/real/**",
    ".venv/**",
    "__mojocache__/**",
    "**/__pycache__/**",
    "*.pyc",
    ".DS_Store",
    "notebooks/**",
]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.4.1", "numpy", "safetensors", "packaging")
    .add_local_dir(
        ".", remote_path="/app", copy=True, ignore=_IGNORE_PATTERNS
    )
)

checkpoint_volume = modal.Volume.from_name(
    "hirpa-checkpoints", create_if_missing=True
)


@app.function(
    image=image,
    gpu="a10g",
    timeout=3600,
    volumes={"/vol": checkpoint_volume},
)
def train_phase1_chunked_remote(
    max_steps: int = 2000,
    batch_size: int = 16,
    chunks_per_window: int = 16,
    chunk_size: int = 8,
    slot_dimension: int = 1024,
    slot_count: int = 8,
    vocab_size: int = 34500,
    initialization_scale: float = 0.05,
    learning_rate: float = 3e-4,
    warmup_steps: int = 200,
    eval_every: int = 250,
    checkpoint_every: int = 500,
    max_docs: int = 5000,
    fresh_start: bool = False,
) -> None:
    import os
    import shutil
    import subprocess

    os.makedirs("/app/data/real", exist_ok=True)
    corpus_path = "/app/data/real/en.txt"
    if not os.path.exists(corpus_path):
        subprocess.run([
            "python", "/app/scripts/download_real_corpora.py",
            "--output-dir", "/app/data/real",
            "--max-docs-per-language", str(max_docs),
        ], check=True)

    local_checkpoint_dir = "/vol/phase1_chunked/scratch"
    mirror_dir = "/vol/phase1_chunked"
    os.makedirs(local_checkpoint_dir, exist_ok=True)

    latest_snapshot = os.path.join(mirror_dir, "latest")
    if fresh_start and os.path.exists(latest_snapshot):
        shutil.rmtree(latest_snapshot)
    resume_from = latest_snapshot if os.path.exists(latest_snapshot) else None

    command = [
        "python", "/app/scripts/train_phase1_chunked.py",
        "--corpus", corpus_path,
        "--checkpoint-dir", local_checkpoint_dir,
        "--drive-mirror-dir", mirror_dir,
        "--keep-last-local", "2",
        "--max-steps", str(max_steps),
        "--batch-size", str(batch_size),
        "--chunks-per-window", str(chunks_per_window),
        "--chunk-size", str(chunk_size),
        "--slot-dimension", str(slot_dimension),
        "--slot-count", str(slot_count),
        "--vocab-size", str(vocab_size),
        "--initialization-scale", str(initialization_scale),
        "--learning-rate", str(learning_rate),
        "--warmup-steps", str(warmup_steps),
        "--eval-every", str(eval_every),
        "--checkpoint-every", str(checkpoint_every),
        "--device", "cuda",
    ]
    if resume_from is not None:
        command.extend(["--resume-from", resume_from])

    subprocess_env = {**os.environ, "PYTHONPATH": "/app"}
    subprocess.run(command, check=True, env=subprocess_env)
    checkpoint_volume.commit()


@app.local_entrypoint()
def main(
    gpu: str = "a10g",
    max_steps: int = 2000,
    batch_size: int = 16,
    chunks_per_window: int = 16,
    chunk_size: int = 8,
    slot_dimension: int = 1024,
    vocab_size: int = 34500,
    initialization_scale: float = 0.05,
    learning_rate: float = 3e-4,
    fresh_start: bool = False,
) -> None:
    kwargs = {
        "max_steps": max_steps,
        "batch_size": batch_size,
        "chunks_per_window": chunks_per_window,
        "chunk_size": chunk_size,
        "slot_dimension": slot_dimension,
        "vocab_size": vocab_size,
        "initialization_scale": initialization_scale,
        "learning_rate": learning_rate,
        "fresh_start": fresh_start,
    }
    if gpu != "a10g":
        train_phase1_chunked_remote.with_options(gpu=gpu).remote(**kwargs)
    else:
        train_phase1_chunked_remote.remote(**kwargs)
