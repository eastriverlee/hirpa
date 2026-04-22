"""Modal entrypoint for HIRPA Phase 1 training.

Wraps `scripts/train_phase1.py` as a Modal function so the whole loop
runs on a cloud GPU via `modal run scripts/modal_train_phase1.py`
instead of a Colab browser session. Checkpoints persist in a Modal
Volume that survives function exits, so subsequent runs resume
automatically from the latest snapshot without re-uploading anything.

Setup (one-time):
    pip install modal
    modal token new        # browser auth, saves to ~/.modal.toml

Usage:
    # Smoke — A10G is cheap (~$0.60/hr), enough for 5K-step dry run
    modal run scripts/modal_train_phase1.py

    # Longer run on A100, override steps via CLI arg
    modal run scripts/modal_train_phase1.py --gpu a100 --max-steps 20000

    # Watch Modal's log stream live in terminal while it runs
    modal run --detach scripts/modal_train_phase1.py
    modal logs -f hirpa-phase1

Checkpoints are committed to a named Volume `hirpa-checkpoints`.
Browse / download via:
    modal volume ls hirpa-checkpoints
    modal volume get hirpa-checkpoints /phase1/latest ./local_copy
"""

from __future__ import annotations

import modal


app = modal.App("hirpa-phase1")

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
def train_phase1_remote(
    max_steps: int = 5000,
    batch_size: int = 16,
    window_length: int = 16,
    slot_dimension: int = 1024,
    slot_count: int = 8,
    vocab_size: int = 34500,
    initialization_scale: float = 0.05,
    learning_rate: float = 5e-5,
    warmup_steps: int = 300,
    eval_every: int = 500,
    checkpoint_every: int = 500,
    max_docs: int = 5000,
    fresh_start: bool = False,
) -> None:
    import os
    import subprocess

    os.makedirs("/app/data/real", exist_ok=True)
    corpus_path = "/app/data/real/en.txt"
    if not os.path.exists(corpus_path):
        subprocess.run([
            "python", "/app/scripts/download_real_corpora.py",
            "--output-dir", "/app/data/real",
            "--max-docs-per-language", str(max_docs),
        ], check=True)

    local_checkpoint_dir = "/vol/phase1/scratch"
    mirror_dir = "/vol/phase1"
    os.makedirs(local_checkpoint_dir, exist_ok=True)

    latest_snapshot = os.path.join(mirror_dir, "latest")
    if fresh_start and os.path.exists(latest_snapshot):
        import shutil
        shutil.rmtree(latest_snapshot)
    resume_from = latest_snapshot if os.path.exists(latest_snapshot) else None

    command = [
        "python", "/app/scripts/train_phase1.py",
        "--corpus", corpus_path,
        "--checkpoint-dir", local_checkpoint_dir,
        "--drive-mirror-dir", mirror_dir,
        "--keep-last-local", "2",
        "--max-steps", str(max_steps),
        "--batch-size", str(batch_size),
        "--window-length", str(window_length),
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
    max_steps: int = 5000,
    batch_size: int = 16,
    learning_rate: float = 5e-5,
    slot_dimension: int = 1024,
    vocab_size: int = 34500,
    initialization_scale: float = 0.05,
    window_length: int = 16,
    fresh_start: bool = False,
) -> None:
    kwargs = {
        "max_steps": max_steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "slot_dimension": slot_dimension,
        "vocab_size": vocab_size,
        "initialization_scale": initialization_scale,
        "window_length": window_length,
        "fresh_start": fresh_start,
    }
    if gpu != "a10g":
        train_phase1_remote.with_options(gpu=gpu).remote(**kwargs)
    else:
        train_phase1_remote.remote(**kwargs)
