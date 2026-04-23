"""HIRPA Flash endpoints — Modal/Docker replacement.

One @Endpoint per action (train / eval / sample / warm_start /
d_sanity). Each one is a thin wrapper around the existing scripts,
which Flash bundles into the worker image automatically.

Imports live INSIDE the functions (Flash requirement), and we share
a Network Volume across all endpoints so checkpoints persist between
invocations.

Usage:
    pixi run -e train flash login            # one-time, opens browser
    pixi run -e train flash deploy           # builds + deploys all endpoints
    pixi run -e train flash undeploy         # removes them when done
"""

from __future__ import annotations

import os

from runpod_flash import (
    Endpoint,
    GpuType,
    NetworkVolume,
    PodTemplate,
)


# Volume ID comes from env so the worker file is generic — set it in
# `.env` or export in your shell before `flash deploy`.
VOLUME_ID = os.environ.get("RUNPOD_VOLUME_ID", "")
VOLUME = NetworkVolume(id=VOLUME_ID) if VOLUME_ID else None


def _run_subprocess(command: list[str]) -> dict:
    import os
    import subprocess

    env = {**os.environ, "PYTHONPATH": "/app"}
    completed = subprocess.run(
        command, env=env, capture_output=True, text=True, check=False,
    )
    tail_limit = 20_000
    return {
        "returncode": completed.returncode,
        "stdout": completed.stdout[-tail_limit:],
        "stderr": completed.stderr[-tail_limit:],
    }


_COMMON_CONFIG = dict(
    gpu=GpuType.NVIDIA_GEFORCE_RTX_3090,
    workers=(0, 1),
    idle_timeout=60,
    dependencies=["safetensors", "numpy", "packaging"],
    template=PodTemplate(containerDiskInGb=20),
    volume=VOLUME,
    execution_timeout_ms=21_600_000,  # 6h — enough for 10K-step training
)


@Endpoint(name="hirpa-train", **_COMMON_CONFIG)
def train(arguments: dict) -> dict:
    import os
    import shutil

    volume_root = "/runpod-volume"
    corpus_path = os.path.join(volume_root, arguments["corpus_in_volume"])
    run_subdir = arguments.get("run_subdir", "phase1_fractal")
    local_checkpoint_dir = os.path.join(volume_root, run_subdir, "scratch")
    mirror_dir = os.path.join(volume_root, run_subdir)
    latest_snapshot = os.path.join(mirror_dir, "latest")

    if arguments.get("fresh_start"):
        if os.path.exists(local_checkpoint_dir):
            shutil.rmtree(local_checkpoint_dir)
        if os.path.exists(latest_snapshot):
            shutil.rmtree(latest_snapshot)
    os.makedirs(local_checkpoint_dir, exist_ok=True)

    resume_from = latest_snapshot if os.path.exists(latest_snapshot) else None

    command = [
        "python", "/app/scripts/train_phase1_fractal.py",
        "--corpus", corpus_path,
        "--checkpoint-dir", local_checkpoint_dir,
        "--drive-mirror-dir", mirror_dir,
        "--keep-last-local", "2",
        "--max-steps", str(arguments["max_steps"]),
        "--batch-size", str(arguments.get("batch_size", 4)),
        "--chunks-per-window", str(arguments.get("chunks_per_window", 8)),
        "--chunk-size", str(arguments.get("chunk_size", 8)),
        "--slot-dimension", str(arguments.get("slot_dimension", 1024)),
        "--slot-count", str(arguments.get("slot_count", 8)),
        "--vocab-size", str(arguments.get("vocab_size", 34500)),
        "--initialization-scale", str(arguments.get("initialization_scale", 0.05)),
        "--learning-rate", str(arguments.get("learning_rate", 3e-5)),
        "--warmup-steps", str(arguments.get("warmup_steps", 200)),
        "--eval-every", str(arguments.get("eval_every", 250)),
        "--checkpoint-every", str(arguments.get("checkpoint_every", 250)),
        "--device", "cuda",
    ]
    if resume_from is not None:
        command.extend(["--resume-from", resume_from])
    if arguments.get("separate_outer_inner", True):
        command.append("--separate-outer-inner")
    if arguments.get("warm_start_weights_only"):
        command.append("--warm-start-weights-only")
    return _run_subprocess(command)


@Endpoint(name="hirpa-eval", **_COMMON_CONFIG)
def evaluate(arguments: dict) -> dict:
    import os

    volume_root = "/runpod-volume"
    checkpoint = os.path.join(volume_root, arguments["checkpoint_subdir"])
    corpus = os.path.join(volume_root, arguments["corpus_in_volume"])
    command = [
        "python", "/app/scripts/eval_fractal.py",
        "--checkpoint", checkpoint,
        "--corpus", corpus,
        "--chunks-per-window", str(arguments.get("chunks_per_window", 8)),
        "--chunk-size", str(arguments.get("chunk_size", 8)),
        "--batch-size", str(arguments.get("batch_size", 4)),
        "--max-batches", str(arguments.get("max_batches", 20)),
        "--device", "cuda",
    ]
    return _run_subprocess(command)


@Endpoint(name="hirpa-sample", **_COMMON_CONFIG)
def sample(arguments: dict) -> dict:
    import os

    volume_root = "/runpod-volume"
    checkpoint = os.path.join(volume_root, arguments["checkpoint_subdir"])
    command = [
        "python", "/app/scripts/infer_fractal.py",
        "--checkpoint", checkpoint,
        "--prompt", arguments.get("prompt", "Once upon a time"),
        "--max-chunks", str(arguments.get("max_chunks", 16)),
        "--chunk-size", str(arguments.get("chunk_size", 8)),
        "--temperature", str(arguments.get("temperature", 0.8)),
        "--top-k", str(arguments.get("top_k", 40)),
        "--device", "cuda",
    ]
    return _run_subprocess(command)


@Endpoint(name="hirpa-warm-start", cpu="cpu3c-2-4", volume=VOLUME)
def warm_start(arguments: dict) -> dict:
    import os
    import shutil

    volume_root = "/runpod-volume"
    source = os.path.join(volume_root, arguments["source_subdir"])
    destination = os.path.join(volume_root, arguments["destination_subdir"])
    if not os.path.exists(source):
        return {"error": f"source missing: {source}"}
    if os.path.exists(destination):
        shutil.rmtree(destination)
    os.makedirs(os.path.dirname(destination) or "/", exist_ok=True)
    shutil.copytree(source, destination)
    return {"message": f"copied {source} → {destination}"}


@Endpoint(name="hirpa-d-sanity", **_COMMON_CONFIG)
def d_sanity(arguments: dict) -> dict:
    import os

    volume_root = "/runpod-volume"
    checkpoint = os.path.join(volume_root, arguments["checkpoint_subdir"])
    corpus = os.path.join(volume_root, arguments["corpus_in_volume"])
    command = [
        "python", "/app/scripts/d_sanity.py",
        "--checkpoint", checkpoint,
        "--corpus", corpus,
        "--sample-count", str(arguments.get("sample_count", 500)),
        "--steps", str(arguments.get("steps", 1000)),
        "--device", "cuda",
    ]
    return _run_subprocess(command)
