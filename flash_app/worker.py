"""HIRPA Flash endpoints — self-bootstrapping from git.

Minimal Flash app: just this file. On first invocation each worker
runs `git clone` of the project repo into `/tmp/hirpa`, then
subprocess-executes the training/eval/sample CLI that lives there.
Adds ~20 s cold-start per fresh worker; warm workers reuse the clone.

This keeps the Flash deploy surface tiny (one .py) and side-steps
Flash's auto-scan of every file in the project root.

Deploy:
    cd flash_app
    flash deploy --exclude torch,torchvision,torchaudio
"""

from __future__ import annotations

import os

from runpod_flash import (
    Endpoint,
    GpuGroup,
    GpuType,
    NetworkVolume,
    PodTemplate,
)


REPO_URL = os.environ.get(
    "HIRPA_REPO_URL", "https://gitlab.com/eastriver/hirpa.git"
)
REPO_BRANCH = os.environ.get("HIRPA_REPO_BRANCH", "main")
REPO_ROOT = "/tmp/hirpa"

VOLUME_ID = os.environ.get("RUNPOD_VOLUME_ID", "")
VOLUME = NetworkVolume(id=VOLUME_ID) if VOLUME_ID else None

_DEPLOY_ENV: dict = {}


def _ensure_repo() -> str:
    import subprocess

    if not os.path.isdir(os.path.join(REPO_ROOT, ".git")):
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", REPO_BRANCH,
             REPO_URL, REPO_ROOT],
            check=True,
        )
    else:
        subprocess.run(
            ["git", "-C", REPO_ROOT, "fetch", "--depth", "1",
             "origin", REPO_BRANCH],
            check=True,
        )
        subprocess.run(
            ["git", "-C", REPO_ROOT, "reset", "--hard",
             f"origin/{REPO_BRANCH}"],
            check=True,
        )
    return REPO_ROOT


def _run_subprocess(command: list[str]) -> dict:
    """Subprocess with the Python that hosts the Flash worker (so the
    child sees the same deps Flash installed via `dependencies=`)."""
    import subprocess
    import sys

    if command and command[0] == "python":
        command = [sys.executable, *command[1:]]

    env = {**os.environ, "PYTHONPATH": REPO_ROOT}
    completed = subprocess.run(
        command, env=env, capture_output=True, text=True, check=False,
    )
    tail_limit = 20_000
    return {
        "returncode": completed.returncode,
        "stdout": completed.stdout[-tail_limit:],
        "stderr": completed.stderr[-tail_limit:],
    }


# GPU inventory in EU-RO-1 is volatile; allow any of the 24 GB Ampere
# cards (3090 / A5000 / L4) and also accept the 32 GB 5090 so the
# worker starts whenever RunPod has something. Order in the list =
# cheaper-first preference where Flash honours it.
_COMMON_GPU = dict(
    gpu=[
        GpuType.NVIDIA_GEFORCE_RTX_3090,
        GpuType.NVIDIA_RTX_A5000,
        GpuType.NVIDIA_L4,
        GpuType.NVIDIA_GEFORCE_RTX_5090,
    ],
    workers=(0, 1),
    idle_timeout=60,
    dependencies=["safetensors", "numpy", "packaging"],
    template=PodTemplate(containerDiskInGb=20),
    volume=VOLUME,
    env=_DEPLOY_ENV,
    execution_timeout_ms=21_600_000,
)


@Endpoint(name="hirpa-train", **_COMMON_GPU)
def train(arguments: dict) -> dict:
    import os
    import shutil

    repo_root = _ensure_repo()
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
        "python", f"{repo_root}/scripts/train_phase1_fractal.py",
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


@Endpoint(name="hirpa-eval", **_COMMON_GPU)
def evaluate(arguments: dict) -> dict:
    import os

    repo_root = _ensure_repo()
    volume_root = "/runpod-volume"
    checkpoint = os.path.join(volume_root, arguments["checkpoint_subdir"])
    corpus = os.path.join(volume_root, arguments["corpus_in_volume"])
    command = [
        "python", f"{repo_root}/scripts/eval_fractal.py",
        "--checkpoint", checkpoint,
        "--corpus", corpus,
        "--chunks-per-window", str(arguments.get("chunks_per_window", 8)),
        "--chunk-size", str(arguments.get("chunk_size", 8)),
        "--batch-size", str(arguments.get("batch_size", 4)),
        "--max-batches", str(arguments.get("max_batches", 20)),
        "--device", "cuda",
    ]
    return _run_subprocess(command)


@Endpoint(name="hirpa-sample", **_COMMON_GPU)
def sample(arguments: dict) -> dict:
    import os

    repo_root = _ensure_repo()
    volume_root = "/runpod-volume"
    checkpoint = os.path.join(volume_root, arguments["checkpoint_subdir"])
    command = [
        "python", f"{repo_root}/scripts/infer_fractal.py",
        "--checkpoint", checkpoint,
        "--prompt", arguments.get("prompt", "Once upon a time"),
        "--max-chunks", str(arguments.get("max_chunks", 16)),
        "--chunk-size", str(arguments.get("chunk_size", 8)),
        "--temperature", str(arguments.get("temperature", 0.8)),
        "--top-k", str(arguments.get("top_k", 40)),
        "--device", "cuda",
    ]
    return _run_subprocess(command)


@Endpoint(name="hirpa-warm-start", cpu="cpu3c-2-4", volume=VOLUME,
          env=_DEPLOY_ENV)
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


@Endpoint(name="hirpa-diag", cpu="cpu3c-1-2", env=_DEPLOY_ENV)
def diag(arguments: dict) -> dict:
    """One-shot debug: report selected env vars + repo URL the worker sees."""
    import os
    token = os.environ.get("GITLAB_HIRPA_TOKEN", "")
    return {
        "has_token": bool(token),
        "token_prefix": (token[:8] + "...") if token else "",
        "repo_url_masked": REPO_URL.replace(token, "***") if token else REPO_URL,
        "runpod_volume_id": os.environ.get("RUNPOD_VOLUME_ID", ""),
    }


@Endpoint(name="hirpa-seed-corpus", cpu="cpu3c-4-8", volume=VOLUME,
          env=_DEPLOY_ENV, execution_timeout_ms=3_600_000)
def seed_corpus(arguments: dict) -> dict:
    """One-off endpoint that downloads + mixes the corpus straight into
    the Network Volume. Run once to populate /runpod-volume/corpus/.
    Subsequent runs can opt to skip via arguments['skip_if_exists']."""
    import os
    import subprocess

    import sys
    repo_root = _ensure_repo()
    volume_root = "/runpod-volume"
    output_path = os.path.join(
        volume_root, arguments.get("output_rel_path", "corpus/phase1_v2.txt"),
    )
    if arguments.get("skip_if_exists") and os.path.exists(output_path):
        return {"status": "exists", "path": output_path}

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    tinystories_dir = "/tmp/tinystories_download"
    os.makedirs(tinystories_dir, exist_ok=True)

    subprocess.run([
        sys.executable, f"{repo_root}/scripts/download_real_corpora.py",
        "--output-dir", tinystories_dir,
        "--max-docs-per-language",
        str(arguments.get("max_docs", 50000)),
        "--max-bytes", str(arguments.get("max_bytes", 200_000_000)),
        "--use-train-split",
    ], check=True)

    subprocess.run([
        sys.executable, f"{repo_root}/scripts/download_dictionary.py",
        "--output", f"{tinystories_dir}/webster_1913.json",
    ], check=True)

    subprocess.run([
        sys.executable, f"{repo_root}/scripts/build_dictionary_corpus.py",
        "--dictionary", f"{tinystories_dir}/webster_1913.json",
        "--output", f"{tinystories_dir}/dictionary.txt",
    ], check=True)

    verifiable_path = f"{tinystories_dir}/verifiable.txt"
    # Skip verifiable (requires Mojo). Leave empty placeholder so
    # build_openrouter_corpus doesn't choke.
    with open(verifiable_path, "w") as file_handle:
        file_handle.write("# placeholder — verifiable tasks require Mojo\n")

    subprocess.run([
        sys.executable, f"{repo_root}/scripts/build_openrouter_corpus.py",
        "--prose", f"{tinystories_dir}/en.txt",
        "--verifiable", verifiable_path,
        "--dictionary", f"{tinystories_dir}/dictionary.txt",
        "--prose-weight", "3",
        "--verifiable-weight", "2",
        "--dictionary-weight", "3",
        "--output", output_path,
    ], check=True)

    return {"status": "ok", "path": output_path,
            "size_bytes": os.path.getsize(output_path)}


@Endpoint(name="hirpa-d-sanity", **_COMMON_GPU)
def d_sanity(arguments: dict) -> dict:
    import os

    repo_root = _ensure_repo()
    volume_root = "/runpod-volume"
    checkpoint = os.path.join(volume_root, arguments["checkpoint_subdir"])
    corpus = os.path.join(volume_root, arguments["corpus_in_volume"])
    command = [
        "python", f"{repo_root}/scripts/d_sanity.py",
        "--checkpoint", checkpoint,
        "--corpus", corpus,
        "--sample-count", str(arguments.get("sample_count", 500)),
        "--steps", str(arguments.get("steps", 1000)),
        "--device", "cuda",
    ]
    return _run_subprocess(command)
