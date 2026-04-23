"""RunPod Serverless dispatcher — equivalent of the Modal remote fns.

One worker process, repeatedly calls `handler(job)`. The job payload's
`action` field routes to one of our training/eval/sample subprocesses.

Returns the subprocess stdout/stderr (truncated) so the caller can see
what happened. For long-running actions (training), the worker stays
busy for the whole job duration — RunPod's job timeout (default 1h,
configurable up to 24h) bounds this.

Job payload schema:
    {
      "input": {
        "action": "train" | "eval" | "sample" | "warm_start" | "d_sanity",
        ...action-specific fields...
      }
    }
"""

from __future__ import annotations

import os
import subprocess

import runpod


VOLUME_ROOT = "/runpod-volume"


def _ensure_volume() -> None:
    if not os.path.isdir(VOLUME_ROOT):
        raise RuntimeError(
            f"Network Volume not mounted at {VOLUME_ROOT}. "
            "Attach the volume in the RunPod endpoint configuration."
        )


def _run_subprocess(command: list[str]) -> dict:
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


def action_train(arguments: dict) -> dict:
    corpus_path = os.path.join(VOLUME_ROOT, arguments["corpus_in_volume"])
    run_subdir = arguments.get("run_subdir", "phase1_fractal")
    local_checkpoint_dir = os.path.join(VOLUME_ROOT, run_subdir, "scratch")
    mirror_dir = os.path.join(VOLUME_ROOT, run_subdir)
    latest_snapshot = os.path.join(mirror_dir, "latest")

    if arguments.get("fresh_start"):
        import shutil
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


def action_eval(arguments: dict) -> dict:
    checkpoint = os.path.join(VOLUME_ROOT, arguments["checkpoint_subdir"])
    corpus = os.path.join(VOLUME_ROOT, arguments["corpus_in_volume"])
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


def action_sample(arguments: dict) -> dict:
    checkpoint = os.path.join(VOLUME_ROOT, arguments["checkpoint_subdir"])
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


def action_warm_start(arguments: dict) -> dict:
    import shutil
    source = os.path.join(VOLUME_ROOT, arguments["source_subdir"])
    destination = os.path.join(VOLUME_ROOT, arguments["destination_subdir"])
    if not os.path.exists(source):
        return {"error": f"source missing: {source}"}
    if os.path.exists(destination):
        shutil.rmtree(destination)
    os.makedirs(os.path.dirname(destination) or "/", exist_ok=True)
    shutil.copytree(source, destination)
    return {"message": f"copied {source} → {destination}"}


def action_d_sanity(arguments: dict) -> dict:
    checkpoint = os.path.join(VOLUME_ROOT, arguments["checkpoint_subdir"])
    corpus = os.path.join(VOLUME_ROOT, arguments["corpus_in_volume"])
    command = [
        "python", "/app/scripts/d_sanity.py",
        "--checkpoint", checkpoint,
        "--corpus", corpus,
        "--sample-count", str(arguments.get("sample_count", 500)),
        "--steps", str(arguments.get("steps", 1000)),
        "--device", "cuda",
    ]
    return _run_subprocess(command)


ACTION_DISPATCH = {
    "train": action_train,
    "eval": action_eval,
    "sample": action_sample,
    "warm_start": action_warm_start,
    "d_sanity": action_d_sanity,
}


def handler(job: dict) -> dict:
    _ensure_volume()
    payload = job.get("input", {})
    action = payload.get("action")
    if action not in ACTION_DISPATCH:
        return {"error": f"unknown action: {action!r}", "known": list(ACTION_DISPATCH)}
    return ACTION_DISPATCH[action](payload)


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
