"""Modal launcher for Path A (HIRPA v2), Path B (3:1 Hybrid), and Path C (Muse 1.5).

Usage (requires `modal setup` and credits):
    modal run scripts/modal_train_cognitive_core.py --task ablation
    modal run scripts/modal_train_cognitive_core.py --task muse-c1
"""

from __future__ import annotations

import modal

app = modal.App("hirpa-cognitive-core")

ablation_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.5", "safetensors")
    .add_local_dir("src", remote_path="/app/src", ignore=["**/__pycache__/**"])
    .add_local_dir("scripts", remote_path="/app/scripts", ignore=["**/__pycache__/**"])
)

muse_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.5", "transformers>=4.48", "accelerate", "safetensors", "huggingface_hub")
    .add_local_dir("src", remote_path="/app/src", ignore=["**/__pycache__/**"])
    .add_local_dir("scripts", remote_path="/app/scripts", ignore=["**/__pycache__/**"])
)


def _stream_command(command: list[str]) -> str:
    import os
    import subprocess

    environment = {**os.environ, "PYTHONPATH": "/app", "PYTHONUNBUFFERED": "1"}
    lines: list[str] = []
    with subprocess.Popen(
        command,
        cwd="/app",
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line)
        return_code = process.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, command)
    return "".join(lines)


@app.function(image=ablation_image, gpu="L4", timeout=3600)
def run_l4_ablation(
    steps: int = 400,
    batch_size: int = 16,
    dimension: int = 256,
    distractor_chars: int = 128,
    arms: str = "",
) -> str:
    import sys

    command = [
        sys.executable,
        "/app/scripts/run_core_ablation.py",
        "--steps", str(steps),
        "--batch-size", str(batch_size),
        "--dimension", str(dimension),
        "--distractor-chars", str(distractor_chars),
        "--device", "cuda",
    ]
    if arms:
        command.extend(["--arms", arms])
    return _stream_command(command)


@app.function(image=muse_image, gpu="A100-80GB", timeout=7200)
def run_muse_c1(
    model_id: str = "meta-models/Muse-Glimmer-1.5-30B",
    keep_ratio: float = 0.30,
    sample_layers: str = "0,3,15,27,39,51",
) -> str:
    import sys

    command = [
        sys.executable,
        "/app/scripts/analyze_muse_glimmer.py",
        "--model-id", model_id,
        "--keep-ratio", str(keep_ratio),
        "--sample-layers", sample_layers,
        "--output-json", "/tmp/muse_c1_report.json",
    ]
    return _stream_command(command)


@app.function(image=ablation_image, gpu="L4", timeout=3600)
def run_l4_pipeline(
    pipeline_arm: str = "hirpa_v2_pure_dn_patch",
    dimension: int = 256,
    stage1_steps: int = 300,
    stage2_steps: int = 300,
    stage3_steps: int = 12,
    batch_size: int = 16,
    distractor_chars: int = 128,
) -> str:
    import sys

    command = [
        sys.executable,
        "/app/scripts/run_core_ablation.py",
        "--pipeline",
        "--pipeline-arm", pipeline_arm,
        "--dimension", str(dimension),
        "--stage1-steps", str(stage1_steps),
        "--stage2-steps", str(stage2_steps),
        "--stage3-steps", str(stage3_steps),
        "--batch-size", str(batch_size),
        "--distractor-chars", str(distractor_chars),
        "--device", "cuda",
    ]
    return _stream_command(command)


@app.function(image=ablation_image, gpu="L4", timeout=5400)
def run_l4_jepa_and_nonce(
    jepa_steps: int = 500,
    nonce_steps: int = 800,
    dimension: int = 256,
    eval_count: int = 128,
    seeds: str = "42,43",
    jepa_weight: float = 0.25,
    jepa_arms: str = "",
    nonce_arms: str = "",
    skip_jepa: bool = False,
    skip_nonce: bool = False,
) -> str:
    import sys

    command = [
        sys.executable,
        "/app/scripts/run_jepa_and_nonce.py",
        "--jepa-steps", str(jepa_steps),
        "--nonce-steps", str(nonce_steps),
        "--dimension", str(dimension),
        "--eval-count", str(eval_count),
        "--seeds", seeds,
        "--jepa-weight", str(jepa_weight),
        "--device", "cuda",
    ]
    if jepa_arms:
        command.extend(["--jepa-arms", jepa_arms])
    if nonce_arms:
        command.extend(["--nonce-arms", nonce_arms])
    if skip_jepa:
        command.append("--skip-jepa")
    if skip_nonce:
        command.append("--skip-nonce")
    return _stream_command(command)


@app.local_entrypoint()
def main(
    task: str = "ablation",
    steps: int = 400,
    dimension: int = 256,
    distractor_chars: int = 128,
    arms: str = "",
    pipeline_arm: str = "hirpa_v2_pure_dn_patch",
    jepa_steps: int = 500,
    nonce_steps: int = 800,
    eval_count: int = 128,
    seeds: str = "42,43",
    jepa_weight: float = 0.25,
    jepa_arms: str = "",
    nonce_arms: str = "",
    skip_jepa: bool = False,
    skip_nonce: bool = False,
) -> None:
    if task == "ablation":
        print(
            run_l4_ablation.remote(
                steps=steps,
                dimension=dimension,
                distractor_chars=distractor_chars,
                arms=arms,
            )
        )
    elif task == "pipeline":
        print(
            run_l4_pipeline.remote(
                pipeline_arm=pipeline_arm,
                dimension=dimension,
                distractor_chars=distractor_chars,
            )
        )
    elif task == "jepa-and-nonce":
        print(
            run_l4_jepa_and_nonce.remote(
                jepa_steps=jepa_steps,
                nonce_steps=nonce_steps,
                dimension=dimension,
                eval_count=eval_count,
                seeds=seeds,
                jepa_weight=jepa_weight,
                jepa_arms=jepa_arms,
                nonce_arms=nonce_arms,
                skip_jepa=skip_jepa,
                skip_nonce=skip_nonce,
            )
        )
    elif task == "muse-c1":
        print(run_muse_c1.remote())
    else:
        raise ValueError(
            f"Unknown task: {task!r} (expected 'ablation', 'pipeline', 'jepa-and-nonce', or 'muse-c1')"
        )
