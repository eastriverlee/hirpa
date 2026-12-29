"""Kaggle GPU T4 x2 runner for Option A (Ambient Listening + Live Two-Parent CLS).

Auto-detects the mounted `hirpa-option-a-data` dataset under `/kaggle/input`,
installs `transformers>=5.2.0` + `flash-linear-attention`, downloads public
`eastriver/hirpa-125m-core@clean-pw-nb-xl-fwd-dec-125m-v1`, and runs Stage A1
(canary-gated everyday KO/EN listening) followed by Stage A2 (zero-ghostwriting
live two-parent CLS with balanced KO/EN epistemic replay) across `cuda:0` and `cuda:1`.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _find_dataset_dir() -> Path:
    for candidate in Path("/kaggle/input").rglob("helium_train.jsonl"):
        return candidate.parent
    raise FileNotFoundError("Could not find helium_train.jsonl under /kaggle/input")


def main() -> None:
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    work_root = Path("/kaggle/working")
    repo_dir = work_root / "hirpa"
    init_dir = work_root / "init_125m_xl"
    out_dir = work_root / "option_a_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== [0/4] Hardware Check ===", flush=True)
    subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv"],
        check=True,
    )

    print("=== [1/4] Sync Repo and Install Dependencies ===", flush=True)
    if not (repo_dir / ".git").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/eastriverlee/hirpa.git", str(repo_dir)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(repo_dir), "fetch", "--depth", "1", "origin", "main"], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "reset", "--hard", "origin/main"], check=True)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "--no-cache-dir",
            "--upgrade",
            "transformers>=5.2.0",
            "accelerate",
            "sentence-transformers",
            "safetensors",
            "numpy",
            "einops",
            "huggingface_hub",
            "flash-linear-attention",
        ],
        check=True,
    )

    import torch
    from huggingface_hub import snapshot_download

    gpu_count = torch.cuda.device_count()
    assert gpu_count >= 1, "CUDA GPU unavailable"
    parent_device = "cuda:1" if gpu_count >= 2 else "cuda:0"
    print(f"torch={torch.__version__} gpu_count={gpu_count} parent_device={parent_device}", flush=True)

    print("=== [2/4] Download Public hirpa-125m-core XL Base ===", flush=True)
    snapshot_download(
        repo_id="eastriver/hirpa-125m-core",
        repo_type="model",
        revision="clean-pw-nb-xl-fwd-dec-125m-v1",
        local_dir=str(init_dir),
    )
    data_dir = _find_dataset_dir()
    print(f"DATA_DIR={data_dir}", flush=True)

    print("=== [3/4] Run Option A: Stage A1 Ambient Listening + Stage A2 Live Two-Parent CLS ===", flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_dir)
    cmd = [
        sys.executable,
        str(repo_dir / "scripts" / "run_live_cls_pilot.py"),
        "--init-checkpoint-dir", str(init_dir),
        "--output-dir", str(out_dir),
        "--mirror-train", str(data_dir / "mirror_world_train.jsonl"),
        "--mirror-eval", str(data_dir / "mirror_world_eval.jsonl"),
        "--ambient-heldout", str(data_dir / "helium_heldout.jsonl"),
        "--ambient-train", str(data_dir / "helium_train.jsonl"),
        "--ambient-warmup-rounds", os.environ.get("AMBIENT_WARMUP_ROUNDS", "6"),
        "--ambient-steps-per-round", os.environ.get("AMBIENT_STEPS_PER_ROUND", "512"),
        "--ambient-learning-rate", os.environ.get("AMBIENT_LEARNING_RATE", "2e-5"),
        "--decision-train", str(data_dir / "decision_train.jsonl"),
        "--decision-ood", str(data_dir / "decision_eval_ood.jsonl"),
        "--empty-ood", str(data_dir / "empty_shelf_eval_ood.jsonl"),
        "--pw-eval", str(data_dir / "proofwriter_nb_fwd_eval.jsonl"),
        "--pw-eval-limit", "180",
        "--rc-eval-count", "32",
        "--parent1-model", "google/gemma-4-E2B-it",
        "--parent2-model", "Qwen/Qwen3.5-0.8B",
        "--embedder-model", "google/embeddinggemma-2",
        "--cycles", os.environ.get("CLS_CYCLES", "6"),
        "--episodes-per-cycle", "64",
        "--overhear-dialogues", "32",
        "--parent-batch-size", "8",
        "--rollouts-k", "2",
        "--sleep-steps", "288",
        "--grad-accum", "8",
        "--learning-rate", "2e-5",
        "--kl-beta", "0.25",
        "--ema-tau", "0.2",
        "--max-drop", "0.025",
        "--device", "cuda:0",
        "--parent-device", parent_device,
        "--amp-dtype", os.environ.get("AMP_DTYPE", "auto"),
        "--parent-dtype", os.environ.get("PARENT_DTYPE", "auto"),
    ]
    subprocess.run(cmd, cwd=str(repo_dir), env=env, check=True)
    print("=== [4/4] KAGGLE_OPTION_A_DONE ===", flush=True)


if __name__ == "__main__":
    main()
