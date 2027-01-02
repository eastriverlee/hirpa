"""Kaggle GPU T4 x2 runner for Option A v2 (Everyday Ambient Listening + System-1 Dopamine CLS).

Mounts `hirpa-option-a-data` (`everyday_bilingual_train.jsonl`, 27.6 MB balanced KO/EN)
and `hirpa-ambient-r6-ckpt` (latest promoted ambient checkpoint) directly from `/kaggle/input`
with zero secrets, splits `hirpa-125m-core` on `cuda:0` (`fp16`) and
`Gemma 4 E2B-it` (`bf16`) + `Qwen/Qwen3-0.6B` (`fp16`) + `Qwen/Qwen3-0.6B-Base` (`fp16`) on `cuda:1`.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _find_input_file(filename: str) -> Path | None:
    for candidate in Path("/kaggle/input").rglob(filename):
        return candidate
    return None


def main() -> None:
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    work_root = Path("/kaggle/working")
    repo_dir = Path("/tmp/hirpa")
    out_dir = work_root / "option_a_v2_out"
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
            "transformers>=5.17.0",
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

    print("=== [2/4] Locate Mounted Datasets & Resume Checkpoint ===", flush=True)
    ambient_train_file = _find_input_file("everyday_bilingual_train.jsonl") or _find_input_file("helium_train.jsonl")
    assert ambient_train_file is not None, "Missing ambient train jsonl under /kaggle/input"
    data_dir = ambient_train_file.parent

    mounted_ckpt = _find_input_file("model.safetensors")
    if mounted_ckpt is not None:
        init_dir = mounted_ckpt.parent
        print(f"RESUMING_FROM_MOUNTED_CKPT={init_dir}", flush=True)
    else:
        init_dir = work_root / "init_125m_xl"
        snapshot_download(
            repo_id="eastriver/hirpa-125m-core",
            repo_type="model",
            revision="clean-pw-nb-xl-fwd-dec-125m-v1",
            local_dir=str(init_dir),
        )
        print(f"FALLBACK_HF_INIT={init_dir}", flush=True)
    print(f"DATA_DIR={data_dir} AMBIENT_TRAIN={ambient_train_file.name}", flush=True)

    enable_vision = os.environ.get("ENABLE_VISION", "1") == "1"
    if os.environ.get("ENABLE_ELASTIC_LOOP", "1") == "1":
        cmd.append("--enable-elastic-loop")
    if enable_vision:
        subprocess.run(
            ["bash", "-lc", "apt-get update -qq && apt-get install -y -qq fonts-nanum fonts-dejavu-core fonts-liberation"],
            check=False,
        )

    print("=== [3/4] Run Option A v4: 4-Anchor Balanced + Flickr8k Real Photos + 10x Visual LR + InteractDPO ===", flush=True)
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
        "--ambient-train", str(ambient_train_file),
        "--ambient-warmup-rounds", os.environ.get("AMBIENT_WARMUP_ROUNDS", "16"),
        "--ambient-steps-per-round", os.environ.get("AMBIENT_STEPS_PER_ROUND", "256"),
        "--ambient-learning-rate", os.environ.get("AMBIENT_LEARNING_RATE", "3e-5"),
        "--ambient-batch-size", os.environ.get("AMBIENT_BATCH_SIZE", "4"),
        "--ambient-grad-accum", os.environ.get("AMBIENT_GRAD_ACCUM", "4"),
        "--ambient-sequence-length", os.environ.get("AMBIENT_SEQUENCE_LENGTH", "512"),
        "--ambient-kl-beta", os.environ.get("AMBIENT_KL_BETA", "0.08"),
        "--ambient-max-drop", os.environ.get("AMBIENT_MAX_DROP", "0.030"),
        "--decision-train", str(data_dir / "decision_train.jsonl"),
        "--decision-ood", str(data_dir / "decision_eval_ood.jsonl"),
        "--empty-ood", str(data_dir / "empty_shelf_eval_ood.jsonl"),
        "--pw-eval", str(data_dir / "proofwriter_nb_fwd_eval.jsonl"),
        "--pw-eval-limit", "180",
        "--rc-eval-count", "32",
        "--parent1-model", os.environ.get("PARENT1_MODEL", "google/gemma-4-E2B-it"),
        "--parent2-model", os.environ.get("PARENT2_MODEL", "Qwen/Qwen3.5-0.8B"),
        "--system1-model", os.environ.get("SYSTEM1_MODEL", "Qwen/Qwen3.5-0.8B-Base"),
        "--decision-scorer-model", os.environ.get("DECISION_SCORER_MODEL", "zils-ai/z3-lite-weekly"),
        "--decision-scorer-revision", os.environ.get("DECISION_SCORER_REVISION", "2026-w53"),
        "--embedder-model", "google/embeddinggemma-2",
        "--speech-protocol", os.environ.get("SPEECH_PROTOCOL", "multiparty"),
        "--cycles", os.environ.get("CLS_CYCLES", "6"),
        "--episodes-per-cycle", os.environ.get("EPISODES_PER_CYCLE", "32"),
        "--overhear-dialogues", os.environ.get("OVERHEAR_DIALOGUES", "24"),
        "--parent-batch-size", os.environ.get("PARENT_BATCH_SIZE", "8"),
        "--rollouts-k", "4",
        "--max-followup-bytes", os.environ.get("MAX_FOLLOWUP_BYTES", "36"),
        "--sleep-steps", "288",
        "--grad-accum", "8",
        "--learning-rate", "2e-5",
        "--kl-beta", "0.25",
        "--dpo-beta", "0.20",
        "--ema-tau", "0.2",
        "--max-drop", os.environ.get("MAX_DROP", "0.030"),
        "--device", "cuda:0",
        "--parent-device", parent_device,
        "--amp-dtype", os.environ.get("AMP_DTYPE", "fp16"),
        "--parent-dtype", os.environ.get("PARENT_DTYPE", "fp16"),
        "--keep-only-latest-checkpoint",
    ]
    empty_train_file = _find_input_file("empty_shelf_train.jsonl")
    if empty_train_file is not None:
        cmd.extend(["--empty-train", str(empty_train_file)])
    pw_train_file = _find_input_file("proofwriter_nb_xl_fwd_train.jsonl")
    if pw_train_file is not None:
        cmd.extend(["--pw-train", str(pw_train_file)])
    masked_files = [
        str(path)
        for filename in (
            "helium_v2_train_templates.jsonl",
            "multiparty_train_templates.jsonl",
            "omnlet_ambient_train.jsonl",
        )
        if (path := _find_input_file(filename)) is not None
    ]
    if masked_files:
        cmd.extend(["--masked-templates", ",".join(masked_files)])
    if os.environ.get("ENABLE_ELASTIC_LOOP", "1") == "1":
        cmd.append("--enable-elastic-loop")
    if enable_vision:
        cmd.extend(["--enable-vision", "--visual-mix", os.environ.get("VISUAL_MIX", "0.18")])
        photo_dir = os.environ.get("VISUAL_PHOTO_DIR", "")
        if not photo_dir:
            captions_file = _find_input_file("captions.txt")
            if captions_file is not None:
                photo_dir = str(captions_file.parent)
        if photo_dir:
            print(f"VISUAL_PHOTO_DIR={photo_dir}", flush=True)
            cmd.extend(["--visual-photo-dir", photo_dir])
        visual_phrases_file = _find_input_file("omnlet_visual_phrases.json")
        if visual_phrases_file is not None:
            cmd.extend(["--visual-phrases-json", str(visual_phrases_file)])
    subprocess.run(cmd, cwd=str(repo_dir), env=env, check=True)
    if enable_vision:
        for checkpoint_name in ("latest_ambient", "latest_cls"):
            checkpoint_dir = out_dir / checkpoint_name
            if (checkpoint_dir / "model.safetensors").exists():
                subprocess.run(
                    [
                        sys.executable,
                        str(repo_dir / "scripts" / "eval_visual_cortex.py"),
                        "--checkpoint-dir", str(checkpoint_dir),
                        "--text-samples", "24",
                        "--shape-samples", "24",
                        "--decode-limit", "12",
                        "--max-decode-bytes", "24",
                        "--device", "cuda:0",
                        "--output-json", str(out_dir / f"visual_eval_{checkpoint_name}.json"),
                    ],
                    cwd=str(repo_dir),
                    env=env,
                    check=False,
                )
    print("=== [4/4] KAGGLE_OPTION_A_V2_DONE ===", flush=True)


if __name__ == "__main__":
    main()
