"""Modal entrypoint for fractal recursive Phase 1 training."""

from __future__ import annotations

import modal


app = modal.App("hirpa-phase1-fractal")

_IGNORE_PATTERNS = [
    ".pixi/**", ".git/**", "out/**",
    "data/tokenized/**", "data/real/**",
    ".venv/**", "__mojocache__/**",
    "**/__pycache__/**", "*.pyc", ".DS_Store",
    "notebooks/**",
]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.4.1", "numpy", "safetensors", "packaging")
    .add_local_dir(".", remote_path="/app", copy=True, ignore=_IGNORE_PATTERNS)
)

checkpoint_volume = modal.Volume.from_name(
    "hirpa-checkpoints", create_if_missing=True
)


@app.function(
    image=image,
    gpu="t4",
    timeout=21600,
    volumes={"/vol": checkpoint_volume},
)
def train_phase1_fractal_remote(
    max_steps: int = 1500,
    batch_size: int = 8,
    chunks_per_window: int = 16,
    chunk_size: int = 8,
    slot_dimension: int = 1024,
    slot_count: int = 8,
    vocab_size: int = 34500,
    initialization_scale: float = 0.05,
    learning_rate: float = 1e-4,
    warmup_steps: int = 200,
    eval_every: int = 250,
    checkpoint_every: int = 250,
    max_docs: int = 5000,
    fresh_start: bool = False,
    separate_outer_inner: bool = False,
    corpus_in_volume: str = "",
    run_subdir: str = "phase1_fractal",
    warm_start_weights_only: bool = False,
) -> None:
    import os
    import shutil
    import subprocess

    if corpus_in_volume:
        corpus_path = os.path.join("/vol", corpus_in_volume.lstrip("/"))
        assert os.path.exists(corpus_path), f"corpus {corpus_path} missing"
    else:
        os.makedirs("/app/data/real", exist_ok=True)
        corpus_path = "/app/data/real/en.txt"
        if not os.path.exists(corpus_path):
            subprocess.run([
                "python", "/app/scripts/download_real_corpora.py",
                "--output-dir", "/app/data/real",
                "--max-docs-per-language", str(max_docs),
            ], check=True)

    local_checkpoint_dir = f"/vol/{run_subdir}/scratch"
    mirror_dir = f"/vol/{run_subdir}"
    latest_snapshot = os.path.join(mirror_dir, "latest")

    if fresh_start:
        # Wipe scratch/ too — a stale last_good from a previous run would
        # otherwise hijack the rollback handler and rewind the step counter
        # into that old state, breaking the new run entirely.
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
    if separate_outer_inner:
        command.append("--separate-outer-inner")
    if warm_start_weights_only:
        command.append("--warm-start-weights-only")

    subprocess_env = {**os.environ, "PYTHONPATH": "/app"}
    subprocess.run(command, check=True, env=subprocess_env)
    checkpoint_volume.commit()


@app.function(
    image=image,
    gpu="t4",
    timeout=1800,
    volumes={"/vol": checkpoint_volume},
)
def diagnose_nan_remote(
    checkpoint_subdir: str,
    corpus_in_volume: str,
    chunks_per_window: int = 8,
    chunk_size: int = 8,
    batch_size: int = 4,
    max_batches: int = 500,
    learning_rate: float = 3e-5,
) -> str:
    import io
    import os
    import subprocess
    import sys

    checkpoint_path = os.path.join("/vol", checkpoint_subdir)
    corpus_path = os.path.join("/vol", corpus_in_volume)
    command = [
        "python", "/app/scripts/diagnose_nan.py",
        "--checkpoint", checkpoint_path,
        "--corpus", corpus_path,
        "--chunks-per-window", str(chunks_per_window),
        "--chunk-size", str(chunk_size),
        "--batch-size", str(batch_size),
        "--max-batches", str(max_batches),
        "--learning-rate", str(learning_rate),
        "--device", "cuda",
    ]
    env = {**os.environ, "PYTHONPATH": "/app"}
    completed = subprocess.run(
        command, env=env, capture_output=True, text=True, check=False,
    )
    return completed.stdout + "\n--stderr--\n" + completed.stderr


@app.local_entrypoint()
def diagnose(
    checkpoint_subdir: str,
    corpus_in_volume: str = "corpus/phase1_v2.txt",
    max_batches: int = 500,
) -> None:
    output = diagnose_nan_remote.remote(
        checkpoint_subdir=checkpoint_subdir,
        corpus_in_volume=corpus_in_volume,
        max_batches=max_batches,
    )
    print(output)


@app.function(
    image=image,
    gpu="t4",
    timeout=1800,
    volumes={"/vol": checkpoint_volume},
)
def diagnose_nan_fine_remote(
    checkpoint_subdir: str,
    corpus_in_volume: str,
    chunks_per_window: int = 8,
    chunk_size: int = 8,
    batch_size: int = 4,
    max_batches: int = 200,
    learning_rate: float = 3e-5,
) -> str:
    import os
    import subprocess

    checkpoint_path = os.path.join("/vol", checkpoint_subdir)
    corpus_path = os.path.join("/vol", corpus_in_volume)
    command = [
        "python", "/app/scripts/diagnose_nan_fine.py",
        "--checkpoint", checkpoint_path,
        "--corpus", corpus_path,
        "--chunks-per-window", str(chunks_per_window),
        "--chunk-size", str(chunk_size),
        "--batch-size", str(batch_size),
        "--max-batches", str(max_batches),
        "--learning-rate", str(learning_rate),
        "--device", "cuda",
    ]
    env = {**os.environ, "PYTHONPATH": "/app"}
    completed = subprocess.run(
        command, env=env, capture_output=True, text=True, check=False,
    )
    return completed.stdout + "\n--stderr--\n" + completed.stderr


@app.local_entrypoint()
def diagnose_fine(
    checkpoint_subdir: str,
    corpus_in_volume: str = "corpus/phase1_v2.txt",
    max_batches: int = 200,
) -> None:
    output = diagnose_nan_fine_remote.remote(
        checkpoint_subdir=checkpoint_subdir,
        corpus_in_volume=corpus_in_volume,
        max_batches=max_batches,
    )
    print(output)


@app.function(
    image=image,
    gpu="t4",
    timeout=1800,
    volumes={"/vol": checkpoint_volume},
)
def diagnose_nan_anomaly_remote(
    checkpoint_subdir: str,
    corpus_in_volume: str,
    chunks_per_window: int = 8,
    chunk_size: int = 8,
    batch_size: int = 4,
    max_batches: int = 95,
    learning_rate: float = 3e-5,
) -> str:
    import os
    import subprocess

    checkpoint_path = os.path.join("/vol", checkpoint_subdir)
    corpus_path = os.path.join("/vol", corpus_in_volume)
    command = [
        "python", "/app/scripts/diagnose_nan_anomaly.py",
        "--checkpoint", checkpoint_path,
        "--corpus", corpus_path,
        "--chunks-per-window", str(chunks_per_window),
        "--chunk-size", str(chunk_size),
        "--batch-size", str(batch_size),
        "--max-batches", str(max_batches),
        "--learning-rate", str(learning_rate),
        "--device", "cuda",
    ]
    env = {**os.environ, "PYTHONPATH": "/app"}
    completed = subprocess.run(
        command, env=env, capture_output=True, text=True, check=False,
    )
    return completed.stdout + "\n--stderr--\n" + completed.stderr


@app.function(
    image=image,
    gpu="t4",
    timeout=1800,
    volumes={"/vol": checkpoint_volume},
)
def diagnose_nan_forward_remote(
    checkpoint_subdir: str,
    corpus_in_volume: str,
    chunks_per_window: int = 8,
    chunk_size: int = 8,
    batch_size: int = 4,
    max_batches: int = 200,
    learning_rate: float = 3e-5,
) -> str:
    import os, subprocess
    checkpoint_path = os.path.join("/vol", checkpoint_subdir)
    corpus_path = os.path.join("/vol", corpus_in_volume)
    command = [
        "python", "/app/scripts/diagnose_nan_forward.py",
        "--checkpoint", checkpoint_path,
        "--corpus", corpus_path,
        "--chunks-per-window", str(chunks_per_window),
        "--chunk-size", str(chunk_size),
        "--batch-size", str(batch_size),
        "--max-batches", str(max_batches),
        "--learning-rate", str(learning_rate),
        "--device", "cuda",
    ]
    env = {**os.environ, "PYTHONPATH": "/app"}
    completed = subprocess.run(
        command, env=env, capture_output=True, text=True, check=False,
    )
    return completed.stdout + "\n--stderr--\n" + completed.stderr


@app.function(
    image=image,
    gpu="t4",
    timeout=1800,
    volumes={"/vol": checkpoint_volume},
)
def diagnose_embedding_remote(
    checkpoint_subdir: str,
    corpus_in_volume: str,
    max_batches: int = 200,
) -> str:
    import os, subprocess
    checkpoint_path = os.path.join("/vol", checkpoint_subdir)
    corpus_path = os.path.join("/vol", corpus_in_volume)
    command = [
        "python", "/app/scripts/diagnose_embedding_corruption.py",
        "--checkpoint", checkpoint_path,
        "--corpus", corpus_path,
        "--max-batches", str(max_batches),
        "--device", "cuda",
    ]
    env = {**os.environ, "PYTHONPATH": "/app"}
    completed = subprocess.run(
        command, env=env, capture_output=True, text=True, check=False,
    )
    return completed.stdout + "\n--stderr--\n" + completed.stderr


@app.function(
    image=image,
    gpu="t4",
    timeout=3600,
    volumes={"/vol": checkpoint_volume},
)
def d_sanity_remote(
    checkpoint_subdir: str,
    corpus_in_volume: str,
    sample_count: int = 500,
    steps: int = 1000,
) -> str:
    import os, subprocess
    checkpoint_path = os.path.join("/vol", checkpoint_subdir)
    corpus_path = os.path.join("/vol", corpus_in_volume)
    command = [
        "python", "/app/scripts/d_sanity.py",
        "--checkpoint", checkpoint_path,
        "--corpus", corpus_path,
        "--sample-count", str(sample_count),
        "--steps", str(steps),
        "--device", "cuda",
    ]
    env = {**os.environ, "PYTHONPATH": "/app"}
    completed = subprocess.run(
        command, env=env, capture_output=True, text=True, check=False,
    )
    return completed.stdout + "\n--stderr--\n" + completed.stderr


@app.function(
    image=image,
    gpu="t4",
    timeout=21600,
    volumes={"/vol": checkpoint_volume},
)
def d_accuracy_probe_remote(
    checkpoint_subdir: str,
    corpus_in_volume: str,
    run_subdir: str = "phase2_probe",
    max_steps: int = 10000,
    check_every: int = 1000,
    learning_rate: float = 3e-5,
) -> None:
    import os, subprocess
    checkpoint_path = os.path.join("/vol", checkpoint_subdir)
    corpus_path = os.path.join("/vol", corpus_in_volume)
    output_dir = os.path.join("/vol", run_subdir)
    command = [
        "python", "/app/scripts/d_accuracy_over_training.py",
        "--resume-from", checkpoint_path,
        "--corpus", corpus_path,
        "--checkpoint-dir", output_dir,
        "--max-steps", str(max_steps),
        "--check-every", str(check_every),
        "--learning-rate", str(learning_rate),
        "--device", "cuda",
    ]
    env = {**os.environ, "PYTHONPATH": "/app"}
    subprocess.run(command, check=True, env=env)
    checkpoint_volume.commit()


@app.local_entrypoint()
def d_probe(
    checkpoint_subdir: str = "phase1_fractal_fix3/scratch/final",
    corpus_in_volume: str = "corpus/phase1_v2.txt",
    run_subdir: str = "phase2_probe",
    max_steps: int = 10000,
    check_every: int = 1000,
) -> None:
    d_accuracy_probe_remote.remote(
        checkpoint_subdir=checkpoint_subdir,
        corpus_in_volume=corpus_in_volume,
        run_subdir=run_subdir,
        max_steps=max_steps,
        check_every=check_every,
    )


@app.local_entrypoint()
def d_sanity(
    checkpoint_subdir: str = "phase1_fractal_fix3/scratch/final",
    corpus_in_volume: str = "corpus/phase1_v2.txt",
    sample_count: int = 500,
    steps: int = 1000,
) -> None:
    output = d_sanity_remote.remote(
        checkpoint_subdir=checkpoint_subdir,
        corpus_in_volume=corpus_in_volume,
        sample_count=sample_count,
        steps=steps,
    )
    print(output)


@app.local_entrypoint()
def diagnose_embedding(
    checkpoint_subdir: str,
    corpus_in_volume: str = "corpus/phase1_v2.txt",
    max_batches: int = 200,
) -> None:
    output = diagnose_embedding_remote.remote(
        checkpoint_subdir=checkpoint_subdir,
        corpus_in_volume=corpus_in_volume,
        max_batches=max_batches,
    )
    print(output)


@app.local_entrypoint()
def diagnose_forward(
    checkpoint_subdir: str,
    corpus_in_volume: str = "corpus/phase1_v2.txt",
    max_batches: int = 200,
) -> None:
    output = diagnose_nan_forward_remote.remote(
        checkpoint_subdir=checkpoint_subdir,
        corpus_in_volume=corpus_in_volume,
        max_batches=max_batches,
    )
    print(output)


@app.local_entrypoint()
def diagnose_anomaly(
    checkpoint_subdir: str,
    corpus_in_volume: str = "corpus/phase1_v2.txt",
    max_batches: int = 95,
) -> None:
    output = diagnose_nan_anomaly_remote.remote(
        checkpoint_subdir=checkpoint_subdir,
        corpus_in_volume=corpus_in_volume,
        max_batches=max_batches,
    )
    print(output)


@app.function(
    image=image,
    gpu="t4",
    timeout=180,
    volumes={"/vol": checkpoint_volume},
)
def eval_checkpoint_ppl(
    checkpoint_subdir: str,
    corpus_in_volume: str,
    chunks_per_window: int = 8,
    chunk_size: int = 8,
    batch_size: int = 4,
    max_batches: int = 20,
) -> str:
    import json
    import math
    import os

    import torch
    from torch.utils.data import DataLoader, Subset

    os.environ["PYTHONPATH"] = "/app"
    import sys
    sys.path.insert(0, "/app")
    from src.torch_hirpa.checkpoint import load_fractal_checkpoint
    from src.torch_hirpa.config import HIRPAConfig
    from src.torch_hirpa.embedding import TiedCharacterEmbedding
    from src.torch_hirpa.fractal import FractalHIRPA
    from src.torch_hirpa.sequence_dataset import (
        ChunkedSlidingWindowDataset, collate_chunk_sequences,
    )

    device = torch.device("cuda")
    checkpoint_path = os.path.join("/vol", checkpoint_subdir)
    corpus_path = os.path.join("/vol", corpus_in_volume)

    with open(os.path.join(checkpoint_path, "config.json")) as handle:
        raw = json.load(handle)
    shared_flag = bool(raw.pop("_fractal_shared", True))
    config = HIRPAConfig(**raw)

    fractal_model = FractalHIRPA(config, shared=shared_flag).to(device)
    embedding = TiedCharacterEmbedding(
        vocab_size=config.vocab_size,
        slot_dimension=config.slot_dimension,
        initialization_scale=config.initialization_scale,
    ).to(device)
    load_fractal_checkpoint(checkpoint_path, fractal_model, embedding)
    fractal_model.eval()
    embedding.eval()

    dataset = ChunkedSlidingWindowDataset(
        corpus_path, chunks_per_window=chunks_per_window, chunk_size=chunk_size,
    )
    total = len(dataset)
    eval_count = max(1, int(total * 0.02))
    eval_subset = Subset(dataset, list(range(total - eval_count, total)))
    loader = DataLoader(
        eval_subset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_chunk_sequences, drop_last=False,
    )

    loss_accumulator = 0.0
    batch_counter = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if batch_index >= max_batches:
                break
            input_chunks = batch["input_chunks"].to(device)
            target_chunks = batch["target_chunks"].to(device)
            bs, cpw, ks = input_chunks.shape
            outer_slots = torch.zeros(
                bs, fractal_model.slot_count, fractal_model.slot_dimension,
                device=device, dtype=embedding.table.dtype,
            )
            batch_loss = 0.0
            for chunk_index in range(cpw):
                input_chunk = input_chunks[:, chunk_index, :]
                target_chunk = target_chunks[:, chunk_index, :]
                outer_slots, chunk_logits, _ = fractal_model.forward_chunk(
                    input_chunk, target_chunk, outer_slots, embedding
                )
                batch_loss += torch.nn.functional.cross_entropy(
                    chunk_logits.reshape(-1, chunk_logits.shape[-1]),
                    target_chunk.reshape(-1),
                ).item()
            loss_accumulator += batch_loss / cpw
            batch_counter += 1
    mean_loss = loss_accumulator / max(1, batch_counter)
    return (
        f"checkpoint={checkpoint_subdir} loss={mean_loss:.4f} "
        f"ppl={math.exp(mean_loss):.3f} batches={batch_counter}"
    )


@app.local_entrypoint()
def eval_ppl(
    checkpoint_subdir: str,
    corpus_in_volume: str = "corpus/phase1_mixed.txt",
) -> None:
    result = eval_checkpoint_ppl.remote(
        checkpoint_subdir=checkpoint_subdir,
        corpus_in_volume=corpus_in_volume,
    )
    print(result)


@app.function(
    image=image,
    cpu=1,
    timeout=120,
    volumes={"/vol": checkpoint_volume},
)
def copy_checkpoint(source_path: str, destination_path: str) -> str:
    """Copy one Volume directory to another — for warm-starting a new
    run from an earlier run's best checkpoint."""
    import os, shutil
    source = os.path.join("/vol", source_path.lstrip("/"))
    destination = os.path.join("/vol", destination_path.lstrip("/"))
    if not os.path.exists(source):
        return f"no checkpoint at {source}"
    if os.path.exists(destination):
        shutil.rmtree(destination)
    os.makedirs(os.path.dirname(destination) or "/", exist_ok=True)
    shutil.copytree(source, destination)
    checkpoint_volume.commit()
    return f"copied {source} → {destination}"


@app.local_entrypoint()
def warm_start(
    source_subdir: str,
    destination_subdir: str,
) -> None:
    result = copy_checkpoint.remote(
        source_path=source_subdir,
        destination_path=destination_subdir,
    )
    print(result)


@app.function(
    image=image,
    cpu=1,
    timeout=300,
    volumes={"/vol": checkpoint_volume},
)
def promote_last_good_to_latest(subdir: str = "phase1_fractal") -> str:
    import os, shutil
    scratch_last_good = f"/vol/{subdir}/scratch/last_good"
    latest = f"/vol/{subdir}/latest"
    if not os.path.exists(scratch_last_good):
        return f"no last_good at {scratch_last_good}"
    if os.path.exists(latest):
        shutil.rmtree(latest)
    shutil.copytree(scratch_last_good, latest)
    checkpoint_volume.commit()
    return f"promoted {scratch_last_good} → {latest}"


@app.function(
    image=image,
    gpu="t4",
    timeout=120,
    volumes={"/vol": checkpoint_volume},
)
def sample_from_checkpoint(
    prompt: str = "Once upon a time",
    max_chunks: int = 16,
    chunk_size: int = 8,
    temperature: float = 0.8,
    top_k: int = 40,
    checkpoint_subdir: str = "phase1_fractal/latest",
) -> str:
    import os
    import subprocess

    checkpoint_path = os.path.join("/vol", checkpoint_subdir)
    command = [
        "python", "/app/scripts/infer_fractal.py",
        "--checkpoint", checkpoint_path,
        "--prompt", prompt,
        "--max-chunks", str(max_chunks),
        "--chunk-size", str(chunk_size),
        "--temperature", str(temperature),
        "--top-k", str(top_k),
        "--device", "cuda",
    ]
    subprocess_env = {**os.environ, "PYTHONPATH": "/app"}
    completed = subprocess.run(
        command, check=True, env=subprocess_env,
        capture_output=True, text=True,
    )
    return completed.stdout


@app.function(
    image=image,
    gpu="t4",
    timeout=3600,
    volumes={"/vol": checkpoint_volume},
)
def sweep_one(
    tag: str,
    max_steps: int,
    batch_size: int,
    chunks_per_window: int,
    chunk_size: int,
    learning_rate: float,
    warmup_steps: int,
) -> str:
    """One config within the sweep. Writes checkpoint to
    `/vol/phase1_fractal_sweep/<tag>` and returns the last couple of
    eval + train log lines for the caller to parse into a table."""
    import os
    import shutil
    import subprocess

    os.makedirs("/app/data/real", exist_ok=True)
    corpus_path = "/app/data/real/en.txt"
    if not os.path.exists(corpus_path):
        subprocess.run([
            "python", "/app/scripts/download_real_corpora.py",
            "--output-dir", "/app/data/real",
            "--max-docs-per-language", "5000",
        ], check=True)

    run_directory = f"/vol/phase1_fractal_sweep/{tag}"
    if os.path.exists(run_directory):
        shutil.rmtree(run_directory)
    os.makedirs(run_directory, exist_ok=True)

    command = [
        "python", "/app/scripts/train_phase1_fractal.py",
        "--corpus", corpus_path,
        "--checkpoint-dir", run_directory,
        "--keep-last-local", "1",
        "--max-steps", str(max_steps),
        "--batch-size", str(batch_size),
        "--chunks-per-window", str(chunks_per_window),
        "--chunk-size", str(chunk_size),
        "--slot-dimension", "1024",
        "--slot-count", "8",
        "--vocab-size", "34500",
        "--initialization-scale", "0.05",
        "--learning-rate", str(learning_rate),
        "--warmup-steps", str(warmup_steps),
        "--eval-every", str(max_steps // 4),
        "--checkpoint-every", str(max_steps),
        "--device", "cuda",
        "--separate-outer-inner",
    ]
    subprocess_env = {**os.environ, "PYTHONPATH": "/app"}
    completed = subprocess.run(
        command, check=False, env=subprocess_env,
        capture_output=True, text=True,
    )
    checkpoint_volume.commit()

    output_lines = completed.stdout.splitlines()
    step_lines = [line for line in output_lines if line.startswith("step ")]
    eval_lines = [line for line in output_lines if "[eval @" in line]
    saw_nan = any("nan" in line for line in step_lines)
    summary_lines = step_lines[-1:] + eval_lines[-1:]
    header = f"=== {tag} :: nan={saw_nan} ==="
    return "\n".join([header, *summary_lines])


@app.local_entrypoint()
def sweep(max_steps: int = 800) -> None:
    """Run a small grid of configs sequentially, print a table."""
    configurations = [
        ("baseline_lr3e5_bs4_cpw8_cs8",   max_steps, 4,  8,  8, 3e-5, 100),
        ("lr5e5_bs4_cpw8_cs8",            max_steps, 4,  8,  8, 5e-5, 100),
        ("lr1e4_bs4_cpw8_cs8",            max_steps, 4,  8,  8, 1e-4, 100),
        ("bs8_lr3e5_cpw8_cs8",            max_steps, 8,  8,  8, 3e-5, 100),
        ("bs16_lr1e4_cpw8_cs8",           max_steps, 16, 8,  8, 1e-4, 200),
        ("cpw16_lr3e5_bs4_cs8",           max_steps, 4,  16, 8, 3e-5, 100),
        ("cpw16_cs4_lr5e5_bs4",           max_steps, 4,  16, 4, 5e-5, 100),
    ]
    print(f"Sweep: {len(configurations)} configs × {max_steps} steps each")
    results: list[str] = []
    for (
        tag, steps, batch_size, chunks_per_window, chunk_size,
        learning_rate, warmup_steps,
    ) in configurations:
        print(f"\n>>> {tag}")
        summary = sweep_one.remote(
            tag=tag,
            max_steps=steps,
            batch_size=batch_size,
            chunks_per_window=chunks_per_window,
            chunk_size=chunk_size,
            learning_rate=learning_rate,
            warmup_steps=warmup_steps,
        )
        print(summary)
        results.append(summary)
    print("\n\n=== SWEEP RESULTS ===")
    for summary in results:
        print(summary)
        print()


@app.local_entrypoint()
def sample(
    prompt: str = "Once upon a time",
    max_chunks: int = 16,
    chunk_size: int = 8,
    temperature: float = 0.8,
    top_k: int = 40,
    checkpoint_subdir: str = "phase1_fractal/latest",
) -> None:
    output = sample_from_checkpoint.remote(
        prompt=prompt,
        max_chunks=max_chunks,
        chunk_size=chunk_size,
        temperature=temperature,
        top_k=top_k,
        checkpoint_subdir=checkpoint_subdir,
    )
    print(output)


@app.local_entrypoint()
def main(
    gpu: str = "t4",
    max_steps: int = 1500,
    batch_size: int = 8,
    chunks_per_window: int = 16,
    chunk_size: int = 8,
    learning_rate: float = 1e-4,
    fresh_start: bool = False,
    separate_outer_inner: bool = False,
    corpus_in_volume: str = "",
    run_subdir: str = "phase1_fractal",
    warm_start_weights_only: bool = False,
) -> None:
    kwargs = {
        "max_steps": max_steps,
        "batch_size": batch_size,
        "chunks_per_window": chunks_per_window,
        "chunk_size": chunk_size,
        "learning_rate": learning_rate,
        "fresh_start": fresh_start,
        "separate_outer_inner": separate_outer_inner,
        "corpus_in_volume": corpus_in_volume,
        "run_subdir": run_subdir,
        "warm_start_weights_only": warm_start_weights_only,
    }
    if gpu != "t4":
        train_phase1_fractal_remote.with_options(gpu=gpu).remote(**kwargs)
    else:
        train_phase1_fractal_remote.remote(**kwargs)
