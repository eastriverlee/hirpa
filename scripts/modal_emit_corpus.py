"""Modal entrypoint for large-scale corpus generation via Mojo.

Runs `scripts/emit_training_tsv.mojo` on Modal workers so we can
generate tens of millions of examples in parallel — each worker
produces a shard with a distinct RNG seed; the shards are concatenated
in the `hirpa-checkpoints` Volume under `/corpus/phase0.tsv`.

Local Mojo emits ~67K examples/sec single-threaded. 10M examples is
~150s local; 100M is ~25 min. At that point parallel cloud workers
start to matter more than the network overhead. Below that threshold,
local generation is still faster — use this only for large phase-2+
corpora or to avoid requiring a local Mojo install.

Setup (one-time):
    pip install modal
    modal token new

Usage:
    # Smoke: 1M examples, 1 worker
    modal run scripts/modal_emit_corpus.py

    # 10M examples across 4 workers (shards merged)
    modal run scripts/modal_emit_corpus.py --total-examples 10000000 --workers 4

The first function call builds a ~1 GB image (Mojo + MAX from the
modular conda channel). Subsequent runs reuse the cached image.
"""

from __future__ import annotations

import modal


app = modal.App("hirpa-corpus")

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
    modal.Image.micromamba(python_version="3.11")
    .micromamba_install(
        "modular",
        "numpy",
        channels=["https://conda.modular.com/max", "conda-forge"],
    )
    .add_local_dir(
        ".", remote_path="/app", copy=True, ignore=_IGNORE_PATTERNS
    )
)

corpus_volume = modal.Volume.from_name(
    "hirpa-checkpoints", create_if_missing=True
)


@app.function(
    image=image,
    cpu=2,
    timeout=1800,
    volumes={"/vol": corpus_volume},
)
def emit_shard(
    shard_index: int,
    examples_per_shard: int,
    manifest_relative_path: str = "data/manifests/phase0.tsv",
) -> str:
    """Generate one shard of tokenized examples.

    Returns the Volume-relative path of the emitted TSV so the caller
    can concatenate shards in order.
    """
    import os
    import subprocess

    output_directory = "/vol/corpus/shards"
    os.makedirs(output_directory, exist_ok=True)
    output_path = os.path.join(output_directory, f"shard_{shard_index:04d}.tsv")
    seed_value = 1000 + shard_index

    manifest_path = os.path.join("/app", manifest_relative_path)
    subprocess.run([
        "mojo", "run", "-I", "/app",
        "/app/scripts/emit_training_tsv.mojo",
        manifest_path,
        str(examples_per_shard),
        output_path,
        str(seed_value),
    ], check=True)

    corpus_volume.commit()
    return output_path


@app.function(
    image=image,
    cpu=2,
    timeout=1800,
    volumes={"/vol": corpus_volume},
)
def concatenate_shards(shard_paths: list[str], output_path: str) -> int:
    """Merge shards into a single TSV. Skips the `# ...` header on every
    shard except the first so the merged file has exactly one header."""
    import os

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    total_examples = 0
    with open(output_path, "w", encoding="utf-8") as output_handle:
        for shard_index, shard_path in enumerate(shard_paths):
            with open(shard_path, encoding="utf-8") as shard_handle:
                for line_index, raw_line in enumerate(shard_handle):
                    if shard_index > 0 and raw_line.startswith("#"):
                        continue
                    output_handle.write(raw_line)
                    if not raw_line.startswith("#") and raw_line.strip():
                        total_examples += 1
    corpus_volume.commit()
    return total_examples


@app.local_entrypoint()
def main(
    total_examples: int = 1_000_000,
    workers: int = 1,
    output: str = "/vol/corpus/phase0.tsv",
) -> None:
    examples_per_shard = total_examples // max(1, workers)
    print(
        f"dispatching {workers} workers × {examples_per_shard} examples "
        f"= {workers * examples_per_shard} total"
    )
    shard_arguments = [
        (shard_index, examples_per_shard) for shard_index in range(workers)
    ]
    shard_paths = list(emit_shard.starmap(shard_arguments))
    print("shards emitted:")
    for path in shard_paths:
        print(" ", path)

    merged_count = concatenate_shards.remote(shard_paths, output)
    print(f"merged {merged_count} examples → {output}")
