"""Build a mixed training corpus by interleaving raw-text shards.

Given N source files (e.g. TinyStories prose + verifiable-task lines),
produce a single UTF-8 file where each line is taken from a randomly-
weighted source. Downstream `SlidingWindowDataset` reads the merged
file and windows the concatenated byte stream — so the model sees
both prose and verifiable examples within the same context window.

Usage:
    pixi run python scripts/build_mixed_corpus.py \\
        --source data/real/en.txt:3 \\
        --source data/mixed/verifiable.txt:1 \\
        --output data/mixed/phase1_mixed.txt \\
        --seed 42
"""

from __future__ import annotations

import argparse
import random


def parse_source(specification: str) -> tuple[str, float]:
    if ":" not in specification:
        return specification, 1.0
    path, weight_text = specification.rsplit(":", 1)
    return path, float(weight_text)


def load_non_comment_lines(path: str) -> list[str]:
    lines: list[str] = []
    with open(path, encoding="utf-8") as file_handle:
        for raw_line in file_handle:
            if raw_line.startswith("#"):
                continue
            stripped = raw_line.rstrip("\n").rstrip("\r")
            if stripped:
                lines.append(stripped)
    return lines


def interleave_sources(
    sources: list[tuple[str, float]], seed: int
) -> list[str]:
    random_source = random.Random(seed)
    cursors = [0] * len(sources)
    loaded = [load_non_comment_lines(path) for path, _ in sources]
    weights = [weight for _, weight in sources]
    total_examples = sum(len(shard) for shard in loaded)
    print(
        "loaded sources:",
        ", ".join(
            f"{path}={len(shard)} lines (weight {weight})"
            for (path, weight), shard in zip(sources, loaded)
        ),
    )
    merged: list[str] = []
    while len(merged) < total_examples:
        active_indices = [
            index for index, cursor in enumerate(cursors)
            if cursor < len(loaded[index])
        ]
        if not active_indices:
            break
        active_weights = [weights[index] for index in active_indices]
        picked = random_source.choices(active_indices, weights=active_weights, k=1)[0]
        merged.append(loaded[picked][cursors[picked]])
        cursors[picked] += 1
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", action="append", required=True,
        help="path[:weight], repeatable",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()

    sources = [parse_source(spec) for spec in arguments.source]
    merged = interleave_sources(sources, arguments.seed)
    with open(arguments.output, "w", encoding="utf-8") as file_handle:
        file_handle.write(
            "# mixed training corpus — interleaved from: "
            + " + ".join(f"{path}:{weight}" for path, weight in sources)
            + "\n"
        )
        for line in merged:
            file_handle.write(line)
            file_handle.write("\n")
    print(f"wrote {len(merged)} lines → {arguments.output}")


if __name__ == "__main__":
    main()
