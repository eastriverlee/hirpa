"""Local launcher for the Flash-deployed HIRPA endpoints.

Flash keeps async invocation first-class — each `Endpoint` call returns
a job that you await. This script is the argparse wrapper, so you get
the same Modal-like CLI experience:

    pixi run -e train python scripts/flash/client.py eval \\
        --checkpoint-subdir phase1_fractal_fix3/scratch/final \\
        --corpus-in-volume corpus/phase1_v2.txt

    pixi run -e train python scripts/flash/client.py train \\
        --corpus-in-volume corpus/phase1_v2.txt \\
        --max-steps 10000 --learning-rate 3e-5 --fresh-start
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

# Importing worker module registers the @Endpoint decorators, which
# gives us Python-level handles to call via .run()/.wait().
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flash import worker as worker_module  # noqa: E402


ACTION_TO_ENDPOINT = {
    "train": worker_module.train,
    "eval": worker_module.evaluate,
    "sample": worker_module.sample,
    "warm_start": worker_module.warm_start,
    "d_sanity": worker_module.d_sanity,
}


async def invoke(action: str, arguments: dict) -> dict:
    endpoint_callable = ACTION_TO_ENDPOINT[action]
    # Flash-decorated callables are directly awaitable.
    return await endpoint_callable(arguments)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="action", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--corpus-in-volume", required=True)
    train_parser.add_argument("--run-subdir", default="phase1_fractal")
    train_parser.add_argument("--max-steps", type=int, default=10000)
    train_parser.add_argument("--batch-size", type=int, default=4)
    train_parser.add_argument("--chunks-per-window", type=int, default=8)
    train_parser.add_argument("--chunk-size", type=int, default=8)
    train_parser.add_argument("--slot-dimension", type=int, default=1024)
    train_parser.add_argument("--slot-count", type=int, default=8)
    train_parser.add_argument("--vocab-size", type=int, default=34500)
    train_parser.add_argument("--initialization-scale", type=float, default=0.05)
    train_parser.add_argument("--learning-rate", type=float, default=3e-5)
    train_parser.add_argument("--warmup-steps", type=int, default=200)
    train_parser.add_argument("--eval-every", type=int, default=250)
    train_parser.add_argument("--checkpoint-every", type=int, default=250)
    train_parser.add_argument("--separate-outer-inner", action="store_true")
    train_parser.add_argument("--warm-start-weights-only", action="store_true")
    train_parser.add_argument("--fresh-start", action="store_true")

    eval_parser = subparsers.add_parser("eval")
    eval_parser.add_argument("--checkpoint-subdir", required=True)
    eval_parser.add_argument("--corpus-in-volume", required=True)
    eval_parser.add_argument("--chunks-per-window", type=int, default=8)
    eval_parser.add_argument("--chunk-size", type=int, default=8)
    eval_parser.add_argument("--batch-size", type=int, default=4)
    eval_parser.add_argument("--max-batches", type=int, default=20)

    sample_parser = subparsers.add_parser("sample")
    sample_parser.add_argument("--checkpoint-subdir", required=True)
    sample_parser.add_argument("--prompt", default="Once upon a time")
    sample_parser.add_argument("--max-chunks", type=int, default=16)
    sample_parser.add_argument("--chunk-size", type=int, default=8)
    sample_parser.add_argument("--temperature", type=float, default=0.8)
    sample_parser.add_argument("--top-k", type=int, default=40)

    warm_parser = subparsers.add_parser("warm_start")
    warm_parser.add_argument("--source-subdir", required=True)
    warm_parser.add_argument("--destination-subdir", required=True)

    sanity_parser = subparsers.add_parser("d_sanity")
    sanity_parser.add_argument("--checkpoint-subdir", required=True)
    sanity_parser.add_argument("--corpus-in-volume", required=True)
    sanity_parser.add_argument("--sample-count", type=int, default=500)
    sanity_parser.add_argument("--steps", type=int, default=1000)

    return parser


def namespace_to_payload(action: str, namespace: argparse.Namespace) -> dict:
    payload = {}
    keys_by_action = {
        "train": [
            "corpus_in_volume", "run_subdir", "max_steps", "batch_size",
            "chunks_per_window", "chunk_size", "slot_dimension", "slot_count",
            "vocab_size", "initialization_scale", "learning_rate",
            "warmup_steps", "eval_every", "checkpoint_every",
            "separate_outer_inner", "warm_start_weights_only", "fresh_start",
        ],
        "eval": [
            "checkpoint_subdir", "corpus_in_volume", "chunks_per_window",
            "chunk_size", "batch_size", "max_batches",
        ],
        "sample": [
            "checkpoint_subdir", "prompt", "max_chunks", "chunk_size",
            "temperature", "top_k",
        ],
        "warm_start": ["source_subdir", "destination_subdir"],
        "d_sanity": [
            "checkpoint_subdir", "corpus_in_volume", "sample_count", "steps",
        ],
    }
    for key in keys_by_action.get(action, []):
        if hasattr(namespace, key):
            value = getattr(namespace, key)
            if value is not None:
                payload[key] = value
    return payload


async def main() -> None:
    parser = build_parser()
    namespace = parser.parse_args()
    payload = namespace_to_payload(namespace.action, namespace)
    print(f"→ invoking {namespace.action} with {payload}", file=sys.stderr)
    result = await invoke(namespace.action, payload)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(main())
