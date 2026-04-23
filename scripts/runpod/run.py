"""Local launcher for a RunPod Serverless endpoint — the `modal run` equivalent.

Environment:
    RUNPOD_API_KEY         — your RunPod API key
    RUNPOD_ENDPOINT_ID     — the endpoint ID (Serverless dashboard)
                             (or pass --endpoint)

Usage examples:
    # Fire and wait
    python scripts/runpod/run.py eval \\
        --checkpoint-subdir phase1_fractal_fix3/scratch/final \\
        --corpus-in-volume corpus/phase1_v2.txt

    # Submit and return job ID (like Modal --detach)
    python scripts/runpod/run.py train --detach \\
        --corpus-in-volume corpus/phase1_v2.txt \\
        --max-steps 10000 --learning-rate 3e-5 --fresh-start

    # Poll status of a submitted job
    python scripts/runpod/run.py status <job_id>

The actions mirror handler.py dispatch: train / eval / sample /
warm_start / d_sanity.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request


RUNPOD_BASE_URL = "https://api.runpod.ai/v2"


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        print(f"error: {name} is not set", file=sys.stderr)
        sys.exit(2)
    return value


def _post(endpoint_id: str, api_key: str, path: str, body: dict) -> dict:
    url = f"{RUNPOD_BASE_URL}/{endpoint_id}/{path}"
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body_text = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code}: {body_text}") from error


def _get(endpoint_id: str, api_key: str, path: str) -> dict:
    url = f"{RUNPOD_BASE_URL}/{endpoint_id}/{path}"
    request = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        method="GET",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def submit_job(endpoint_id: str, api_key: str, payload: dict) -> str:
    response = _post(endpoint_id, api_key, "run", {"input": payload})
    return response["id"]


def poll_until_done(
    endpoint_id: str, api_key: str, job_id: str, poll_interval: float = 10.0,
) -> dict:
    while True:
        status = _get(endpoint_id, api_key, f"status/{job_id}")
        state = status.get("status")
        print(f"  [{job_id}] status: {state}", file=sys.stderr)
        if state in {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"}:
            return status
        time.sleep(poll_interval)


def action_args_to_payload(action: str, argument_namespace: argparse.Namespace) -> dict:
    payload = {"action": action}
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
        attribute_name = key.replace("-", "_")
        if hasattr(argument_namespace, attribute_name):
            value = getattr(argument_namespace, attribute_name)
            if value is not None:
                payload[key] = value
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default=None,
        help="RunPod endpoint id (overrides RUNPOD_ENDPOINT_ID env)")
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
    train_parser.add_argument("--detach", action="store_true")

    eval_parser = subparsers.add_parser("eval")
    eval_parser.add_argument("--checkpoint-subdir", required=True)
    eval_parser.add_argument("--corpus-in-volume", required=True)
    eval_parser.add_argument("--chunks-per-window", type=int, default=8)
    eval_parser.add_argument("--chunk-size", type=int, default=8)
    eval_parser.add_argument("--batch-size", type=int, default=4)
    eval_parser.add_argument("--max-batches", type=int, default=20)
    eval_parser.add_argument("--detach", action="store_true")

    sample_parser = subparsers.add_parser("sample")
    sample_parser.add_argument("--checkpoint-subdir", required=True)
    sample_parser.add_argument("--prompt", default="Once upon a time")
    sample_parser.add_argument("--max-chunks", type=int, default=16)
    sample_parser.add_argument("--chunk-size", type=int, default=8)
    sample_parser.add_argument("--temperature", type=float, default=0.8)
    sample_parser.add_argument("--top-k", type=int, default=40)
    sample_parser.add_argument("--detach", action="store_true")

    warm_parser = subparsers.add_parser("warm_start")
    warm_parser.add_argument("--source-subdir", required=True)
    warm_parser.add_argument("--destination-subdir", required=True)
    warm_parser.add_argument("--detach", action="store_true")

    sanity_parser = subparsers.add_parser("d_sanity")
    sanity_parser.add_argument("--checkpoint-subdir", required=True)
    sanity_parser.add_argument("--corpus-in-volume", required=True)
    sanity_parser.add_argument("--sample-count", type=int, default=500)
    sanity_parser.add_argument("--steps", type=int, default=1000)
    sanity_parser.add_argument("--detach", action="store_true")

    status_parser = subparsers.add_parser("status")
    status_parser.add_argument("job_id")

    return parser


def main() -> None:
    parser = build_parser()
    arguments = parser.parse_args()
    api_key = _require_env("RUNPOD_API_KEY")
    endpoint_id = arguments.endpoint or _require_env("RUNPOD_ENDPOINT_ID")

    if arguments.action == "status":
        status = _get(endpoint_id, api_key, f"status/{arguments.job_id}")
        print(json.dumps(status, indent=2))
        return

    payload = action_args_to_payload(arguments.action, arguments)
    job_id = submit_job(endpoint_id, api_key, payload)
    print(f"submitted: {job_id}", file=sys.stderr)
    if getattr(arguments, "detach", False):
        print(job_id)
        return

    result = poll_until_done(endpoint_id, api_key, job_id)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
