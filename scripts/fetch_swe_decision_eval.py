"""Fetch an evaluation-only SWE-Decision test subset via Hugging Face datasets-server.

Uses Python stdlib only (zero heavy downloads / zero training contamination).
Preserves exact ensemble soft probability targets alongside gold_label and
maps options to single-byte ASCII tokens for HIRPA single-pass scoring.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from src.torch_hirpa.cognitive_core.frontend import SPECIAL_TOKENS

DATASET_SERVER_URL = "https://datasets-server.huggingface.co/rows"
ROUTING_OPTION_MAP = {f"MODEL_{letter}": letter for letter in "ABCDEFGH"}
PROGRAMMING_OPTION_MAP = {"true": "Y", "false": "N"}


def _fetch_page(offset: int, length: int) -> list[dict[str, object]]:
    url = (
        f"{DATASET_SERVER_URL}?dataset=uchicagobooth/SWE-Decision"
        f"&config=default&split=test&offset={offset}&length={length}"
    )
    with urllib.request.urlopen(url, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return [dict(item["row"]) for item in payload.get("rows", [])]


def _escape_role_literals(text: str) -> str:
    escaped = text
    for token in SPECIAL_TOKENS:
        if token in escaped:
            inner = token[1:-1]
            escaped = escaped.replace(token, f"< {inner} >")
    return escaped


def _convert_row(record: dict[str, object]) -> dict[str, object] | None:
    task = str(record.get("task", ""))
    option_map = ROUTING_OPTION_MAP if task == "routing" else PROGRAMMING_OPTION_MAP
    raw_options = list(record.get("options", []))
    raw_target = dict(record.get("target", {}))
    gold_raw = str(record.get("gold_label", ""))
    implied_raw = str(record.get("probability_implied_label", ""))

    if gold_raw not in option_map or implied_raw not in option_map:
        return None
    options: list[str] = []
    option_blocks: list[str] = []
    target_probs: dict[str, float] = {}
    for entry in raw_options:
        raw_id = str(entry["id"])
        if raw_id not in option_map:
            return None
        mapped = option_map[raw_id]
        options.append(mapped)
        option_blocks.append(f"[{mapped}]\n{_escape_role_literals(str(entry['text']))}")
        target_probs[mapped] = float(raw_target.get(raw_id, 0.0))

    env_text = _escape_role_literals(str(record.get("env", "")))
    objective_text = _escape_role_literals(str(record.get("objective", "")))
    option_list_text = "/".join(options)
    prompt = (
        f"<obs>{env_text}\n\n"
        + "\n\n".join(option_blocks)
        + f"<speech>{objective_text}\nAnswer option ({option_list_text}): <answer>"
    )
    return {
        "id": str(record.get("id", "")),
        "group_id": str(record.get("id", "")),
        "role": f"swe_{task}",
        "kind": "choice" if task == "routing" else "noul",
        "lang": "en",
        "split": "eval_only",
        "byte_len": len(prompt.encode("utf-8")),
        "prompt": prompt,
        "options": options,
        "label": option_map[gold_raw],
        "implied_label": option_map[implied_raw],
        "target_probs": target_probs,
    }


def _collect_task(
    task_name: str,
    offsets: list[int],
    page_size: int,
    max_bytes: int,
    target_count: int,
    max_per_group: int = 2,
) -> list[dict[str, object]]:
    collected: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    group_counts: dict[str, int] = {}
    for offset in offsets:
        if len(collected) >= target_count:
            break
        rows = _fetch_page(offset, page_size)
        for record in rows:
            if str(record.get("task", "")) != task_name:
                continue
            converted = _convert_row(record)
            if converted is None:
                continue
            item_id = str(converted["id"])
            if item_id in seen_ids:
                continue
            if int(converted["byte_len"]) > max_bytes:
                continue
            if task_name == "programming":
                group_key = item_id.split(":")[1]
            else:
                group_key = str(record.get("env", ""))[:120]
            if group_counts.get(group_key, 0) >= max_per_group:
                continue
            seen_ids.add(item_id)
            group_counts[group_key] = group_counts.get(group_key, 0) + 1
            collected.append(converted)
            if len(collected) >= target_count:
                break
    return collected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=Path("data/decision/swe_decision_test_eval.jsonl")
    )
    parser.add_argument("--routing-count", type=int, default=48)
    parser.add_argument("--programming-count", type=int, default=32)
    parser.add_argument("--routing-max-bytes", type=int, default=16000)
    parser.add_argument("--programming-max-bytes", type=int, default=24000)
    args = parser.parse_args()

    routing_offsets = [
        139500, 141000, 143000, 145000, 147000, 149000, 151000, 153000,
        155000, 157000, 159000, 161000, 163000, 165000, 167000, 169000,
        171000, 173000,
    ]
    programming_offsets = [
        0, 5000, 10000, 15000, 20000, 28000, 36000, 44000, 52000, 60000,
        68000, 76000, 84000, 92000, 100000, 108000, 116000, 124000, 132000,
    ]

    routing = _collect_task(
        "routing",
        routing_offsets,
        40,
        args.routing_max_bytes,
        args.routing_count,
        max_per_group=2,
    )
    programming = _collect_task(
        "programming",
        programming_offsets,
        40,
        args.programming_max_bytes,
        args.programming_count,
        max_per_group=2,
    )
    all_items = routing + programming
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as writer:
        for item in all_items:
            writer.write(json.dumps(item, ensure_ascii=False) + "\n")

    for name, bucket in (("routing", routing), ("programming", programming)):
        if not bucket:
            print(f"{name}: count=0")
            continue
        lengths = [int(row["byte_len"]) for row in bucket]
        print(
            f"{name}: count={len(bucket)} bytes=[{min(lengths)},{max(lengths)}] "
            f"mean={sum(lengths)/len(lengths):.1f}"
        )


if __name__ == "__main__":
    main()
