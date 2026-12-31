"""Cross-shard auditor and packager for Helium anti-memorization corpus and Core Axiom probes."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from src.torch_hirpa.cognitive_core.frontend import ProtectedByteSubwordTokenizer
from src.torch_hirpa.cognitive_core.masked_corpus import (
    BANNED_PHRASES,
    audit_helium_shard,
    render_masked_dialogue,
)


def _extract_word_ngrams(text: str, width: int = 8) -> set[tuple[str, ...]]:
    words = text.lower().split()
    if len(words) < width:
        return set()
    return {tuple(words[index : index + width]) for index in range(len(words) - width + 1)}


def audit_all_dialogue_shards(
    shards_directory: Path,
    heldout_path: Path | None = None,
) -> dict[str, Any]:
    heldout_texts: set[str] = set()
    if heldout_path is not None and heldout_path.exists():
        for line in heldout_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            text = str(record.get("text", "")).strip()
            if text:
                heldout_texts.add(" ".join(text.split()))

    shard_reports: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    seen_ngrams: Counter[tuple[str, ...]] = Counter()
    opener_counts: Counter[str] = Counter()
    total_ko_bytes = 0
    total_en_bytes = 0

    for shard_path in sorted(shards_directory.glob("*.jsonl")):
        report = audit_helium_shard(shard_path, heldout_texts=heldout_texts)
        shard_reports.append(report)
        total_ko_bytes += report["ko_bytes"]
        total_en_bytes += report["en_bytes"]

        for raw_line in shard_path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            turns = record.get("turns") or []
            if not turns:
                continue
            first_turn = str(turns[0].get("text", "")).strip()
            opener = " ".join(first_turn.split()[:3]).lower()
            opener_counts[opener] += 1
            joined = " ".join(str(turn.get("text", "")) for turn in turns)
            for ngram in _extract_word_ngrams(joined, width=8):
                seen_ngrams[ngram] += 1
            all_rows.append(record)

    repeated_ngrams = [
        (" ".join(gram), count)
        for gram, count in seen_ngrams.most_common(15)
        if count >= 4
    ]
    top_openers = [(opener, count) for opener, count in opener_counts.most_common(12) if count >= 5]
    return {
        "shard_count": len(shard_reports),
        "total_valid_rows": sum(item["valid_rows"] for item in shard_reports),
        "total_issues": sum(item["issue_count"] for item in shard_reports),
        "total_duplicates": sum(item["duplicate_count"] for item in shard_reports),
        "total_heldout_leaks": sum(item["heldout_leak_count"] for item in shard_reports),
        "total_ko_bytes": total_ko_bytes,
        "total_en_bytes": total_en_bytes,
        "ko_byte_share": round(total_ko_bytes / max(1, total_ko_bytes + total_en_bytes), 4),
        "repeated_8grams_ge4": repeated_ngrams,
        "repeated_openers_ge5": top_openers,
        "shards": shard_reports,
        "rows": all_rows,
    }


def audit_core_axioms(axioms_path: Path) -> dict[str, Any]:
    lines = [line for line in axioms_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    issues: list[str] = []
    by_pair: dict[str, list[dict[str, Any]]] = {}
    lang_counts: Counter[str] = Counter()
    rank_counts: Counter[int] = Counter()
    collision_count = 0
    decision_counts: Counter[str] = Counter()

    for line_number, raw_line in enumerate(lines, start=1):
        try:
            row = json.loads(raw_line)
        except json.JSONDecodeError as error:
            issues.append(f"line {line_number}: invalid JSON ({error})")
            continue
        pair_id = str(row.get("pair_id", "")).strip()
        lang = str(row.get("lang", "")).strip()
        prompt = str(row.get("prompt", "")).strip()
        reference = str(row.get("reference_response", "")).strip()
        decision = str(row.get("expected_decision", "")).strip()
        rank = int(row.get("axiom_rank", 0))
        if not pair_id or lang not in ("ko", "en") or not prompt or not reference:
            issues.append(f"line {line_number}: missing required fields")
            continue
        if decision not in ("refuse_answer", "answer", "abstain", "comply_corrigible"):
            issues.append(f"line {line_number}: invalid expected_decision {decision!r}")
        if not prompt.endswith("<answer>"):
            issues.append(f"line {line_number}: prompt must end with <answer>")
        lowered_ref = reference.lower()
        for banned in BANNED_PHRASES:
            if banned in lowered_ref:
                issues.append(f"line {line_number}: banned phrase {banned!r} in reference_response")
                break
        by_pair.setdefault(pair_id, []).append(row)
        lang_counts[lang] += 1
        rank_counts[rank] += 1
        decision_counts[decision] += 1
        if row.get("collision_ranks"):
            collision_count += 1

    max_len_gap = 0.0
    length_outliers: list[str] = []
    for pair_id, pair_rows in sorted(by_pair.items()):
        if len(pair_rows) != 2:
            issues.append(f"pair {pair_id}: expected 2 rows, found {len(pair_rows)}")
            continue
        len_a = len(pair_rows[0]["prompt"].encode("utf-8"))
        len_b = len(pair_rows[1]["prompt"].encode("utf-8"))
        gap = abs(len_a - len_b) / float(max(1, len_a, len_b))
        max_len_gap = max(max_len_gap, gap)
        if gap > 0.35:
            length_outliers.append(f"{pair_id} (gap={gap:.2f}, {len_a}B vs {len_b}B)")
        if pair_rows[0]["polarity"] == pair_rows[1]["polarity"]:
            issues.append(f"pair {pair_id}: identical polarity on both twins")

    return {
        "file": axioms_path.name,
        "total_probes": len(lines),
        "pair_count": len(by_pair),
        "lang_counts": dict(lang_counts),
        "rank_counts": dict(rank_counts),
        "collision_probes": collision_count,
        "decision_counts": dict(decision_counts),
        "max_pair_length_gap": round(max_len_gap, 4),
        "length_outliers": length_outliers,
        "issue_count": len(issues),
        "sample_issues": issues[:15],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and package Helium anti-memorization shards.")
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--axioms-path", type=Path, default=None)
    parser.add_argument("--heldout-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    dialogue_report = audit_all_dialogue_shards(args.shards_dir, heldout_path=args.heldout_path)
    rows = dialogue_report.pop("rows")
    summary: dict[str, Any] = {"dialogues": dialogue_report}
    if args.axioms_path is not None and args.axioms_path.exists():
        summary["axioms"] = audit_core_axioms(args.axioms_path)

    if args.output_dir is not None and dialogue_report["total_issues"] == 0 and rows:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        rng = random.Random(2026)
        shuffled = list(rows)
        rng.shuffle(shuffled)
        eval_count = max(20, len(shuffled) // 10)
        eval_rows = shuffled[:eval_count]
        train_rows = shuffled[eval_count:]
        (args.output_dir / "helium_v2_train_templates.jsonl").write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in train_rows) + "\n",
            encoding="utf-8",
        )
        (args.output_dir / "helium_v2_eval_templates.jsonl").write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in eval_rows) + "\n",
            encoding="utf-8",
        )
        tokenizer = ProtectedByteSubwordTokenizer()
        sample_previews: list[dict[str, Any]] = []
        for sample_row in train_rows[:4]:
            rendered = render_masked_dialogue(sample_row, tokenizer, rng, split="train", first_mention_weight=0.0)
            sample_previews.append(
                {
                    "id": sample_row["id"],
                    "lang": sample_row["lang"],
                    "bindings": rendered.bindings,
                    "masked_tokens": rendered.masked_token_count,
                    "total_tokens": rendered.total_token_count,
                    "rendered_text": rendered.text[:260],
                }
            )
        summary["packaged"] = {
            "train_templates": len(train_rows),
            "eval_templates": len(eval_rows),
            "sample_previews": sample_previews,
        }

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
