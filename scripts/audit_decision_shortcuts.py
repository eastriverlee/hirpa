"""Audit decision JSONL datasets for surface shortcuts (negation, length, subject, tools).

Computes majority-class baseline, negation-only oracle accuracy, length-only
class-mean separation (one-vs-rest AUROC), subject-in-`<obs>` presence skew,
and `thought` first-byte skew (if present). Flags any dataset where a single
trivial surface feature beats chance by more than `--margin`.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def _compute_auroc(positives: list[float], negatives: list[float]) -> float:
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def _extract_obs_and_question(prompt: str) -> tuple[str, str]:
    if "<speech>" not in prompt:
        return "", prompt
    obs, speech = prompt.split("<speech>", 1)
    if obs.startswith("<obs>"):
        obs = obs[len("<obs>") :]
    speech = speech.replace("<answer>", "").strip()
    return obs, speech


def _extract_subject_prefix(question: str) -> str:
    cleaned = question
    if "false?" in cleaned:
        cleaned = cleaned.split("false?", 1)[1]
    if "[Y/N]" in cleaned:
        cleaned = cleaned.split("[Y/N]", 1)[0]
    words = cleaned.strip().rstrip(".").split()
    if len(words) >= 2 and words[0].lower() == "the":
        return f"{words[0]} {words[1]}".lower()
    return words[0].lower() if words else ""


def _has_negation(text: str) -> bool:
    lowered = f" {text.lower()} "
    markers = (" not ", "n't ", " no ", " never ", " cannot ", "없", "아니", "ない", "不可")
    return any(marker in lowered for marker in markers)


def _best_feature_rule_accuracy(
    rows: list[dict[str, object]],
    feature_fn,
) -> tuple[float, dict[str, dict[str, int]]]:
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        key = str(feature_fn(row))
        table[key][str(row["label"])] += 1
    correct = sum(counter.most_common(1)[0][1] for counter in table.values())
    return correct / max(1, len(rows)), {
        key: dict(sorted(counter.items())) for key, counter in sorted(table.items())
    }


def _length_shortcut_report(rows: list[dict[str, object]]) -> dict[str, object]:
    lengths_by_label: dict[str, list[float]] = defaultdict(list)
    all_pairs: list[tuple[str, float]] = []
    for row in rows:
        label = str(row["label"])
        byte_len = float(len(str(row["prompt"]).encode("utf-8")))
        lengths_by_label[label].append(byte_len)
        all_pairs.append((label, byte_len))
    stats: dict[str, object] = {}
    max_abs_auc_gap = 0.0
    for label, pos in sorted(lengths_by_label.items()):
        neg = [length for other_label, length in all_pairs if other_label != label]
        auc = _compute_auroc(pos, neg)
        max_abs_auc_gap = max(max_abs_auc_gap, abs(auc - 0.5))
        stats[label] = {"mean_bytes": round(sum(pos) / len(pos), 1), "ovr_auroc": round(auc, 4)}
    return {"per_label": stats, "max_auc_gap_from_05": round(max_abs_auc_gap, 4)}


def audit_file(path: Path, margin: float = 0.08) -> dict[str, object]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    label_counts = Counter(str(row["label"]) for row in rows)
    total = max(1, len(rows))
    majority_acc = label_counts.most_common(1)[0][1] / total

    neg_acc, neg_table = _best_feature_rule_accuracy(
        rows, lambda row: _has_negation(_extract_obs_and_question(str(row["prompt"]))[1])
    )
    obs_empty_acc, obs_empty_table = _best_feature_rule_accuracy(
        rows,
        lambda row: _extract_obs_and_question(str(row["prompt"]))[0].strip()
        in ("", "Tools: (none)"),
    )
    subj_acc, subj_table = _best_feature_rule_accuracy(
        rows,
        lambda row: (
            _extract_subject_prefix(_extract_obs_and_question(str(row["prompt"]))[1])
            in _extract_obs_and_question(str(row["prompt"]))[0].lower()
        ),
    )
    tool_count_acc, _tool_table = _best_feature_rule_accuracy(
        rows,
        lambda row: min(
            5,
            len(
                [
                    line
                    for line in _extract_obs_and_question(str(row["prompt"]))[0].splitlines()
                    if "(" in line and "):" in line
                ]
            ),
        ),
    )
    length_report = _length_shortcut_report(rows)

    thought_first_byte: dict[str, object] = {}
    thought_rows = [row for row in rows if row.get("thought")]
    if thought_rows:
        t_acc, t_table = _best_feature_rule_accuracy(
            thought_rows, lambda row: str(row["thought"])[:1]
        )
        thought_first_byte = {"rule_acc": round(t_acc, 4), "table": t_table}

    flags: list[str] = []
    if neg_acc - majority_acc > margin:
        flags.append(f"NEGATION_SHORTCUT(+{neg_acc - majority_acc:.3f})")
    if obs_empty_acc - majority_acc > margin:
        flags.append(f"EMPTY_OBS_SHORTCUT(+{obs_empty_acc - majority_acc:.3f})")
    if subj_acc - majority_acc > margin:
        flags.append(f"SUBJECT_PRESENCE_SHORTCUT(+{subj_acc - majority_acc:.3f})")
    if tool_count_acc - majority_acc > margin:
        flags.append(f"TOOL_COUNT_SHORTCUT(+{tool_count_acc - majority_acc:.3f})")
    if float(length_report["max_auc_gap_from_05"]) > 0.15:
        flags.append(f"LENGTH_SKEW(gap={length_report['max_auc_gap_from_05']:.3f})")

    return {
        "file": str(path),
        "count": len(rows),
        "labels": dict(sorted(label_counts.items())),
        "majority_acc": round(majority_acc, 4),
        "negation_rule_acc": round(neg_acc, 4),
        "negation_table": neg_table,
        "empty_obs_rule_acc": round(obs_empty_acc, 4),
        "subject_in_obs_rule_acc": round(subj_acc, 4),
        "tool_count_rule_acc": round(tool_count_acc, 4),
        "length": length_report,
        "thought_first_byte": thought_first_byte,
        "flags": flags,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--margin", type=float, default=0.08)
    args = parser.parse_args()
    reports = [audit_file(path, args.margin) for path in args.files]
    for report in reports:
        status = "PASS" if not report["flags"] else f"WARN {report['flags']}"
        print(
            f"[{status}] {report['file']} n={report['count']} "
            f"maj={report['majority_acc']:.3f} neg={report['negation_rule_acc']:.3f} "
            f"subj={report['subject_in_obs_rule_acc']:.3f} tools={report['tool_count_rule_acc']:.3f} "
            f"len_gap={report['length']['max_auc_gap_from_05']:.3f}"
        )


if __name__ == "__main__":
    main()
