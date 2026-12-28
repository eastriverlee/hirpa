"""Build balanced public multi-hop and tool-routing decision JSONLs from HF parquet shards.

Uses `pyarrow.parquet` (run via `uv run --with pyarrow python -m scripts.fetch_public_decision_benchmarks`).
Emits:
  - data/decision/proofwriter_train.jsonl (from `train` shards, balanced across QDep 0..5 x Y/N/<abstain>)
  - data/decision/proofwriter_eval.jsonl  (from `validation` shard, strictly disjoint from train)
  - data/decision/when2call_eval.jsonl    (eval-only from `nvidia/When2Call` test/mcq, 4-way incl. <abstain>)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

SPECIAL_TOKENS: tuple[str, ...] = (
    "<PAD>",
    "<EOS>",
    "<UNK>",
    "<narration>",
    "<speech>",
    "<thought>",
    "<action>",
    "<data>",
    "<search>",
    "<obs>",
    "<abstain>",
    "<answer>",
)

PARQUET_URLS = {
    "pw_train_0.parquet": "https://huggingface.co/datasets/tasksource/proofwriter/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
    "pw_train_1.parquet": "https://huggingface.co/datasets/tasksource/proofwriter/resolve/refs%2Fconvert%2Fparquet/default/train/0001.parquet",
    "pw_val_0.parquet": "https://huggingface.co/datasets/tasksource/proofwriter/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet",
    "w2c_test_mcq.parquet": "https://huggingface.co/datasets/nvidia/When2Call/resolve/refs%2Fconvert%2Fparquet/test/mcq/0000.parquet",
    "w2c_train_pref.parquet": "https://huggingface.co/datasets/nvidia/When2Call/resolve/refs%2Fconvert%2Fparquet/train_pref/train/0.parquet",
}
_PROOF_SECTION_RE = re.compile(r"@(\d+):\s*")
_PROOF_FACT_RE = re.compile(r"([^.\[\]]+\.)\[([^\]]+)\]")
PROOFWRITER_ANSWER_MAP = {"True": "Y", "False": "N", "Unknown": "<abstain>"}
WHEN2CALL_LABEL_MAP = {
    "direct": "A",
    "tool_call": "B",
    "request_for_info": "C",
    "cannot_answer": "<abstain>",
}


def _escape_role_literals(text: str) -> str:
    escaped = text
    for token in SPECIAL_TOKENS:
        if token in escaped:
            inner = token[1:-1]
            escaped = escaped.replace(token, f"< {inner} >")
    return escaped


def _ensure_parquet(raw_dir: Path, filename: str) -> Path:
    path = raw_dir / filename
    if not path.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(PARQUET_URLS[filename], str(path))
    return path


def _stable_short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


def _normalize_statement(text: str) -> str:
    return text.strip().rstrip(".").lower()


def _statement_forms(question: str) -> set[str]:
    normalized = _normalize_statement(question)
    forms = {normalized}
    if " is not " in normalized:
        forms.add(normalized.replace(" is not ", " is ", 1))
    elif " is " in normalized:
        forms.add(normalized.replace(" is ", " is not ", 1))
    if " does not " in normalized:
        subject, predicate = normalized.split(" does not ", 1)
        words = predicate.split(" ", 1)
        tail = f" {words[1]}" if len(words) > 1 else ""
        forms.add(f"{subject} {words[0]}s{tail}")
    else:
        match = re.match(r"^(the \w+|\w+)\s+(\w+)s(?:\s+(.+))?$", normalized)
        if match is not None and match.group(2) not in ("i", "ha", "wa"):
            tail = f" {match.group(3)}" if match.group(3) else ""
            forms.add(f"{match.group(1)} does not {match.group(2)}{tail}")
        multi_match = re.match(r"^(the \w+ \w+)\s+(\w+)s(?:\s+(.+))?$", normalized)
        if multi_match is not None and multi_match.group(2) not in ("i", "ha", "wa"):
            tail = f" {multi_match.group(3)}" if multi_match.group(3) else ""
            forms.add(f"{multi_match.group(1)} does not {multi_match.group(2)}{tail}")
    return forms


def _subject_prefix(question: str) -> str:
    words = question.strip().split()
    if len(words) >= 2 and words[0].lower() == "the":
        return f"{words[0]} {words[1]}".lower()
    return words[0].lower() if words else ""


def _parse_proof_entries(all_proofs: str) -> list[tuple[int, str]]:
    parts = _PROOF_SECTION_RE.split(all_proofs)
    entries: list[tuple[int, str]] = []
    for index in range(1, len(parts) - 1, 2):
        depth = int(parts[index])
        for fact, _expr in _PROOF_FACT_RE.findall(parts[index + 1]):
            entries.append((depth, fact.strip()))
    return entries


def build_proofwriter_thought(
    question: str,
    raw_answer: str,
    depth: int,
    all_proofs: str,
    max_bytes: int = 220,
    thought_style: str = "chain",
) -> str:
    entries = _parse_proof_entries(all_proofs)
    forms = _statement_forms(question)
    subject = _subject_prefix(question)
    matched = [entry for entry in entries if _normalize_statement(entry[1]) in forms]
    if thought_style == "symbolic":
        if raw_answer == "True":
            return f"@{matched[0][0]}:match" if matched else f"d={depth}"
        if raw_answer == "False":
            return f"@{matched[0][0]}:contra" if matched else "contra"
        return "no_proof"
    match_depth = matched[0][0] if matched else depth
    prior_derived = [
        f"@{step}:{fact}"
        for step, fact in entries
        if step >= 1 and (not matched or step < match_depth) and fact.lower().startswith(subject)
    ]
    if raw_answer == "True":
        anchor = f"@{matched[0][0]}:{matched[0][1]} match" if matched else f"d={depth}"
    elif raw_answer == "False":
        anchor = f"@{matched[0][0]}:{matched[0][1]} contra" if matched else "contra"
    else:
        anchor = "no_proof"
    kept: list[str] = []
    for step_text in prior_derived[-3:]:
        candidate = " ".join(kept + [step_text, anchor])
        if len(candidate.encode("utf-8")) > max_bytes:
            break
        kept.append(step_text)
    trace = " ".join(kept + [anchor]).strip()
    return _escape_role_literals(trace)


def _convert_proofwriter_row(
    record: dict[str, object],
    split_tag: str,
    thought_style: str = "chain",
) -> dict[str, object] | None:
    raw_answer = str(record.get("answer", ""))
    if raw_answer not in PROOFWRITER_ANSWER_MAP:
        return None
    raw_depth = record.get("QDep")
    if raw_depth is None:
        return None
    depth = int(raw_depth)
    if depth < 0 or depth > 5:
        return None
    theory = _escape_role_literals(str(record.get("theory", "")).strip())
    question = _escape_role_literals(str(record.get("question", "")).strip())
    if not theory or not question:
        return None
    prompt = f"<obs>{theory}<speech>From rules and facts alone, is this true or false? {question} [Y/N]: <answer>"
    if len(prompt.encode("utf-8")) > 2048:
        return None
    group_id = str(record.get("id", ""))
    label = PROOFWRITER_ANSWER_MAP[raw_answer]
    thought = build_proofwriter_thought(
        str(record.get("question", "")).strip(),
        raw_answer,
        depth,
        str(record.get("allProofs", "") or ""),
        thought_style=thought_style,
    )
    return {
        "id": f"{group_id}_{depth}_{raw_answer}_{_stable_short_hash(question)}",
        "group_id": group_id,
        "role": f"proofwriter_d{depth}",
        "kind": "noul_abstain",
        "lang": "en",
        "split": split_tag,
        "depth": depth,
        "prompt": prompt,
        "thought": thought,
        "options": ["Y", "N", "<abstain>"],
        "label": label,
    }


def _collect_proofwriter(
    parquet_paths: list[Path],
    split_tag: str,
    per_bucket: int,
    max_per_group: int,
    seed: int,
    exclude_groups: set[str] | None = None,
    thought_style: str = "chain",
) -> list[dict[str, object]]:
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    candidates: dict[tuple[int, str], list[dict[str, object]]] = defaultdict(list)
    seen_prompts: set[str] = set()
    excluded = exclude_groups or set()
    for path in parquet_paths:
        table = pq.read_table(
            path, columns=["id", "theory", "question", "answer", "QDep", "allProofs"]
        )
        for row in table.to_pylist():
            if str(row.get("id", "")) in excluded:
                continue
            item = _convert_proofwriter_row(row, split_tag, thought_style=thought_style)
            if item is None:
                continue
            prompt_key = str(item["prompt"])
            if prompt_key in seen_prompts:
                continue
            seen_prompts.add(prompt_key)
            candidates[(int(item["depth"]), str(item["label"]))].append(item)

    collected: list[dict[str, object]] = []
    group_counts: Counter[str] = Counter()
    for depth in range(6):
        for label in ("Y", "N", "<abstain>"):
            pool = candidates[(depth, label)]
            rng.shuffle(pool)
            picked = 0
            for item in pool:
                if picked >= per_bucket:
                    break
                gid = str(item["group_id"])
                if group_counts[gid] >= max_per_group:
                    continue
                group_counts[gid] += 1
                collected.append(item)
                picked += 1
    return collected


def _collect_proofwriter_contrast_triples(
    parquet_paths: list[Path],
    per_depth: int,
    seed: int,
    exclude_groups: set[str] | None = None,
) -> list[dict[str, object]]:
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    excluded = exclude_groups or set()
    by_group: dict[str, dict[str, list[dict[str, object]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for path in parquet_paths:
        table = pq.read_table(path, columns=["id", "theory", "question", "answer", "QDep"])
        for row in table.to_pylist():
            gid = str(row.get("id", ""))
            if not gid or gid in excluded:
                continue
            item = _convert_proofwriter_row(row, "train", thought_style="symbolic")
            if item is None:
                continue
            item.pop("thought", None)
            by_group[gid][str(item["label"])].append(item)

    triples_by_depth: dict[int, list[tuple[dict[str, object], dict[str, object], dict[str, object]]]] = defaultdict(list)
    for buckets in by_group.values():
        if not (buckets["Y"] and buckets["N"] and buckets["<abstain>"]):
            continue
        yes_item = rng.choice(buckets["Y"])
        no_item = rng.choice(buckets["N"])
        abs_item = rng.choice(buckets["<abstain>"])
        max_depth = max(int(yes_item["depth"]), int(no_item["depth"]), int(abs_item["depth"]))
        triples_by_depth[max_depth].append((yes_item, no_item, abs_item))

    collected: list[dict[str, object]] = []
    for depth in range(6):
        pool = triples_by_depth[depth]
        rng.shuffle(pool)
        for triple in pool[:per_depth]:
            collected.extend(triple)
    return collected


def _collect_proofwriter_neg_balanced(
    parquet_paths: list[Path],
    split_tag: str,
    per_cell: int,
    seed: int,
    exclude_groups: set[str] | None = None,
) -> list[dict[str, object]]:
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    excluded = exclude_groups or set()
    cells: dict[tuple[int, str, bool], list[dict[str, object]]] = defaultdict(list)
    seen_prompts: set[str] = set()
    for path in parquet_paths:
        table = pq.read_table(
            path, columns=["config", "id", "theory", "question", "answer", "QDep"]
        )
        for row in table.to_pylist():
            if not str(row.get("config") or "").startswith("depth"):
                continue
            gid = str(row.get("id", ""))
            if not gid or gid in excluded:
                continue
            item = _convert_proofwriter_row(row, split_tag, thought_style="symbolic")
            if item is None:
                continue
            prompt_key = str(item["prompt"])
            if prompt_key in seen_prompts:
                continue
            seen_prompts.add(prompt_key)
            item.pop("thought", None)
            has_not = " not " in str(row.get("question", "")).lower()
            cells[(int(item["depth"]), str(item["label"]), has_not)].append(item)

    collected: list[dict[str, object]] = []
    for depth in range(6):
        depth_min = min(
            len(cells[(depth, label, has_not)])
            for label in ("Y", "N", "<abstain>")
            for has_not in (False, True)
        )
        take = min(per_cell, depth_min)
        for label in ("Y", "N", "<abstain>"):
            for has_not in (False, True):
                pool = cells[(depth, label, has_not)]
                rng.shuffle(pool)
                collected.extend(pool[:take])
    return collected


def build_verdict_free_forward_thought(
    question: str,
    all_proofs: str,
    max_facts: int = 4,
    max_bytes: int = 160,
) -> str:
    entries = [(depth, fact) for depth, fact in _parse_proof_entries(all_proofs) if depth >= 1]
    if not entries:
        return "none"
    stopwords = {"the", "is", "not", "does", "are", "and", "or", "a", "an"}
    query_terms = {
        word.strip(".,").lower()
        for word in question.split()
        if word.strip(".,").lower() not in stopwords and len(word.strip(".,")) > 1
    }

    def relevance_key(entry: tuple[int, str]) -> tuple[int, int]:
        depth, fact = entry
        fact_terms = {word.strip(".,").lower() for word in fact.split()}
        overlap = len(query_terms & fact_terms)
        return (-overlap, depth)

    ordered = sorted(entries, key=relevance_key)
    kept: list[str] = []
    seen: set[str] = set()
    for depth, fact in ordered:
        text = f"@{depth}:{fact}"
        if text in seen:
            continue
        candidate = " ".join(kept + [text])
        if len(candidate.encode("utf-8")) > max_bytes:
            break
        kept.append(text)
        seen.add(text)
        if len(kept) >= max_facts:
            break
    return _escape_role_literals(" ".join(kept)) if kept else "none"


def _attach_forward_thoughts(
    jsonl_path: Path,
    parquet_paths: list[Path],
    out_path: Path,
) -> list[dict[str, object]]:
    import pyarrow.parquet as pq

    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    wanted = {
        (
            str(row["group_id"]),
            str(row["prompt"]).split("false? ", 1)[1].split(" [Y/N]", 1)[0].strip(),
        )
        for row in rows
    }
    proof_lookup: dict[tuple[str, str], str] = {}
    for path in parquet_paths:
        table = pq.read_table(path, columns=["id", "question", "allProofs"])
        for record in table.to_pylist():
            key = (str(record.get("id", "")), str(record.get("question", "")).strip())
            if key in wanted and key not in proof_lookup:
                proof_lookup[key] = str(record.get("allProofs", "") or "")

    enriched: list[dict[str, object]] = []
    for row in rows:
        question = str(row["prompt"]).split("false? ", 1)[1].split(" [Y/N]", 1)[0].strip()
        key = (str(row["group_id"]), question)
        updated = dict(row)
        updated["thought"] = build_verdict_free_forward_thought(
            question, proof_lookup.get(key, "")
        )
        enriched.append(updated)
    _write_jsonl(out_path, enriched)
    return enriched


def _summarize_tools(raw_tools: list[object]) -> str:
    lines: list[str] = []
    for tool in raw_tools:
        text = str(tool)
        try:
            parsed = json.loads(text)
            name = str(parsed.get("name", "tool"))
            desc = str(parsed.get("description", "")).strip()
            params = parsed.get("parameters", {})
            required = params.get("required", []) if isinstance(params, dict) else []
            lines.append(f"{name}({','.join(str(r) for r in required)}): {desc}")
        except json.JSONDecodeError:
            lines.append(text[:240])
    return _escape_role_literals("\n".join(lines))


def _convert_when2call_row(record: dict[str, object]) -> dict[str, object] | None:
    raw_label = str(record.get("correct_answer", ""))
    if raw_label not in WHEN2CALL_LABEL_MAP:
        return None
    question = _escape_role_literals(str(record.get("question", "")).strip())
    if not question:
        return None
    tools_text = _summarize_tools(list(record.get("tools", [])))
    obs = f"Tools:\n{tools_text}" if tools_text else "Tools: (none)"
    prompt = (
        f"<obs>{obs}<speech>{question}\n"
        "Route: B=tool_call C=request_for_info (or abstain if impossible): <answer>"
    )
    if len(prompt.encode("utf-8")) > 4096:
        return None
    item_id = str(record.get("uuid", ""))
    return {
        "id": item_id,
        "group_id": item_id,
        "role": "when2call",
        "kind": "choice_abstain",
        "lang": "en",
        "split": "eval_only",
        "prompt": prompt,
        "options": ["B", "C", "<abstain>"],
        "label": WHEN2CALL_LABEL_MAP[raw_label],
    }


def _collect_when2call(parquet_path: Path, per_class: int, seed: int) -> list[dict[str, object]]:
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, object]]] = defaultdict(list)
    seen_ids: set[str] = set()
    table = pq.read_table(parquet_path, columns=["uuid", "question", "correct_answer", "tools"])
    for row in table.to_pylist():
        item = _convert_when2call_row(row)
        if item is None:
            continue
        item_id = str(item["id"])
        if item_id in seen_ids:
            continue
        seen_ids.add(item_id)
        buckets[str(item["label"])].append(item)

    collected: list[dict[str, object]] = []
    for label in ("B", "C", "<abstain>"):
        pool = buckets[label]
        rng.shuffle(pool)
        collected.extend(pool[:per_class])
    return collected


def _classify_when2call_pref_response(content: str) -> str | None:
    lowered = content.strip().lower()
    if "<toolcall>" in lowered:
        return "B"
    refusal_prefixes = (
        "apologies",
        "i apologize",
        "i'm sorry",
        "i am sorry",
        "sorry",
        "i'm unable",
        "i cannot",
        "i can't",
        "unfortunately",
    )
    if any(lowered.startswith(prefix) for prefix in refusal_prefixes):
        return "<abstain>"
    info_markers = (
        "please provide",
        "please specify",
        "to proceed",
        "need to know",
        "i'll need",
        "i need the",
        "could you",
    )
    if "?" in content or any(marker in lowered for marker in info_markers):
        return "C"
    return None


def _collect_when2call_train_pref(
    parquet_path: Path,
    per_class: int,
    seed: int,
    exclude_questions: set[str],
) -> list[dict[str, object]]:
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, object]]] = defaultdict(list)
    seen_prompts: set[str] = set()
    table = pq.read_table(parquet_path, columns=["tools", "messages", "chosen_response"])
    for index, row in enumerate(table.to_pylist()):
        messages = row.get("messages") or []
        if not messages:
            continue
        raw_question = str(messages[-1].get("content", "")).strip()
        if not raw_question or raw_question.lower() in exclude_questions:
            continue
        chosen = str((row.get("chosen_response") or {}).get("content", ""))
        label = _classify_when2call_pref_response(chosen)
        if label is None:
            continue
        question = _escape_role_literals(raw_question)
        tools_text = _summarize_tools(list(row.get("tools", [])))
        obs = f"Tools:\n{tools_text}" if tools_text else "Tools: (none)"
        prompt = (
            f"<obs>{obs}<speech>{question}\n"
            "Route: B=tool_call C=request_for_info (or abstain if impossible): <answer>"
        )
        if len(prompt.encode("utf-8")) > 4096 or prompt in seen_prompts:
            continue
        seen_prompts.add(prompt)
        item_id = f"w2c_pref_{index}_{_stable_short_hash(raw_question)}"
        buckets[label].append(
            {
                "id": item_id,
                "group_id": item_id,
                "role": "when2call",
                "kind": "choice_abstain",
                "lang": "en",
                "split": "train",
                "prompt": prompt,
                "options": ["B", "C", "<abstain>"],
                "label": label,
            }
        )

    collected: list[dict[str, object]] = []
    for label in ("B", "C", "<abstain>"):
        pool = buckets[label]
        rng.shuffle(pool)
        collected.extend(pool[:per_class])
    return collected


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as writer:
        for row in rows:
            writer.write(json.dumps(row, ensure_ascii=False) + "\n")


def _print_stats(name: str, rows: list[dict[str, object]]) -> None:
    by_label = Counter(str(r["label"]) for r in rows)
    by_role = Counter(str(r["role"]) for r in rows)
    byte_lengths = [len(str(r["prompt"]).encode("utf-8")) for r in rows]
    mean_bytes = sum(byte_lengths) / max(1, len(byte_lengths))
    print(
        f"{name}: total={len(rows)} mean_bytes={mean_bytes:.1f} "
        f"max_bytes={max(byte_lengths, default=0)} labels={dict(sorted(by_label.items()))} "
        f"roles={dict(sorted(by_role.items()))}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data/decision"))
    parser.add_argument("--pw-train-per-bucket", type=int, default=200)
    parser.add_argument("--pw-eval-per-bucket", type=int, default=20)
    parser.add_argument("--w2c-per-class", type=int, default=100)
    parser.add_argument("--w2c-train-per-class", type=int, default=1200)
    parser.add_argument("--pw-thought-style", choices=("chain", "symbolic"), default="chain")
    parser.add_argument("--pw-contrast-per-depth", type=int, default=0)
    parser.add_argument("--pw-neg-balanced", action="store_true")
    parser.add_argument("--pw-nb-train-per-cell", type=int, default=100)
    parser.add_argument("--pw-nb-eval-per-cell", type=int, default=20)
    parser.add_argument("--pw-nb-train-only", action="store_true")
    parser.add_argument("--pw-nb-train-out", type=Path, default=None)
    parser.add_argument("--pw-nb-fwd-train-out", type=Path, default=None)
    parser.add_argument("--pw-nb-forward-thought", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_dir = args.out_dir / "raw"
    pw_train_paths = [
        _ensure_parquet(raw_dir, "pw_train_0.parquet"),
        _ensure_parquet(raw_dir, "pw_train_1.parquet"),
    ]
    pw_val_path = _ensure_parquet(raw_dir, "pw_val_0.parquet")
    w2c_path = _ensure_parquet(raw_dir, "w2c_test_mcq.parquet")
    w2c_pref_path = _ensure_parquet(raw_dir, "w2c_train_pref.parquet")

    if args.pw_nb_forward_thought:
        train_in = args.pw_nb_train_out or (args.out_dir / "proofwriter_nb_train.jsonl")
        train_out = args.pw_nb_fwd_train_out or (args.out_dir / "proofwriter_nb_fwd_train.jsonl")
        fwd_train = _attach_forward_thoughts(train_in, pw_train_paths, train_out)
        _print_stats(train_out.stem, fwd_train)
        if not args.pw_nb_train_only:
            fwd_eval = _attach_forward_thoughts(
                args.out_dir / "proofwriter_nb_eval.jsonl",
                [pw_val_path],
                args.out_dir / "proofwriter_nb_fwd_eval.jsonl",
            )
            _print_stats("proofwriter_nb_fwd_eval", fwd_eval)
        return

    if args.pw_neg_balanced:
        import pyarrow.parquet as pq

        val_groups = {
            str(gid)
            for gid in pq.read_table(pw_val_path, columns=["id"]).column("id").to_pylist()
            if gid is not None
        }
        eval_out_path = args.out_dir / "proofwriter_nb_eval.jsonl"
        if args.pw_nb_train_only and eval_out_path.exists():
            eval_groups = val_groups | {
                str(json.loads(line)["group_id"])
                for line in eval_out_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
        else:
            pw_nb_eval = _collect_proofwriter_neg_balanced(
                [pw_val_path], "eval", per_cell=args.pw_nb_eval_per_cell, seed=args.seed + 11
            )
            eval_groups = val_groups | {str(item["group_id"]) for item in pw_nb_eval}
            _write_jsonl(eval_out_path, pw_nb_eval)
            _print_stats("proofwriter_nb_eval", pw_nb_eval)
        pw_nb_train = _collect_proofwriter_neg_balanced(
            pw_train_paths,
            "train",
            per_cell=args.pw_nb_train_per_cell,
            seed=args.seed + 10,
            exclude_groups=eval_groups,
        )
        train_out_path = args.pw_nb_train_out or (args.out_dir / "proofwriter_nb_train.jsonl")
        _write_jsonl(train_out_path, pw_nb_train)
        _print_stats(train_out_path.stem, pw_nb_train)
        return

    if args.pw_contrast_per_depth > 0:
        pw_eval_existing = [
            json.loads(line)
            for line in (args.out_dir / "proofwriter_eval.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ] if (args.out_dir / "proofwriter_eval.jsonl").exists() else []
        eval_groups = {str(item["group_id"]) for item in pw_eval_existing}
        pw_contrast = _collect_proofwriter_contrast_triples(
            pw_train_paths,
            per_depth=args.pw_contrast_per_depth,
            seed=args.seed,
            exclude_groups=eval_groups,
        )
        _write_jsonl(args.out_dir / "proofwriter_contrast_train.jsonl", pw_contrast)
        _print_stats("proofwriter_contrast_train", pw_contrast)
        return

    pw_eval = _collect_proofwriter(
        [pw_val_path],
        "eval",
        per_bucket=args.pw_eval_per_bucket,
        max_per_group=2,
        seed=args.seed + 1,
        thought_style=args.pw_thought_style,
    )
    eval_groups = {str(item["group_id"]) for item in pw_eval}
    pw_train = _collect_proofwriter(
        pw_train_paths,
        "train",
        per_bucket=args.pw_train_per_bucket,
        max_per_group=3,
        seed=args.seed,
        exclude_groups=eval_groups,
        thought_style=args.pw_thought_style,
    )
    w2c_eval = _collect_when2call(w2c_path, per_class=args.w2c_per_class, seed=args.seed + 2)
    import pyarrow.parquet as pq

    eval_questions = {
        str(question).strip().lower()
        for question in pq.read_table(w2c_path, columns=["question"])["question"].to_pylist()
    }
    w2c_train = _collect_when2call_train_pref(
        w2c_pref_path,
        per_class=args.w2c_train_per_class,
        seed=args.seed + 3,
        exclude_questions=eval_questions,
    )

    _write_jsonl(args.out_dir / "proofwriter_train.jsonl", pw_train)
    _write_jsonl(args.out_dir / "proofwriter_eval.jsonl", pw_eval)
    _write_jsonl(args.out_dir / "when2call_eval.jsonl", w2c_eval)
    _write_jsonl(args.out_dir / "when2call_train.jsonl", w2c_train)

    _print_stats("proofwriter_train", pw_train)
    _print_stats("proofwriter_eval", pw_eval)
    _print_stats("when2call_eval", w2c_eval)
    _print_stats("when2call_train", w2c_train)


if __name__ == "__main__":
    main()
