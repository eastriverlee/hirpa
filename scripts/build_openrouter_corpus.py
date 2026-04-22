"""Build a training corpus that teaches OpenRouter-style structured output.

Same JSON Schema convention OpenAI / Gemini / Anthropic use for
structured output, minus the chat-messages wrapper. Each training
line is either:

  Verifiable (schema-conditioned):
    <schema>{"type":"object","properties":{...}}</schema>
    Q: What is 3 + 5?
    A: {"answer": 8}

  Prose (free-form, no schema):
    Once upon a time there was a little boy named Ben...

The model learns that when a `<schema>...</schema>` block precedes
`Q:`, the `A:` must be valid JSON conforming to that schema. Prose
lines have no schema and no Q/A markers — the model keeps its
natural-language storytelling ability intact.

Usage:
    pixi run python scripts/build_openrouter_corpus.py \\
        --prose data/real/en.txt \\
        --verifiable data/mixed/verifiable.txt \\
        --prose-weight 3 \\
        --verifiable-weight 2 \\
        --output data/mixed/phase1_openrouter.txt \\
        --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass


@dataclass
class AnswerShape:
    python_value: object
    schema: dict


def _is_boolean(text: str) -> bool:
    return text.strip().lower() in {"yes", "no", "true", "false"}


def _to_boolean(text: str) -> bool:
    return text.strip().lower() in {"yes", "true"}


def _is_signed_integer(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped[0] in "+-":
        return stripped[1:].isdigit() and len(stripped) > 1
    return stripped.isdigit()


def _to_signed_integer(text: str) -> int:
    return int(text.strip())


def detect_answer_shape(answer_text: str) -> AnswerShape:
    """Pick the narrowest JSON Schema type that fits the answer string."""
    if _is_boolean(answer_text):
        return AnswerShape(
            python_value=_to_boolean(answer_text),
            schema={"type": "boolean"},
        )
    if _is_signed_integer(answer_text):
        return AnswerShape(
            python_value=_to_signed_integer(answer_text),
            schema={"type": "integer"},
        )
    return AnswerShape(
        python_value=answer_text.strip(),
        schema={"type": "string"},
    )


def build_verifiable_record(question: str, answer_text: str) -> str:
    shape = detect_answer_shape(answer_text)
    schema = {
        "type": "object",
        "properties": {"answer": shape.schema},
        "required": ["answer"],
        "additionalProperties": False,
    }
    schema_line = "<schema>" + json.dumps(schema, ensure_ascii=False) + "</schema>"
    question_line = "Q: " + question
    answer_json = json.dumps(
        {"answer": shape.python_value}, ensure_ascii=False
    )
    answer_line = "A: " + answer_json
    return schema_line + "\n" + question_line + "\n" + answer_line


CONTINUATION_TEMPLATES = [
    'Continue: "{prefix}"',
    'Finish this story: "{prefix}"',
    'What comes next? "{prefix}"',
    'Complete the passage: "{prefix}"',
    'Continue the text: "{prefix}"',
]


def split_prose_into_continuations(
    story_text: str,
    random_source: random.Random,
    split_points_per_story: int = 3,
    min_prefix_chars: int = 20,
    min_completion_chars: int = 30,
) -> list[tuple[str, str]]:
    """Carve a story into (prefix, completion) pairs.

    Split points land on word boundaries so the prefix looks like a
    natural partial sentence. Each split produces one Q/A pair.
    """
    story_length = len(story_text)
    if story_length < min_prefix_chars + min_completion_chars:
        return []
    word_boundary_positions = [
        position for position, character in enumerate(story_text)
        if character == " "
        and min_prefix_chars <= position <= story_length - min_completion_chars
    ]
    if not word_boundary_positions:
        return []
    sample_count = min(split_points_per_story, len(word_boundary_positions))
    chosen_positions = random_source.sample(word_boundary_positions, sample_count)
    pairs: list[tuple[str, str]] = []
    for split_position in chosen_positions:
        prefix = story_text[:split_position].rstrip()
        completion = story_text[split_position:].lstrip()
        pairs.append((prefix, completion))
    return pairs


def build_prose_records(story_text: str, random_source: random.Random) -> list[str]:
    """Return one or more Q/A continuation records for a single story."""
    pairs = split_prose_into_continuations(story_text, random_source)
    records: list[str] = []
    for prefix, completion in pairs:
        template = random_source.choice(CONTINUATION_TEMPLATES)
        question_line = "Q: " + template.format(prefix=prefix)
        answer_line = "A: " + completion
        records.append(question_line + "\n" + answer_line)
    return records


def load_verifiable_pairs(path: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    with open(path, encoding="utf-8") as file_handle:
        for raw_line in file_handle:
            if raw_line.startswith("#"):
                continue
            stripped = raw_line.rstrip("\n").rstrip("\r")
            if not stripped:
                continue
            last_space = stripped.rfind(" ")
            if last_space <= 0:
                continue
            question = stripped[:last_space]
            answer = stripped[last_space + 1 :]
            pairs.append((question, answer))
    return pairs


def load_prose_lines(path: str) -> list[str]:
    lines: list[str] = []
    with open(path, encoding="utf-8") as file_handle:
        for raw_line in file_handle:
            if raw_line.startswith("#"):
                continue
            stripped = raw_line.rstrip("\n").rstrip("\r")
            if stripped:
                lines.append(stripped)
    return lines


def interleave_records(
    verifiable_records: list[str],
    prose_records: list[str],
    prose_weight: float,
    verifiable_weight: float,
    seed: int,
) -> list[str]:
    random_source = random.Random(seed)
    prose_cursor = 0
    verifiable_cursor = 0
    total_records = len(verifiable_records) + len(prose_records)
    merged: list[str] = []
    while len(merged) < total_records:
        prose_available = prose_cursor < len(prose_records)
        verifiable_available = verifiable_cursor < len(verifiable_records)
        if not prose_available and not verifiable_available:
            break
        if not prose_available:
            merged.append(verifiable_records[verifiable_cursor])
            verifiable_cursor += 1
            continue
        if not verifiable_available:
            merged.append(prose_records[prose_cursor])
            prose_cursor += 1
            continue
        picked = random_source.choices(
            ["prose", "verifiable"],
            weights=[prose_weight, verifiable_weight],
            k=1,
        )[0]
        if picked == "prose":
            merged.append(prose_records[prose_cursor])
            prose_cursor += 1
        else:
            merged.append(verifiable_records[verifiable_cursor])
            verifiable_cursor += 1
    return merged


def load_schema_records(path: str) -> list[str]:
    """Read a file produced by build_dictionary_corpus.py — each record
    is 3 non-comment lines: <schema>..., Q: ..., A: ...."""
    records: list[str] = []
    with open(path, encoding="utf-8") as file_handle:
        buffered: list[str] = []
        for raw_line in file_handle:
            if raw_line.startswith("#"):
                continue
            stripped = raw_line.rstrip("\n").rstrip("\r")
            if not stripped:
                continue
            buffered.append(stripped)
            if len(buffered) == 3:
                records.append("\n".join(buffered))
                buffered = []
    return records


def interleave_three(
    prose_records: list[str],
    verifiable_records: list[str],
    dictionary_records: list[str],
    prose_weight: float,
    verifiable_weight: float,
    dictionary_weight: float,
    seed: int,
) -> list[str]:
    random_source = random.Random(seed)
    cursors = [0, 0, 0]
    pools = [prose_records, verifiable_records, dictionary_records]
    weights = [prose_weight, verifiable_weight, dictionary_weight]
    labels = ["prose", "verifiable", "dictionary"]
    total = sum(len(pool) for pool in pools)
    merged: list[str] = []
    while len(merged) < total:
        active = [
            (index, labels[index])
            for index in range(3)
            if cursors[index] < len(pools[index])
        ]
        if not active:
            break
        active_indices = [index for index, _ in active]
        active_weights = [weights[index] for index, _ in active]
        picked = random_source.choices(
            active_indices, weights=active_weights, k=1
        )[0]
        merged.append(pools[picked][cursors[picked]])
        cursors[picked] += 1
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prose", required=True)
    parser.add_argument("--verifiable", required=True)
    parser.add_argument(
        "--dictionary", default=None,
        help="optional pre-built <schema>/Q/A dictionary records",
    )
    parser.add_argument("--prose-weight", type=float, default=3.0)
    parser.add_argument("--verifiable-weight", type=float, default=2.0)
    parser.add_argument("--dictionary-weight", type=float, default=2.0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()

    verifiable_pairs = load_verifiable_pairs(arguments.verifiable)
    prose_lines = load_prose_lines(arguments.prose)
    dictionary_records = (
        load_schema_records(arguments.dictionary)
        if arguments.dictionary else []
    )
    print(
        f"loaded {len(verifiable_pairs)} verifiable pairs, "
        f"{len(prose_lines)} prose docs, "
        f"{len(dictionary_records)} dictionary records"
    )

    verifiable_records = [
        build_verifiable_record(question, answer)
        for question, answer in verifiable_pairs
    ]
    prose_random = random.Random(arguments.seed)
    prose_records: list[str] = []
    for story in prose_lines:
        prose_records.extend(build_prose_records(story, prose_random))
    print(f"expanded to {len(prose_records)} prose continuation pairs")

    if dictionary_records:
        merged = interleave_three(
            prose_records, verifiable_records, dictionary_records,
            prose_weight=arguments.prose_weight,
            verifiable_weight=arguments.verifiable_weight,
            dictionary_weight=arguments.dictionary_weight,
            seed=arguments.seed,
        )
    else:
        merged = interleave_records(
            verifiable_records, prose_records,
            prose_weight=arguments.prose_weight,
            verifiable_weight=arguments.verifiable_weight,
            seed=arguments.seed,
        )

    with open(arguments.output, "w", encoding="utf-8") as file_handle:
        file_handle.write(
            "# OpenRouter chat-completions JSONL corpus — "
            f"prose:verifiable = {arguments.prose_weight}:{arguments.verifiable_weight}\n"
        )
        for record_json in merged:
            file_handle.write(record_json)
            file_handle.write("\n")
    print(f"wrote {len(merged)} records → {arguments.output}")


if __name__ == "__main__":
    main()
