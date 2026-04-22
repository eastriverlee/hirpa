"""Generate definition → word training examples from a dictionary JSON.

For every (word, definition) entry, emit several Q/A variants that
ask the model to name the word given its meaning. Output is in the
same `<schema>...</schema>\\nQ: ...\\nA: {...}` format as
`build_openrouter_corpus.py` so it mixes cleanly with the rest of the
training corpus.

Why definition → word (and not the reverse):
- The answer is a single word → tight, verifiable supervision.
- Definitions already exist (lexicographers wrote them); synthesising
  the answer side is trivial.
- Teaches the model to compress meaning into a label — the core
  semantic skill absent from TinyStories-only training.

Usage:
    pixi run python scripts/build_dictionary_corpus.py \\
        --dictionary data/real/webster_1913.json \\
        --output data/mixed/dictionary_en.txt \\
        --language-code en \\
        --templates-per-entry 2 \\
        --max-definition-length 240 \\
        --min-word-length 3 \\
        --max-word-length 18 \\
        --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import re


ENGLISH_TEMPLATES = [
    "What word means \"{definition}\"?",
    "Which single English word is defined as: {definition}",
    "Name the word: {definition}",
    "Identify the term whose definition is \"{definition}\".",
    "Given the meaning \"{definition}\", what is the word?",
    "Define by keyword — {definition}",
]


def pick_templates_for_language(language_code: str) -> list[str]:
    # English templates by default; multilingual templates follow the same
    # slot convention so extending to other languages is a one-liner.
    if language_code == "en":
        return ENGLISH_TEMPLATES
    raise ValueError(f"no templates registered for language_code={language_code!r}")


def clean_definition(raw_definition: str, max_length: int) -> str:
    collapsed = re.sub(r"\s+", " ", raw_definition).strip()
    if len(collapsed) > max_length:
        collapsed = collapsed[: max_length - 1].rstrip() + "…"
    return collapsed


def is_informative_definition(cleaned_definition: str) -> bool:
    # Reject cross-reference stubs that tell the reader to look elsewhere.
    lowered = cleaned_definition.lower()
    if lowered.startswith("see ") and len(cleaned_definition) < 40:
        return False
    if lowered.startswith("same as "):
        return False
    if lowered.startswith("plural of ") and len(cleaned_definition) < 40:
        return False
    if cleaned_definition.startswith("Of or ") and len(cleaned_definition) < 40:
        return False
    return True


def is_usable_word(word: str, min_length: int, max_length: int) -> bool:
    if not (min_length <= len(word) <= max_length):
        return False
    # Reject multi-word entries, abbreviations with dots, Roman numerals, etc.
    if " " in word or "." in word or "-" in word:
        return False
    # Alphabetic only — stays within ASCII for the English dictionary.
    return word.isalpha()


def build_schema_line() -> str:
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    return "<schema>" + json.dumps(schema, ensure_ascii=False) + "</schema>"


def build_record(template: str, definition: str, word: str) -> str:
    question_line = "Q: " + template.format(definition=definition)
    answer_line = "A: " + json.dumps(
        {"answer": word}, ensure_ascii=False
    )
    return build_schema_line() + "\n" + question_line + "\n" + answer_line


def iterate_dictionary_records(
    dictionary: dict[str, str],
    language_code: str,
    templates_per_entry: int,
    max_definition_length: int,
    min_word_length: int,
    max_word_length: int,
    seed: int,
):
    random_source = random.Random(seed)
    templates = pick_templates_for_language(language_code)
    for word, raw_definition in dictionary.items():
        if not is_usable_word(word, min_word_length, max_word_length):
            continue
        cleaned_definition = clean_definition(raw_definition, max_definition_length)
        if len(cleaned_definition) < 20:
            continue
        if not is_informative_definition(cleaned_definition):
            continue
        chosen_templates = random_source.sample(
            templates, min(templates_per_entry, len(templates))
        )
        for template in chosen_templates:
            yield build_record(template, cleaned_definition, word)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dictionary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--language-code", default="en")
    parser.add_argument("--templates-per-entry", type=int, default=2)
    parser.add_argument("--max-definition-length", type=int, default=240)
    parser.add_argument("--min-word-length", type=int, default=3)
    parser.add_argument("--max-word-length", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()

    with open(arguments.dictionary, encoding="utf-8") as file_handle:
        dictionary = json.load(file_handle)
    print(f"loaded {len(dictionary)} dictionary entries")

    written = 0
    with open(arguments.output, "w", encoding="utf-8") as output_handle:
        output_handle.write(
            "# definition→word examples from "
            + arguments.dictionary + "\n"
        )
        for record in iterate_dictionary_records(
            dictionary,
            language_code=arguments.language_code,
            templates_per_entry=arguments.templates_per_entry,
            max_definition_length=arguments.max_definition_length,
            min_word_length=arguments.min_word_length,
            max_word_length=arguments.max_word_length,
            seed=arguments.seed,
        ):
            output_handle.write(record)
            output_handle.write("\n")
            written += 1
    print(f"wrote {written} Q/A records → {arguments.output}")


if __name__ == "__main__":
    main()
