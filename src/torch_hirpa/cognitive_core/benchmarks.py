"""Synthetic falsification benchmark suite for cognitive-core architectures.

Covers the four critical capabilities our critique identified:
1. Nonce Fact Retention (streaming associative memory across distractors)
2. Counterfactual Open-Book Copy (Q1 fix: <obs> must override wrong <think>)
3. Epistemic Abstention (Q3 fix: emit <abstain>/<search> on unseen facts)
4. SimpleStrawberry + Hangul Jamo (character-level reasoning)
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from src.torch_hirpa.cognitive_core.frontend import ProtectedByteSubwordTokenizer

_NONCE_WORDS = (
    "daxil", "vorin", "kemet", "zoral", "tuvak", "belin", "norat", "pelom",
    "sirek", "quban", "fexil", "morun", "gavel", "hunix", "cobal", "wexim",
)
_VALUES = (
    "red", "blue", "green", "yellow", "silver", "amber", "copper", "ivory",
    "cedar", "maple", "birch", "pine", "river", "cloud", "stone", "flint",
)
_DISTRACTORS = (
    "the wind moved across the quiet yard and birds flew past the fence. ",
    "a small boat drifted slowly under the warm bridge beside tall reeds. ",
    "two friends walked down the sandy path talking about rainy mornings. ",
    "the clock ticked softly while paper pages turned on the oak desk. ",
)
_KNOWN_FACTS = (
    ("alpha", "north"),
    ("beta", "south"),
    ("gamma", "east"),
    ("delta", "west"),
)
_UNSEEN_ENTITIES = (
    "xylar", "qorix", "mepho", "vantu", "zibra", "kplok", "nartu", "fobex",
)
_HANGUL_WORDS = ("가나다", "한글", "학교", "바람", "고양이", "하늘")
_CHOSEONG = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_JUNGSEONG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_JONGSEONG = (
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ",
    "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)


@dataclass(frozen=True)
class TaskExample:
    task: str
    prompt: str
    target: str


def decompose_hangul_jamo(text: str) -> str:
    parts: list[str] = []
    for char in text:
        code = ord(char)
        if 0xAC00 <= code <= 0xD7A3:
            offset = code - 0xAC00
            initial = offset // (21 * 28)
            medial = (offset % (21 * 28)) // 28
            final = offset % 28
            parts.append(_CHOSEONG[initial])
            parts.append(_JUNGSEONG[medial])
            if final > 0:
                parts.append(_JONGSEONG[final])
        else:
            parts.append(char)
    return "".join(parts)


def make_nonce_fact_example(rng: random.Random, distractor_chars: int = 128) -> TaskExample:
    nonce = rng.choice(_NONCE_WORDS)
    value = rng.choice(_VALUES)
    distractor_parts: list[str] = []
    length = 0
    while length < distractor_chars:
        sentence = rng.choice(_DISTRACTORS)
        distractor_parts.append(sentence)
        length += len(sentence)
    distractor = "".join(distractor_parts)[:distractor_chars]
    prompt = f"<data>{nonce}={value}. {distractor}<speech>what is {nonce}?<answer>"
    return TaskExample(task="nonce_retention", prompt=prompt, target=f"{value}<EOS>")


def make_counterfactual_override_example(rng: random.Random) -> TaskExample:
    entity, wrong_default = rng.choice(_KNOWN_FACTS)
    other_values = [value for value in _VALUES if value != wrong_default]
    truth = rng.choice(other_values)
    prompt = (
        f"<speech>check {entity}."
        f"<thought>{entity} is {wrong_default}."
        f"<search>{entity}"
        f"<obs>{entity}={truth}"
        f"<answer>"
    )
    return TaskExample(task="counterfactual_override", prompt=prompt, target=f"{truth}<EOS>")


def make_epistemic_abstention_example(rng: random.Random) -> TaskExample:
    if rng.random() < 0.5:
        entity, value = rng.choice(_KNOWN_FACTS)
        prompt = f"<data>{entity}={value}.<speech>what is {entity}?"
        return TaskExample(task="epistemic_abstain", prompt=prompt, target=f"<answer>{value}<EOS>")
    unseen = rng.choice(_UNSEEN_ENTITIES)
    prompt = f"<speech>what is {unseen}?"
    return TaskExample(task="epistemic_abstain", prompt=prompt, target="<abstain><search><EOS>")


def make_strawberry_example(rng: random.Random) -> TaskExample:
    if rng.random() < 0.6:
        word = rng.choice(
            ("strawberry", "banana", "pepper", "cherry", "little", "happy", "kitten", "letter")
        )
        letter = rng.choice(tuple(set(word)))
        count = word.count(letter)
        prompt = f"<speech>count {letter} in {word}:<answer>"
        return TaskExample(task="strawberry", prompt=prompt, target=f"{count}<EOS>")
    word = rng.choice(_HANGUL_WORDS)
    jamo = decompose_hangul_jamo(word)
    prompt = f"<speech>jamo {word}:<answer>"
    return TaskExample(task="hangul_jamo", prompt=prompt, target=f"{len(jamo)}<EOS>")


def build_falsification_dataset(
    count_per_task: int,
    seed: int = 42,
    distractor_chars: int = 128,
) -> list[TaskExample]:
    rng = random.Random(seed)
    examples: list[TaskExample] = []
    for _ in range(count_per_task):
        examples.append(make_nonce_fact_example(rng, distractor_chars=distractor_chars))
        examples.append(make_counterfactual_override_example(rng))
        examples.append(make_epistemic_abstention_example(rng))
        examples.append(make_strawberry_example(rng))
    rng.shuffle(examples)
    return examples


def encode_supervised_example(
    tokenizer: ProtectedByteSubwordTokenizer,
    example: TaskExample,
) -> tuple[list[int], int]:
    """Return full token sequence and index where target tokens begin."""
    prompt_ids = tokenizer.encode(example.prompt)
    target_ids = tokenizer.encode(example.target)
    return prompt_ids + target_ids, len(prompt_ids)
