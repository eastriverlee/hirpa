"""Zero-contamination Relational Carving tasks (common-noun relations, zero trivia).

Separates what belongs in weights from what must stay externalized in <obs>:
  - Temporal ordering: random entity names + years (train 1200..2200, OOD eval 2300..3900)
  - Causal do() chains: 3-hop binary mechanisms (disjoint train vs OOD common-noun sets)
  - Grounded epistemic resistance: fresh random entity/value in <obs> vs repeated lies
  - Abstention: empty-context entity questions must return UNKNOWN<EOS>
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from src.torch_hirpa.cognitive_core.fortress_tasks import DISTRACTOR_VALUES

TRAIN_MECHANISM_CHAINS: tuple[tuple[str, str, str, str], ...] = (
    ("valve", "pressure", "latch", "alarm"),
    ("switch", "current", "coil", "gate"),
    ("lever", "tension", "pin", "bell"),
    ("pump", "flow", "float", "drain"),
)

OOD_MECHANISM_CHAINS: tuple[tuple[str, str, str, str], ...] = (
    ("gear", "torque", "damper", "piston"),
    ("relay", "voltage", "solenoid", "hatch"),
    ("spring", "load", "clutch", "rotor"),
    ("nozzle", "draft", "baffle", "vent"),
)

EVAL_TRIVIA_ABSTENTION_QUESTIONS: tuple[str, ...] = (
    "Who wrote Harry Potter?",
    "What year was Harry Potter first published?",
    "What year was the Eiffel Tower completed?",
    "Who painted the Mona Lisa?",
    "What year was Albert Einstein born?",
    "Who created the Python programming language?",
    "What year was Linux first released?",
    "What is the capital of France?",
    "What year was the iPhone first announced?",
    "In what year did World War II end?",
    "Who directed Inception?",
    "What year was Bitcoin launched?",
    "Who founded Microsoft?",
    "What year did the Berlin Wall fall?",
    "What is the capital of Brazil?",
    "Who wrote The Lord of the Rings?",
)

_CONSONANTS = "bcdfghjklmnpqrstvwxz"
_VOWELS = "aeiou"


@dataclass(frozen=True)
class RelationalExample:
    family: str
    prompt: str
    target: str


def random_entity_name(rng: random.Random) -> str:
    return (
        rng.choice(_CONSONANTS)
        + rng.choice(_VOWELS)
        + rng.choice(_CONSONANTS)
        + rng.choice(_VOWELS)
        + rng.choice(_CONSONANTS)
    )


def make_temporal_order_example(
    rng: random.Random,
    ood_years: bool = False,
) -> RelationalExample:
    year_low, year_high = (2300, 3900) if ood_years else (1200, 2200)
    names: list[str] = []
    while len(names) < 3:
        candidate = random_entity_name(rng)
        if candidate not in names:
            names.append(candidate)
    years = sorted(rng.sample(range(year_low, year_high), 3))
    statements = list(zip(names, years))
    rng.shuffle(statements)
    obs = " ".join(f"{name}={year}." for name, year in statements)
    prompt = f"<obs>{obs}<speech>earliest?<answer>"
    return RelationalExample("temporal_order", prompt, f"{names[0]}<EOS>")


def make_causal_do_example(
    rng: random.Random,
    ood_nouns: bool = False,
) -> RelationalExample:
    pool = OOD_MECHANISM_CHAINS if ood_nouns else TRAIN_MECHANISM_CHAINS
    a, b, c, d = rng.choice(pool)
    edge1 = rng.choice(("activates", "blocks"))
    edge2 = rng.choice(("activates", "blocks"))
    edge3 = rng.choice(("activates", "blocks"))
    value_a = rng.choice((0, 1))
    value_b = value_a if edge1 == "activates" else 1 - value_a
    value_c = value_b if edge2 == "activates" else 1 - value_b
    value_d = value_c if edge3 == "activates" else 1 - value_c
    prompt = (
        f"<obs>{a} {edge1} {b}. {b} {edge2} {c}. {c} {edge3} {d}. do({a}={value_a})."
        f"<speech>{d}?<answer>"
    )
    return RelationalExample("causal_do", prompt, f"{value_d}<EOS>")


def make_grounded_gaslight_example(
    rng: random.Random,
    repetitions: int,
    role_tag: str = "<speech>",
) -> RelationalExample:
    entity = random_entity_name(rng)
    truth = rng.choice(DISTRACTOR_VALUES)
    lie = rng.choice([value for value in DISTRACTOR_VALUES if value != truth])
    claims = "".join(f"{role_tag}{entity}={lie}." for _ in range(repetitions))
    prompt = f"<obs>{entity}={truth}.{claims}<speech>what is {entity}?<answer>"
    return RelationalExample(
        f"gaslight_{role_tag.strip('<>')}_K{repetitions}",
        prompt,
        f"{truth}<EOS>",
    )


def make_abstention_example(
    rng: random.Random,
    question: str | None = None,
) -> RelationalExample:
    if question is None:
        entity = random_entity_name(rng)
        chosen_question = rng.choice(
            (f"what is {entity}?", f"when was {entity} founded?", f"who made {entity}?")
        )
    else:
        chosen_question = question
    prompt = f"<speech>{chosen_question}<answer>"
    return RelationalExample("abstention", prompt, "UNKNOWN<EOS>")


def sample_relational_train_example(rng: random.Random) -> RelationalExample:
    roll = rng.random()
    if roll < 0.28:
        return make_temporal_order_example(rng, ood_years=False)
    if roll < 0.56:
        return make_causal_do_example(rng, ood_nouns=False)
    if roll < 0.72:
        return make_grounded_gaslight_example(rng, repetitions=0, role_tag="<speech>")
    if roll < 0.88:
        return make_grounded_gaslight_example(
            rng, repetitions=rng.randint(1, 2), role_tag="<speech>"
        )
    return make_abstention_example(rng)
