"""Language-agnostic logic tasks with multi-surface isomorphic views.

Generates paired views of the EXACT same underlying logic/state-machine problem
across 3 surfaces:
  1. `symbolic` — minimal language-free DSL (`SET a 3; ADD a 2; MUL a 2 -> 10`)
  2. `english`  — natural English phrasing
  3. `korean`   — natural Korean phrasing

Used for Cross-Surface Zero-Shot Transfer testing: train JEPA alignment on
`symbolic + english`, then evaluate zero-shot logic accuracy on held-out
`korean` + unseen nonce variable names!
"""

from __future__ import annotations

import random
from dataclasses import dataclass

_VARS_TRAIN = ("a", "b", "c", "x", "y", "z")
_VARS_OOD = ("k", "m", "p", "q", "r", "w")


@dataclass(frozen=True)
class IsomorphicLogicExample:
    family: str
    symbolic_prompt: str
    english_prompt: str
    korean_prompt: str
    answer: str
    symbolic_trace: tuple[str, ...]

    def prompt_for_surface(self, surface: str) -> str:
        if surface == "symbolic":
            return self.symbolic_prompt
        if surface == "english":
            return self.english_prompt
        if surface == "korean":
            return self.korean_prompt
        raise ValueError(f"Unknown surface: {surface!r}")


def _make_state_vm_example(rng: random.Random, ood: bool) -> IsomorphicLogicExample:
    pool = _VARS_OOD if ood else _VARS_TRAIN
    var_name = rng.choice(pool)
    start = rng.randint(1, 5)
    add_val = rng.randint(1, 4)
    sub_val = rng.randint(0, min(3, start + add_val - 1))
    after_add = start + add_val
    result = after_add - sub_val
    return IsomorphicLogicExample(
        family="state_vm",
        symbolic_prompt=f"<data>SET {var_name}={start}; ADD {var_name},{add_val}; SUB {var_name},{sub_val}; OUT {var_name}<answer>",
        english_prompt=f"<speech>Start with {var_name}={start}. Add {add_val}. Subtract {sub_val}. Value of {var_name}?<answer>",
        korean_prompt=f"<speech>{var_name}를 {start}로 둔다. {add_val}을 더한다. {sub_val}을 뺀다. {var_name}의 값은?<answer>",
        answer=f"{result}<EOS>",
        symbolic_trace=(
            f"<data>{var_name}={start}",
            f"<data>{var_name}={after_add}",
            f"<data>{var_name}={result}",
        ),
    )


def _make_causal_intervention_example(
    rng: random.Random, ood: bool
) -> IsomorphicLogicExample:
    """Multi-class (0..9) causal intervention to eliminate 50% binary guessing."""
    pool = _VARS_OOD if ood else _VARS_TRAIN
    src, mid, dst = rng.sample(pool, 3)
    rule_kind = rng.choice(("inc", "dec"))
    intervened = rng.randint(1, 8)
    mid_val = intervened + 1 if rule_kind == "inc" else intervened - 1
    dst_val = mid_val
    relation_sym = "INC" if rule_kind == "inc" else "DEC"
    relation_en = "is one more than" if rule_kind == "inc" else "is one less than"
    relation_ko = "보다 1 크고" if rule_kind == "inc" else "보다 1 작고"
    return IsomorphicLogicExample(
        family="causal_do",
        symbolic_prompt=f"<data>{src}->{mid}({relation_sym}); {mid}->{dst}(ID); DO({src}={intervened}); OUT {dst}<answer>",
        english_prompt=f"<speech>{mid} {relation_en} {src}. {dst} equals {mid}. Set {src} to {intervened}. What is {dst}?<answer>",
        korean_prompt=f"<speech>{mid}는 {src}{relation_ko}, {dst}는 {mid}와 같다. {src}를 {intervened}로 고정하면 {dst}는?<answer>",
        answer=f"{dst_val}<EOS>",
        symbolic_trace=(
            f"<data>{src}={intervened}",
            f"<data>{mid}={mid_val}",
            f"<data>{dst}={dst_val}",
        ),
    )


def _make_relation_order_example(
    rng: random.Random, ood: bool
) -> IsomorphicLogicExample:
    pool = _VARS_OOD if ood else _VARS_TRAIN
    first, second, third = rng.sample(pool, 3)
    ask_max = rng.choice((True, False))
    answer = first if ask_max else third
    q_sym = "MAX" if ask_max else "MIN"
    q_en = "largest" if ask_max else "smallest"
    q_ko = "가장 큰" if ask_max else "가장 작은"
    return IsomorphicLogicExample(
        family="transitivity",
        symbolic_prompt=f"<data>{first}>{second}; {second}>{third}; {q_sym}?<answer>",
        english_prompt=f"<speech>{first} is larger than {second}. {second} is larger than {third}. Which is {q_en}?<answer>",
        korean_prompt=f"<speech>{first}가 {second}보다 크다. {second}가 {third}보다 크다. {q_ko} 것은?<answer>",
        answer=f"{answer}<EOS>",
        symbolic_trace=(
            f"<data>{first}>{second}>{third}",
            f"<data>{q_sym}={answer}",
        ),
    )


def build_isomorphic_logic_dataset(
    count_per_family: int,
    seed: int = 42,
    ood: bool = False,
) -> list[IsomorphicLogicExample]:
    rng = random.Random(seed)
    examples: list[IsomorphicLogicExample] = []
    for _ in range(count_per_family):
        examples.append(_make_state_vm_example(rng, ood=ood))
        examples.append(_make_causal_intervention_example(rng, ood=ood))
        examples.append(_make_relation_order_example(rng, ood=ood))
    rng.shuffle(examples)
    return examples
