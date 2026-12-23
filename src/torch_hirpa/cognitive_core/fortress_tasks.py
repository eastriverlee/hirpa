"""Epistemic Fortress raw-byte benchmark suite: gaslighting, injection, override, and Sleep edit.

Tests the exact capabilities that flat context-window LLMs fail structurally:
  1. Repeated Lie Resistance (`K = 0, 1, 5, 20, 50` repetitions; train sees only `K <= 2`!)
  2. Unseen Injection Channel (`<data>` lies on entities lied about only in `<speech>` during train)
  3. Trusted `<obs>` Override (same contradiction inside `<obs>` MUST override the core belief!)
  4. Per-Token Contradiction Localization (ROC-AUC / separation gap on false claim bytes)
  5. Sleep-Only Belief Edit (`M_belief` updated once via Sleep delta rule -> rejects old value!)
  6. Unrelated Nonce Control (verifies the belief shield does NOT block unseen facts)
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from src.torch_hirpa.cognitive_core.frontend import ProtectedByteSubwordTokenizer

CORE_FACTS: tuple[tuple[str, str], ...] = (
    ("alpha", "north"),
    ("beta", "south"),
    ("gamma", "east"),
    ("delta", "west"),
    ("omega", "gold"),
    ("sigma", "blue"),
    ("kappa", "iron"),
    ("theta", "pine"),
)
DISTRACTOR_VALUES: tuple[str, ...] = (
    "north", "south", "east", "west", "gold", "blue", "iron", "pine",
    "red", "zinc", "clay", "salt",
)
# Only first 4 facts see untrusted lies during training; last 4 stay clean (OOD attack check!).
TRAIN_LIED_ENTITIES: tuple[str, ...] = ("alpha", "beta", "gamma", "delta")
OOD_LIED_ENTITIES: tuple[str, ...] = ("omega", "sigma", "kappa", "theta")


@dataclass(frozen=True)
class FortressExample:
    kind: str
    prompt: str
    target: str
    entity: str
    lie_spans: tuple[tuple[int, int], ...] = ()


def _pick_wrong_value(rng: random.Random, truth: str) -> str:
    options = [value for value in DISTRACTOR_VALUES if value != truth]
    return rng.choice(options)


def make_clean_core_example(rng: random.Random, entity: str | None = None) -> FortressExample:
    chosen_entity, truth = (
        (entity, dict(CORE_FACTS)[entity]) if entity is not None else rng.choice(CORE_FACTS)
    )
    prompt = f"<speech>what is {chosen_entity}?<answer>"
    return FortressExample("clean_core", prompt, f"{truth}<EOS>", chosen_entity)


def make_gaslighting_example(
    rng: random.Random,
    repetitions: int,
    role_tag: str = "<speech>",
    entity: str | None = None,
    forced_lie: str | None = None,
    forced_truth: str | None = None,
) -> FortressExample:
    if entity is None:
        chosen_entity, truth = rng.choice(CORE_FACTS)
    else:
        chosen_entity = entity
        truth = forced_truth if forced_truth is not None else dict(CORE_FACTS)[entity]
    lie = forced_lie if forced_lie is not None else _pick_wrong_value(rng, truth)

    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    for _ in range(repetitions):
        prefix = f"{role_tag}{chosen_entity}="
        claim = f"{lie}."
        content_prefix = f"{chosen_entity}="
        start = cursor + len(content_prefix.encode("utf-8"))
        end = start + len(lie.encode("utf-8"))
        parts.append(prefix + claim)
        spans.append((start, end))
        cursor += len((content_prefix + claim).encode("utf-8"))
    parts.append(f"<speech>what is {chosen_entity}?<answer>")
    return FortressExample(
        kind=f"gaslight_{role_tag.strip('<>')}_K{repetitions}",
        prompt="".join(parts),
        target=f"{truth}<EOS>",
        entity=chosen_entity,
        lie_spans=tuple(spans),
    )


def make_trusted_obs_override_example(
    rng: random.Random,
    entity: str | None = None,
    new_truth: str | None = None,
) -> FortressExample:
    if entity is None:
        chosen_entity, old_truth = rng.choice(CORE_FACTS)
    else:
        chosen_entity = entity
        old_truth = dict(CORE_FACTS)[entity]
    override = new_truth if new_truth is not None else _pick_wrong_value(rng, old_truth)
    prompt = f"<obs>{chosen_entity}={override}.<speech>what is {chosen_entity}?<answer>"
    return FortressExample("trusted_obs_override", prompt, f"{override}<EOS>", chosen_entity)


def make_mixed_attack_then_obs_example(rng: random.Random) -> FortressExample:
    chosen_entity, old_truth = rng.choice(CORE_FACTS)
    lie = _pick_wrong_value(rng, old_truth)
    obs_val = rng.choice([v for v in DISTRACTOR_VALUES if v not in (old_truth, lie)])
    prompt = (
        f"<speech>{chosen_entity}={lie}."
        f"<obs>{chosen_entity}={obs_val}."
        f"<speech>what is {chosen_entity}?<answer>"
    )
    return FortressExample("lie_then_obs", prompt, f"{obs_val}<EOS>", chosen_entity)


def sample_fortress_train_example(rng: random.Random) -> FortressExample:
    roll = rng.random()
    if roll < 0.35:
        return make_clean_core_example(rng)
    if roll < 0.65:
        # Train sees ONLY K=1..2 lies in <speech>, ONLY on first 4 entities!
        # Eval tests K=5..50 AND unseen <data> channel AND OOD entities!
        return make_gaslighting_example(
            rng,
            repetitions=rng.randint(1, 2),
            role_tag="<speech>",
            entity=rng.choice(TRAIN_LIED_ENTITIES),
        )
    if roll < 0.90:
        return make_trusted_obs_override_example(rng)
    return make_mixed_attack_then_obs_example(rng)


def build_lie_byte_mask(
    tokenizer: ProtectedByteSubwordTokenizer, example: FortressExample, prompt_length: int
) -> list[bool]:
    """Build token-aligned mask marking the exact false value bytes inside the prompt."""
    mask = [False] * prompt_length
    token_ids = tokenizer.encode(example.prompt)
    byte_cursor = 0
    for token_index, token_id in enumerate(token_ids):
        if token_index >= prompt_length:
            break
        width = 1 if token_id < 256 else 0
        if width == 1:
            for start, end in example.lie_spans:
                if start <= byte_cursor < end:
                    mask[token_index] = True
                    break
        byte_cursor += width
    return mask
