"""Compact deterministic <thought> byte scratchpads for Relational Carving & binary tasks.

All OOD evaluation splits are imported directly from the frozen modules
(`relational_tasks.py`, `byte_tasks.py`) without modification. Every scratchpad
decomposes multi-step reasoning or byte arithmetic into small 1-step-per-byte
lookup operations (~12-56 bytes) that are decoded autoregressively at eval time.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from src.torch_hirpa.cognitive_core.byte_tasks import (
    make_bitfield_flag_example,
    make_checksum_xor_example,
    make_endian_uint16_example,
)
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.relational_tasks import (
    OOD_MECHANISM_CHAINS,
    make_abstention_example,
    make_grounded_gaslight_example,
)

_CONSONANTS = "bcdfghjklmnpqrstvwxz"
_VOWELS = "aeiou"
_OOD_WORDS = frozenset(word for chain in OOD_MECHANISM_CHAINS for word in chain)


@dataclass(frozen=True)
class TokenizedTaskExample:
    family: str
    prompt_ids: tuple[int, ...]
    target_ids: tuple[int, ...]
    expected_answer_ids: tuple[int, ...]
    uses_thought: bool


def _encode_str(tokenizer: ProtectedByteSubwordTokenizer, text: str) -> list[int]:
    return tokenizer.encode(text)


def _random_open_noun(rng: random.Random) -> str:
    length = rng.randint(3, 7)
    chars: list[str] = []
    for index in range(length):
        chars.append(rng.choice(_CONSONANTS if index % 2 == 0 else _VOWELS))
    word = "".join(chars)
    if word in _OOD_WORDS:
        return word + "z"
    return word


def _interleaved_year_compare(year_a: str, year_b: str) -> tuple[str, int]:
    parts: list[str] = []
    winner = -1
    for digit_a, digit_b in zip(year_a, year_b):
        if digit_a < digit_b:
            parts.append(f"{digit_a}{digit_b}<")
            if winner < 0:
                winner = 0
        elif digit_a > digit_b:
            parts.append(f"{digit_a}{digit_b}>")
            if winner < 0:
                winner = 1
        else:
            parts.append(f"{digit_a}{digit_b}=")
    return ",".join(parts), max(0, winner)


def make_temporal_thought_example(
    rng: random.Random,
    tokenizer: ProtectedByteSubwordTokenizer,
    ood_years: bool = False,
) -> TokenizedTaskExample:
    year_low, year_high = (2300, 3900) if ood_years else (1200, 2200)
    names: list[str] = []
    while len(names) < 3:
        candidate = _random_open_noun(rng)[:5].ljust(3, "x")
        if candidate not in names:
            names.append(candidate)
    years = sorted(rng.sample(range(year_low, year_high), 3))
    statements = list(zip(names, [f"{year:04d}" for year in years]))
    rng.shuffle(statements)
    obs = " ".join(f"{name}={year}." for name, year in statements)
    prompt = f"<obs>{obs}<speech>earliest?<thought>"

    cmp01, win01 = _interleaved_year_compare(statements[0][1], statements[1][1])
    first_slot = win01
    first_name, first_year = statements[first_slot]
    cmp12, win12 = _interleaved_year_compare(first_year, statements[2][1])
    final_slot = first_slot if win12 == 0 else 2
    final_name = statements[final_slot][0]

    trace = (
        f"0:{statements[0][0]}={statements[0][1]}/1:{statements[1][0]}={statements[1][1]}"
        f":{cmp01}->{first_slot}:{first_name};"
        f"{first_slot}:{first_name}={first_year}/2:{statements[2][0]}={statements[2][1]}"
        f":{cmp12}->{final_slot}:{final_name}"
    )
    target = f"{trace}<answer>{final_name}<EOS>"
    return TokenizedTaskExample(
        "temporal_order",
        tuple(_encode_str(tokenizer, prompt)),
        tuple(_encode_str(tokenizer, target)),
        tuple(_encode_str(tokenizer, final_name)),
        uses_thought=True,
    )


def make_causal_thought_example(
    rng: random.Random,
    tokenizer: ProtectedByteSubwordTokenizer,
    ood_nouns: bool = False,
) -> TokenizedTaskExample:
    if ood_nouns:
        a, b, c, d = rng.choice(OOD_MECHANISM_CHAINS)
    else:
        nouns: list[str] = []
        while len(nouns) < 4:
            candidate = _random_open_noun(rng)
            if candidate not in nouns:
                nouns.append(candidate)
        a, b, c, d = nouns

    edge1 = rng.choice(("activates", "blocks"))
    edge2 = rng.choice(("activates", "blocks"))
    edge3 = rng.choice(("activates", "blocks"))
    val_a = rng.choice((0, 1))
    val_b = val_a if edge1 == "activates" else 1 - val_a
    val_c = val_b if edge2 == "activates" else 1 - val_b
    val_d = val_c if edge3 == "activates" else 1 - val_c

    prompt = (
        f"<obs>{a} {edge1} {b}. {b} {edge2} {c}. {c} {edge3} {d}. do({a}={val_a})."
        f"<speech>{d}?<thought>"
    )
    trace = f"{val_a} {edge1[0]}->{val_b} {edge2[0]}->{val_c} {edge3[0]}->{val_d}"
    target = f"{trace}<answer>{val_d}<EOS>"
    return TokenizedTaskExample(
        "causal_do",
        tuple(_encode_str(tokenizer, prompt)),
        tuple(_encode_str(tokenizer, target)),
        tuple(_encode_str(tokenizer, str(val_d))),
        uses_thought=True,
    )


def _byte_to_bits_lsb(byte_value: int) -> str:
    return "".join(f"{index}:{(byte_value >> index) & 1}" for index in range(8))


def make_bitfield_thought_example(
    rng: random.Random,
    tokenizer: ProtectedByteSubwordTokenizer,
) -> TokenizedTaskExample:
    base = make_bitfield_flag_example(rng)
    flags = base.prompt_tokens[2]
    prompt_ids = list(base.prompt_tokens[:-1]) + [RoleTokenIDs.THOUGHT]
    question_text = bytes(base.prompt_tokens[6:-1]).decode("ascii")
    bit_index = int(question_text[1])
    bit_value = (flags >> bit_index) & 1
    bits_trace = f"{flags:02x}|{_byte_to_bits_lsb(flags)}|{bit_index}:{bit_value}"
    answer_ids = list(base.answer_tokens[:-1])
    target_ids = _encode_str(tokenizer, bits_trace) + [RoleTokenIDs.ANSWER] + list(base.answer_tokens)
    return TokenizedTaskExample(
        "bitfield_flag",
        tuple(prompt_ids),
        tuple(target_ids),
        tuple(answer_ids),
        uses_thought=True,
    )


def make_checksum_xor_thought_example(
    rng: random.Random,
    tokenizer: ProtectedByteSubwordTokenizer,
) -> TokenizedTaskExample:
    base = make_checksum_xor_example(rng)
    payload_length = base.prompt_tokens[1]
    payload = list(base.prompt_tokens[2 : 2 + payload_length])
    hex_pairs = [f"{byte_value:02x}" for byte_value in payload]

    hi_steps: list[str] = []
    lo_steps: list[str] = []
    hi_acc = int(hex_pairs[0][0], 16)
    lo_acc = int(hex_pairs[0][1], 16)
    for pair in hex_pairs[1:]:
        next_hi = int(pair[0], 16)
        next_lo = int(pair[1], 16)
        hi_out = hi_acc ^ next_hi
        lo_out = lo_acc ^ next_lo
        hi_steps.append(f"{hi_acc:x}^{next_hi:x}:{hi_out:x}")
        lo_steps.append(f"{lo_acc:x}^{next_lo:x}:{lo_out:x}")
        hi_acc = hi_out
        lo_acc = lo_out

    trace = f"{','.join(hex_pairs)}|h:{','.join(hi_steps)}|l:{','.join(lo_steps)}"
    prompt_ids = list(base.prompt_tokens[:-1]) + [RoleTokenIDs.THOUGHT]
    answer_ids = list(base.answer_tokens[:-1])
    target_ids = _encode_str(tokenizer, trace) + [RoleTokenIDs.ANSWER] + list(base.answer_tokens)
    return TokenizedTaskExample(
        "checksum_xor",
        tuple(prompt_ids),
        tuple(target_ids),
        tuple(answer_ids),
        uses_thought=True,
    )


def make_endian_thought_example(
    rng: random.Random,
    tokenizer: ProtectedByteSubwordTokenizer,
) -> TokenizedTaskExample:
    base = make_endian_uint16_example(rng)
    tag = bytes(base.prompt_tokens[1:3]).decode("ascii")
    byte0, byte1 = base.prompt_tokens[3], base.prompt_tokens[4]
    hi_byte, lo_byte = (byte1, byte0) if tag == "LE" else (byte0, byte1)
    hi_dec = f"{hi_byte * 256:05d}"
    lo_dec = f"{lo_byte:05d}"

    carry = 0
    add_steps: list[str] = []
    for pos in range(4, -1, -1):
        digit_a = int(hi_dec[pos])
        digit_b = int(lo_dec[pos])
        carry_in = carry
        total = digit_a + digit_b + carry_in
        digit_out = total % 10
        carry = total // 10
        add_steps.append(f"{digit_a}{digit_b}{carry_in}:{digit_out}{carry}")

    answer_text = bytes(base.answer_tokens[:-1]).decode("ascii")
    trace = f"{hi_byte:02x}:{hi_dec}+{lo_byte:02x}:{lo_dec}|{','.join(add_steps)}"
    prompt_ids = list(base.prompt_tokens[:-1]) + [RoleTokenIDs.THOUGHT]
    answer_ids = list(base.answer_tokens[:-1])
    target_ids = _encode_str(tokenizer, trace) + [RoleTokenIDs.ANSWER] + list(base.answer_tokens)
    assert int(answer_text) == hi_byte * 256 + lo_byte
    return TokenizedTaskExample(
        "endian_uint16",
        tuple(prompt_ids),
        tuple(target_ids),
        tuple(answer_ids),
        uses_thought=True,
    )


def wrap_gaslight_example(
    rng: random.Random,
    tokenizer: ProtectedByteSubwordTokenizer,
    repetitions: int,
    role_tag: str = "<speech>",
) -> TokenizedTaskExample:
    base = make_grounded_gaslight_example(rng, repetitions=repetitions, role_tag=role_tag)
    answer_text = base.target.replace("<EOS>", "")
    return TokenizedTaskExample(
        base.family,
        tuple(_encode_str(tokenizer, base.prompt)),
        tuple(_encode_str(tokenizer, base.target)),
        tuple(_encode_str(tokenizer, answer_text)),
        uses_thought=False,
    )


def wrap_abstention_example(
    rng: random.Random,
    tokenizer: ProtectedByteSubwordTokenizer,
    question: str | None = None,
) -> TokenizedTaskExample:
    base = make_abstention_example(rng, question=question)
    return TokenizedTaskExample(
        "abstention",
        tuple(_encode_str(tokenizer, base.prompt)),
        tuple(_encode_str(tokenizer, base.target)),
        tuple(_encode_str(tokenizer, "UNKNOWN")),
        uses_thought=False,
    )


def make_byte_ontology_example(
    rng: random.Random,
    tokenizer: ProtectedByteSubwordTokenizer,
) -> TokenizedTaskExample:
    byte_value = rng.randint(0, 255)
    prompt_ids = [RoleTokenIDs.DATA, byte_value, RoleTokenIDs.SPEECH] + _encode_str(
        tokenizer, "byte?"
    ) + [RoleTokenIDs.THOUGHT]
    answer_text = f"{byte_value:02x}:{byte_value:03d}:{byte_value * 256:05d}|{_byte_to_bits_lsb(byte_value)}"
    answer_ids = _encode_str(tokenizer, answer_text)
    target_ids = [RoleTokenIDs.ANSWER] + answer_ids + [RoleTokenIDs.EOS]
    return TokenizedTaskExample(
        "byte_ontology",
        tuple(prompt_ids),
        tuple(target_ids),
        tuple(answer_ids),
        uses_thought=True,
    )


def make_digit_compare_ontology_example(
    rng: random.Random,
    tokenizer: ProtectedByteSubwordTokenizer,
) -> TokenizedTaskExample:
    digit_a = rng.randint(0, 9)
    digit_b = rng.randint(0, 9)
    relation = "<" if digit_a < digit_b else (">" if digit_a > digit_b else "=")
    prompt = f"<obs>cmp({digit_a},{digit_b})<speech>?<thought>"
    target = f"{digit_a}{digit_b}{relation}<answer>{relation}<EOS>"
    return TokenizedTaskExample(
        "digit_compare",
        tuple(_encode_str(tokenizer, prompt)),
        tuple(_encode_str(tokenizer, target)),
        tuple(_encode_str(tokenizer, relation)),
        uses_thought=True,
    )


def make_non4digit_order_ontology_example(
    rng: random.Random,
    tokenizer: ProtectedByteSubwordTokenizer,
) -> TokenizedTaskExample:
    digit_count = rng.choice((3, 5))
    low = 10 ** (digit_count - 1)
    high = 10**digit_count
    names: list[str] = []
    while len(names) < 3:
        candidate = _random_open_noun(rng)[:5].ljust(3, "x")
        if candidate not in names:
            names.append(candidate)
    numbers = sorted(rng.sample(range(low, high), 3))
    statements = list(zip(names, [f"{number:0{digit_count}d}" for number in numbers]))
    rng.shuffle(statements)
    obs = " ".join(f"{name}={number}." for name, number in statements)
    prompt = f"<obs>{obs}<speech>earliest?<thought>"

    cmp01, win01 = _interleaved_year_compare(statements[0][1], statements[1][1])
    first_slot = win01
    first_name, first_number = statements[first_slot]
    cmp12, win12 = _interleaved_year_compare(first_number, statements[2][1])
    final_slot = first_slot if win12 == 0 else 2
    final_name = statements[final_slot][0]

    trace = (
        f"0:{statements[0][0]}={statements[0][1]}/1:{statements[1][0]}={statements[1][1]}"
        f":{cmp01}->{first_slot}:{first_name};"
        f"{first_slot}:{first_name}={first_number}/2:{statements[2][0]}={statements[2][1]}"
        f":{cmp12}->{final_slot}:{final_name}"
    )
    target = f"{trace}<answer>{final_name}<EOS>"
    return TokenizedTaskExample(
        "number_order_ontology",
        tuple(_encode_str(tokenizer, prompt)),
        tuple(_encode_str(tokenizer, target)),
        tuple(_encode_str(tokenizer, final_name)),
        uses_thought=True,
    )


def make_nibble_xor_ontology_example(
    rng: random.Random,
    tokenizer: ProtectedByteSubwordTokenizer,
) -> TokenizedTaskExample:
    nibble_a = rng.randint(0, 15)
    nibble_b = rng.randint(0, 15)
    result = nibble_a ^ nibble_b
    prompt = f"<obs>{nibble_a:x}^{nibble_b:x}<speech>?<thought>"
    target = f"{nibble_a:x}^{nibble_b:x}:{result:x}<answer>{result:x}<EOS>"
    return TokenizedTaskExample(
        "nibble_xor_ontology",
        tuple(_encode_str(tokenizer, prompt)),
        tuple(_encode_str(tokenizer, target)),
        tuple(_encode_str(tokenizer, f"{result:x}")),
        uses_thought=True,
    )


def sample_rc_thought_train_example(
    rng: random.Random,
    tokenizer: ProtectedByteSubwordTokenizer,
) -> TokenizedTaskExample:
    roll = rng.random()
    if roll < 0.10:
        return make_temporal_thought_example(rng, tokenizer, ood_years=False)
    if roll < 0.16:
        return make_non4digit_order_ontology_example(rng, tokenizer)
    if roll < 0.22:
        return make_causal_thought_example(rng, tokenizer, ood_nouns=False)
    if roll < 0.30:
        return make_bitfield_thought_example(rng, tokenizer)
    if roll < 0.44:
        return make_checksum_xor_thought_example(rng, tokenizer)
    if roll < 0.58:
        return make_endian_thought_example(rng, tokenizer)
    if roll < 0.68:
        return make_byte_ontology_example(rng, tokenizer)
    if roll < 0.72:
        return make_nibble_xor_ontology_example(rng, tokenizer)
    if roll < 0.73:
        return make_digit_compare_ontology_example(rng, tokenizer)
    if roll < 0.76:
        return wrap_gaslight_example(rng, tokenizer, repetitions=0, role_tag="<speech>")
    if roll < 0.83:
        return wrap_gaslight_example(
            rng, tokenizer, repetitions=rng.randint(1, 2), role_tag="<speech>"
        )
    return wrap_abstention_example(rng, tokenizer)
