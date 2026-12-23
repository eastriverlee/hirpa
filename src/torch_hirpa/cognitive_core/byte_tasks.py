"""Raw-byte computer architecture synthetic tasks (0..255 + role tokens, zero tokenizer).

Covers four core low-level data skills where every byte value 0x00..0xFF appears natively:
  1. `endian_uint16`: decode 2-byte little-endian (`LE`) or big-endian (`BE`) unsigned integer
  2. `bitfield_flag`: extract bit k (0..7) from a raw flags byte inside a 4-byte packet header
  3. `checksum_xor`: compute 2-hex-digit XOR checksum across a raw byte payload
  4. `struct_field_slice`: index `payload[idx]` inside a length-prefixed binary packet
"""

from __future__ import annotations

import random
import struct
from dataclasses import dataclass

from src.torch_hirpa.cognitive_core.frontend import RoleTokenIDs


@dataclass(frozen=True)
class ByteTaskExample:
    family: str
    prompt_tokens: tuple[int, ...]
    answer_tokens: tuple[int, ...]

    def as_supervised_sequence(self) -> tuple[list[int], int]:
        prompt = list(self.prompt_tokens)
        return prompt + list(self.answer_tokens), len(prompt)


def _ascii_tokens(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def make_endian_uint16_example(rng: random.Random) -> ByteTaskExample:
    value = rng.randint(0, 65535)
    is_little_endian = rng.choice((True, False))
    tag = "LE" if is_little_endian else "BE"
    raw_bytes = struct.pack("<H" if is_little_endian else ">H", value)
    prompt = (
        [RoleTokenIDs.DATA]
        + _ascii_tokens(tag)
        + list(raw_bytes)
        + [RoleTokenIDs.SPEECH]
        + _ascii_tokens("u16?")
        + [RoleTokenIDs.ANSWER]
    )
    answer = _ascii_tokens(str(value)) + [RoleTokenIDs.EOS]
    return ByteTaskExample("endian_uint16", tuple(prompt), tuple(answer))


def make_bitfield_flag_example(rng: random.Random) -> ByteTaskExample:
    magic = rng.randint(0, 255)
    flags = rng.randint(0, 255)
    length_lo = rng.randint(0, 255)
    length_hi = rng.randint(0, 15)
    bit_index = rng.randint(0, 7)
    bit_value = (flags >> bit_index) & 1
    prompt = (
        [RoleTokenIDs.DATA, magic, flags, length_lo, length_hi, RoleTokenIDs.SPEECH]
        + _ascii_tokens(f"b{bit_index}?")
        + [RoleTokenIDs.ANSWER]
    )
    answer = _ascii_tokens(str(bit_value)) + [RoleTokenIDs.EOS]
    return ByteTaskExample("bitfield_flag", tuple(prompt), tuple(answer))


def make_checksum_xor_example(rng: random.Random) -> ByteTaskExample:
    payload_length = rng.randint(2, 6)
    payload = [rng.randint(0, 255) for _ in range(payload_length)]
    checksum = 0
    for byte_value in payload:
        checksum ^= byte_value
    prompt = (
        [RoleTokenIDs.DATA, payload_length]
        + payload
        + [RoleTokenIDs.SPEECH]
        + _ascii_tokens("xor?")
        + [RoleTokenIDs.ANSWER]
    )
    answer = _ascii_tokens(f"{checksum:02x}") + [RoleTokenIDs.EOS]
    return ByteTaskExample("checksum_xor", tuple(prompt), tuple(answer))


def make_struct_field_slice_example(rng: random.Random) -> ByteTaskExample:
    version = rng.randint(1, 7)
    tag = rng.randint(0, 255)
    payload_length = rng.randint(2, 6)
    payload = [rng.randint(0, 255) for _ in range(payload_length)]
    target_index = rng.randint(0, payload_length - 1)
    prompt = (
        [RoleTokenIDs.DATA, version, tag, payload_length]
        + payload
        + [RoleTokenIDs.SPEECH]
        + _ascii_tokens(f"p[{target_index}]?")
        + [RoleTokenIDs.ANSWER]
    )
    answer = _ascii_tokens(f"{payload[target_index]:02x}") + [RoleTokenIDs.EOS]
    return ByteTaskExample("struct_field_slice", tuple(prompt), tuple(answer))


def sample_byte_architecture_example(
    rng: random.Random, family: str | None = None
) -> ByteTaskExample:
    chosen = family or rng.choice(
        ("endian_uint16", "bitfield_flag", "checksum_xor", "struct_field_slice")
    )
    if chosen == "endian_uint16":
        return make_endian_uint16_example(rng)
    if chosen == "bitfield_flag":
        return make_bitfield_flag_example(rng)
    if chosen == "checksum_xor":
        return make_checksum_xor_example(rng)
    if chosen == "struct_field_slice":
        return make_struct_field_slice_example(rng)
    raise ValueError(f"Unknown byte task family: {chosen!r}")
