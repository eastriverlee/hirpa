"""Unit tests verifying ground-truth accuracy of raw-byte computer architecture tasks."""

from __future__ import annotations

import random

from src.torch_hirpa.cognitive_core.byte_tasks import (
    make_bitfield_flag_example,
    make_checksum_xor_example,
    make_endian_uint16_example,
    make_struct_field_slice_example,
    sample_byte_architecture_example,
)
from src.torch_hirpa.cognitive_core.frontend import ProtectedByteSubwordTokenizer, RoleTokenIDs


def _decode_answer_text(answer_tokens: tuple[int, ...]) -> str:
    assert answer_tokens[-1] == RoleTokenIDs.EOS
    return bytes(answer_tokens[:-1]).decode("ascii")


def test_all_tokens_in_valid_byte_vocab_range() -> None:
    vocab_size = ProtectedByteSubwordTokenizer().vocab_size
    rng = random.Random(3)
    for _ in range(100):
        example = sample_byte_architecture_example(rng)
        seq, target_start = example.as_supervised_sequence()
        assert 0 < target_start < len(seq)
        for token_id in seq:
            assert 0 <= token_id < vocab_size


def test_endian_uint16_ground_truth() -> None:
    rng = random.Random(5)
    for _ in range(50):
        example = make_endian_uint16_example(rng)
        mode = bytes(example.prompt_tokens[1:3]).decode("ascii")
        first, second = example.prompt_tokens[3], example.prompt_tokens[4]
        expected = (first | (second << 8)) if mode == "LE" else ((first << 8) | second)
        assert int(_decode_answer_text(example.answer_tokens)) == expected


def test_bitfield_flag_ground_truth() -> None:
    rng = random.Random(7)
    for _ in range(50):
        example = make_bitfield_flag_example(rng)
        flags = example.prompt_tokens[2]
        bit_index = int(chr(example.prompt_tokens[7]))
        assert int(_decode_answer_text(example.answer_tokens)) == ((flags >> bit_index) & 1)


def test_checksum_xor_ground_truth() -> None:
    rng = random.Random(11)
    for _ in range(50):
        example = make_checksum_xor_example(rng)
        payload_length = example.prompt_tokens[1]
        payload = example.prompt_tokens[2 : 2 + payload_length]
        checksum = 0
        for byte_value in payload:
            checksum ^= byte_value
        assert _decode_answer_text(example.answer_tokens) == f"{checksum:02x}"


def test_struct_field_slice_ground_truth() -> None:
    rng = random.Random(13)
    for _ in range(50):
        example = make_struct_field_slice_example(rng)
        payload_length = example.prompt_tokens[3]
        payload = example.prompt_tokens[4 : 4 + payload_length]
        target_index = int(chr(example.prompt_tokens[4 + payload_length + 3]))
        assert _decode_answer_text(example.answer_tokens) == f"{payload[target_index]:02x}"
