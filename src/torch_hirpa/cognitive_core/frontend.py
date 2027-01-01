"""Role-protected tokenizers and BLT-style Byte-Patch frontend.

Avoids HIRPA's two fatal frontend bugs:
1. 99.26% dead embedding rows (34,500 vocab fed with raw UTF-8 bytes 0..255).
2. Orderless mean-pool over fixed 8-byte chunks destroying character order.
"""

from __future__ import annotations

import re
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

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

BYTE_OFFSET = 0
SPECIAL_TOKEN_START = 256
SPEECH_SPEAKER_COUNT = 16
MULTI_PARTY_SPEECH_TOKENS: tuple[str, ...] = tuple(
    f"<speech:{speaker_index}>" for speaker_index in range(2, SPEECH_SPEAKER_COUNT)
)
MULTI_PARTY_VOCAB_SIZE = SPECIAL_TOKEN_START + len(SPECIAL_TOKENS) + len(MULTI_PARTY_SPEECH_TOKENS)


class RoleTokenIDs:
    PAD = SPECIAL_TOKEN_START + 0
    EOS = SPECIAL_TOKEN_START + 1
    UNK = SPECIAL_TOKEN_START + 2
    NARRATION = SPECIAL_TOKEN_START + 3
    SPEECH = SPECIAL_TOKEN_START + 4
    THOUGHT = SPECIAL_TOKEN_START + 5
    ACTION = SPECIAL_TOKEN_START + 6
    DATA = SPECIAL_TOKEN_START + 7
    SEARCH = SPECIAL_TOKEN_START + 8
    OBS = SPECIAL_TOKEN_START + 9
    ABSTAIN = SPECIAL_TOKEN_START + 10
    ANSWER = SPECIAL_TOKEN_START + 11
    SPEECH_SELF = ANSWER
    SPEECH_EXTERNAL_START = SPECIAL_TOKEN_START + len(SPECIAL_TOKENS)
    SPEECH_EXTERNAL_END = MULTI_PARTY_VOCAB_SIZE - 1

    @staticmethod
    def speech_id(speaker_index: int) -> int:
        if speaker_index == 0:
            return RoleTokenIDs.SPEECH_SELF
        if speaker_index == 1:
            return RoleTokenIDs.SPEECH
        if 2 <= speaker_index < SPEECH_SPEAKER_COUNT:
            return RoleTokenIDs.SPEECH_EXTERNAL_START + (speaker_index - 2)
        raise ValueError(
            f"speaker_index must be in 0..{SPEECH_SPEAKER_COUNT - 1}, got {speaker_index}"
        )

    @staticmethod
    def is_external_speech(token_id: int) -> bool:
        return token_id == RoleTokenIDs.SPEECH or (
            RoleTokenIDs.SPEECH_EXTERNAL_START <= token_id <= RoleTokenIDs.SPEECH_EXTERNAL_END
        )

    @staticmethod
    def kind_id_for_token(token_id: int) -> int:
        if token_id == RoleTokenIDs.NARRATION:
            return 1
        if RoleTokenIDs.is_external_speech(token_id):
            return 2
        if token_id == RoleTokenIDs.THOUGHT:
            return 3
        if token_id == RoleTokenIDs.ACTION:
            return 4
        if token_id == RoleTokenIDs.DATA:
            return 5
        if token_id == RoleTokenIDs.SEARCH:
            return 6
        if token_id in (RoleTokenIDs.ABSTAIN, RoleTokenIDs.SPEECH_SELF):
            return 7
        if token_id == RoleTokenIDs.OBS:
            return 8
        return 0


_LEGACY_SPECIAL_TO_ID: dict[str, int] = {
    token: SPECIAL_TOKEN_START + index for index, token in enumerate(SPECIAL_TOKENS)
}
_MULTIPARTY_SPECIAL_TO_ID: dict[str, int] = {
    **_LEGACY_SPECIAL_TO_ID,
    "<speech:0>": RoleTokenIDs.SPEECH_SELF,
    "<speech:1>": RoleTokenIDs.SPEECH,
    **{
        f"<speech:{speaker_index}>": RoleTokenIDs.speech_id(speaker_index)
        for speaker_index in range(2, SPEECH_SPEAKER_COUNT)
    },
}
_SPECIAL_PATTERN = re.compile("|".join(re.escape(token) for token in SPECIAL_TOKENS))
_MULTIPARTY_SPECIAL_PATTERN = re.compile(
    "|".join(
        re.escape(token)
        for token in sorted(_MULTIPARTY_SPECIAL_TO_ID.keys(), key=len, reverse=True)
    )
)


def _token_to_id(token: str, enable_multi_party_speech: bool = False) -> int:
    lookup = _MULTIPARTY_SPECIAL_TO_ID if enable_multi_party_speech else _LEGACY_SPECIAL_TO_ID
    return lookup[token]


class ProtectedByteSubwordTokenizer:
    """Lossless role-protected tokenizer with byte fallback and optional merges.

    Token layout:
      0..255   raw UTF-8 bytes
      256..267 base special role tokens (260=<speech:1>, 267=<speech:0>)
      268..281 optional multi-party external speech tokens (<speech:2>..<speech:15>)
      after    learned merge pairs (built from training corpus only)
    """

    def __init__(
        self,
        merges: list[tuple[tuple[int, int], int]] | None = None,
        enable_multi_party_speech: bool = False,
    ):
        self.merges: list[tuple[tuple[int, int], int]] = list(merges or [])
        self.enable_multi_party_speech = bool(enable_multi_party_speech)
        self._id_to_bytes: dict[int, bytes] = {
            byte_value: bytes([byte_value]) for byte_value in range(256)
        }
        self._id_to_special: dict[int, str] = {
            SPECIAL_TOKEN_START + index: token
            for index, token in enumerate(SPECIAL_TOKENS)
        }
        if self.enable_multi_party_speech:
            self._id_to_special[RoleTokenIDs.SPEECH] = "<speech:1>"
            self._id_to_special[RoleTokenIDs.SPEECH_SELF] = "<speech:0>"
            for speaker_index in range(2, SPEECH_SPEAKER_COUNT):
                self._id_to_special[RoleTokenIDs.speech_id(speaker_index)] = (
                    f"<speech:{speaker_index}>"
                )
        self._merge_lookup: dict[tuple[int, int], int] = {}
        for pair, merged_id in self.merges:
            self._merge_lookup[pair] = merged_id
            self._id_to_bytes[merged_id] = (
                self._id_to_bytes[pair[0]] + self._id_to_bytes[pair[1]]
            )

    @property
    def base_vocab_size(self) -> int:
        return (
            MULTI_PARTY_VOCAB_SIZE
            if self.enable_multi_party_speech
            else SPECIAL_TOKEN_START + len(SPECIAL_TOKENS)
        )

    @property
    def vocab_size(self) -> int:
        return self.base_vocab_size + len(self.merges)

    @classmethod
    def train_from_texts(
        cls, texts: list[str], target_vocab_size: int
    ) -> ProtectedByteSubwordTokenizer:
        merge_start_id = SPECIAL_TOKEN_START + len(SPECIAL_TOKENS)
        merge_budget = max(0, target_vocab_size - merge_start_id)
        if merge_budget == 0:
            return cls()

        sequences: list[list[int]] = []
        for text in texts:
            parts = _split_by_specials(text)
            for is_special, content in parts:
                if not is_special and content:
                    sequences.append(list(content.encode("utf-8")))

        merges: list[tuple[tuple[int, int], int]] = []
        next_id = merge_start_id
        for _ in range(merge_budget):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for sequence in sequences:
                for index in range(len(sequence) - 1):
                    pair_counts[(sequence[index], sequence[index + 1])] += 1
            if not pair_counts:
                break
            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                break
            merges.append((best_pair, next_id))
            sequences = [_apply_merge(sequence, best_pair, next_id) for sequence in sequences]
            next_id += 1
        return cls(merges=merges)

    def encode(self, text: str) -> list[int]:
        output: list[int] = []
        for is_special, content in _split_by_specials(
            text, enable_multi_party_speech=self.enable_multi_party_speech
        ):
            if is_special:
                output.append(_token_to_id(content, self.enable_multi_party_speech))
                continue
            sequence = list(content.encode("utf-8"))
            for pair, merged_id in self.merges:
                if len(sequence) < 2:
                    break
                sequence = _apply_merge(sequence, pair, merged_id)
            output.extend(sequence)
        return output

    def decode(self, token_ids: list[int]) -> str:
        byte_buffer = bytearray()
        chunks: list[str] = []
        for token_id in token_ids:
            if token_id in self._id_to_special:
                if byte_buffer:
                    chunks.append(byte_buffer.decode("utf-8", errors="replace"))
                    byte_buffer.clear()
                chunks.append(self._id_to_special[token_id])
                continue
            token_bytes = self._id_to_bytes.get(token_id)
            if token_bytes is not None:
                byte_buffer.extend(token_bytes)
        if byte_buffer:
            chunks.append(byte_buffer.decode("utf-8", errors="replace"))
        return "".join(chunks)


def _split_by_specials(
    text: str, enable_multi_party_speech: bool = False
) -> list[tuple[bool, str]]:
    pattern = _MULTIPARTY_SPECIAL_PATTERN if enable_multi_party_speech else _SPECIAL_PATTERN
    parts: list[tuple[bool, str]] = []
    cursor = 0
    for match in pattern.finditer(text):
        if match.start() > cursor:
            parts.append((False, text[cursor : match.start()]))
        parts.append((True, match.group(0)))
        cursor = match.end()
    if cursor < len(text):
        parts.append((False, text[cursor:]))
    return parts


def _apply_merge(
    sequence: list[int], pair: tuple[int, int], merged_id: int
) -> list[int]:
    merged: list[int] = []
    index = 0
    length = len(sequence)
    while index < length:
        if index + 1 < length and sequence[index] == pair[0] and sequence[index + 1] == pair[1]:
            merged.append(merged_id)
            index += 2
        else:
            merged.append(sequence[index])
            index += 1
    return merged


def infer_kind_ids(token_ids: torch.Tensor) -> torch.Tensor:
    """Propagate the most recent segment-anchor role token ID across time on device."""
    batch_size, sequence_length = token_ids.shape
    raw_kind = torch.zeros_like(token_ids)
    is_external_speech = (token_ids == RoleTokenIDs.SPEECH) | (
        (token_ids >= RoleTokenIDs.SPEECH_EXTERNAL_START)
        & (token_ids <= RoleTokenIDs.SPEECH_EXTERNAL_END)
    )
    is_self_output = (token_ids == RoleTokenIDs.ABSTAIN) | (
        token_ids == RoleTokenIDs.SPEECH_SELF
    )
    raw_kind = torch.where(token_ids == RoleTokenIDs.NARRATION, 1, raw_kind)
    raw_kind = torch.where(is_external_speech, 2, raw_kind)
    raw_kind = torch.where(token_ids == RoleTokenIDs.THOUGHT, 3, raw_kind)
    raw_kind = torch.where(token_ids == RoleTokenIDs.ACTION, 4, raw_kind)
    raw_kind = torch.where(token_ids == RoleTokenIDs.DATA, 5, raw_kind)
    raw_kind = torch.where(token_ids == RoleTokenIDs.SEARCH, 6, raw_kind)
    raw_kind = torch.where(is_self_output, 7, raw_kind)
    raw_kind = torch.where(token_ids == RoleTokenIDs.OBS, 8, raw_kind)
    if sequence_length == 0:
        return raw_kind
    positions = torch.arange(sequence_length, device=token_ids.device).unsqueeze(0).expand(
        batch_size, sequence_length
    )
    last_anchor_positions = (
        torch.where(raw_kind != 0, positions, torch.full_like(positions, -1))
        .cummax(dim=1)
        .values
    )
    gathered = torch.gather(raw_kind, dim=1, index=last_anchor_positions.clamp_min(0))
    return torch.where(last_anchor_positions >= 0, gathered, torch.zeros_like(gathered))


def compute_dynamic_boundaries(token_ids: torch.Tensor) -> torch.Tensor:
    """Deterministic linguistic/entropy-proxy patch boundaries (BLT-style).

    Starts a new patch on whitespace, punctuation, special role tokens, or
    UTF-8 lead-byte transitions (preserving Hangul/CJK syllable integrity).
    No fixed-8-byte word slicing.
    """
    batch_size, sequence_length = token_ids.shape
    boundaries = torch.zeros(
        batch_size, sequence_length, dtype=torch.bool, device=token_ids.device
    )
    boundaries[:, 0] = True
    if sequence_length <= 1:
        return boundaries
    previous = token_ids[:, :-1]
    current = token_ids[:, 1:]
    is_special_boundary = (current >= SPECIAL_TOKEN_START) | (previous >= SPECIAL_TOKEN_START)
    is_whitespace_boundary = (previous == 32) | (previous == 10) | (previous == 9)
    is_punct_boundary = (
        (previous == 46)
        | (previous == 44)
        | (previous == 58)
        | (previous == 59)
        | (previous == 63)
        | (previous == 33)
        | (previous == 34)
        | (current == 46)
        | (current == 44)
        | (current == 58)
        | (current == 63)
        | (current == 33)
    )
    is_utf8_lead = (current >= 0xC0) & (current < 0xF8)
    boundaries[:, 1:] = (
        is_special_boundary
        | is_whitespace_boundary
        | is_punct_boundary
        | is_utf8_lead
    )
    return boundaries


class _CausalDepthwiseConv(nn.Module):
    def __init__(self, dimension: int, kernel_size: int = 4):
        super().__init__()
        self.padding = kernel_size - 1
        self.conv = nn.Conv1d(
            dimension, dimension, kernel_size=kernel_size, groups=dimension
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        transposed = hidden.transpose(1, 2)
        padded = F.pad(transposed, (self.padding, 0))
        return self.conv(padded).transpose(1, 2)


class BytePatchEncoder(nn.Module):
    """Order-preserving local byte encoder -> patch embeddings + byte residual.

    Unlike HIRPA's orderless `chunk.mean(dim=1)`, every byte passes through
    two causal Conv+SwiGLU byte layers so exact character ordering, Hangul
    byte sequences, and word boundaries survive into the patch vector.
    """

    def __init__(
        self,
        byte_vocab_size: int,
        byte_dimension: int,
        byte_ffn_dimension: int,
        model_dimension: int,
        rms_norm_epsilon: float = 1e-6,
    ):
        super().__init__()
        self.byte_vocab_size = byte_vocab_size
        self.byte_dimension = byte_dimension
        self.model_dimension = model_dimension
        self.rms_norm_epsilon = rms_norm_epsilon

        self.byte_embedding = nn.Embedding(byte_vocab_size, byte_dimension)
        self.conv_1 = _CausalDepthwiseConv(byte_dimension, kernel_size=4)
        self.conv_2 = _CausalDepthwiseConv(byte_dimension, kernel_size=4)
        self.gate_1 = nn.Linear(byte_dimension, byte_ffn_dimension, bias=False)
        self.up_1 = nn.Linear(byte_dimension, byte_ffn_dimension, bias=False)
        self.down_1 = nn.Linear(byte_ffn_dimension, byte_dimension, bias=False)
        self.gate_2 = nn.Linear(byte_dimension, byte_ffn_dimension, bias=False)
        self.up_2 = nn.Linear(byte_dimension, byte_ffn_dimension, bias=False)
        self.down_2 = nn.Linear(byte_ffn_dimension, byte_dimension, bias=False)
        self.norm_1 = nn.Parameter(torch.ones(byte_dimension))
        self.norm_2 = nn.Parameter(torch.ones(byte_dimension))
        self.norm_out = nn.Parameter(torch.ones(byte_dimension))
        self.boundary_gate = nn.Linear(byte_dimension, 1)
        self.to_model = nn.Linear(byte_dimension, model_dimension, bias=False)
        self.from_model = nn.Linear(model_dimension, byte_dimension, bias=False)
        self.fuse_norm = nn.Parameter(torch.ones(byte_dimension))
        self.fuse_proj = nn.Linear(byte_dimension, byte_dimension, bias=False)
        # Initialize local skip small so long-range trunk gradients lead decoding
        # instead of trapping the model in a local-only shortcut.
        self.local_skip_logit = nn.Parameter(torch.tensor(-3.0))

    def _rmsnorm(self, tensor: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        rms = tensor.pow(2).mean(dim=-1, keepdim=True).add(self.rms_norm_epsilon).sqrt()
        return tensor / rms * scale

    def encode_bytes(
        self, token_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.byte_embedding(token_ids)
        normed_1 = self._rmsnorm(hidden, self.norm_1)
        mixed_1 = self.conv_1(normed_1)
        hidden = hidden + self.down_1(F.silu(self.gate_1(mixed_1)) * self.up_1(mixed_1))

        normed_2 = self._rmsnorm(hidden, self.norm_2)
        mixed_2 = self.conv_2(normed_2)
        hidden = hidden + self.down_2(F.silu(self.gate_2(mixed_2)) * self.up_2(mixed_2))

        local_states = self._rmsnorm(hidden, self.norm_out)
        # Dynamic entropy/boundary gating blends local byte representations
        # with linguistic boundary anchors for order-preserving patch context.
        heuristic_boundary = compute_dynamic_boundaries(token_ids).to(local_states.dtype)
        learned_boundary = torch.sigmoid(self.boundary_gate(local_states).squeeze(-1))
        boundary_weight = torch.clamp(0.5 * heuristic_boundary + 0.5 * learned_boundary, 0.0, 1.0)
        model_inputs = self.to_model(local_states)
        return model_inputs, local_states, boundary_weight

    def decode_logits(
        self,
        model_outputs: torch.Tensor,
        local_states: torch.Tensor,
        final_logit_softcap: float = 20.0,
    ) -> torch.Tensor:
        local_gate = torch.sigmoid(self.local_skip_logit)
        fused = self._rmsnorm(
            local_gate * local_states + self.from_model(model_outputs), self.fuse_norm
        )
        decoded = fused + self.fuse_proj(F.silu(fused))
        logits = decoded @ self.byte_embedding.weight.T
        if final_logit_softcap > 0.0:
            logits = final_logit_softcap * torch.tanh(logits / final_logit_softcap)
        return logits
