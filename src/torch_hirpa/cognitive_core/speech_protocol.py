"""Subject-indexed multi-party speech protocol (<speech:0..15>) and warm-start migration."""

from __future__ import annotations

import random
import re
from typing import Any

import torch
import torch.nn as nn

from src.torch_hirpa.cognitive_core.frontend import (
    MULTI_PARTY_VOCAB_SIZE,
    SPEECH_SPEAKER_COUNT,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.vision import load_state_dict_preserving_core

_LEGACY_SEGMENT_PATTERN = re.compile(
    r"(<(?:obs|speech|thought|answer|abstain|data|action|narration|search|EOS|speech:\d+)>)"
)


def detect_speech_protocol(state_dict: dict[str, torch.Tensor]) -> str:
    embedding_weight = state_dict.get("embedding.weight")
    if embedding_weight is not None and int(embedding_weight.shape[0]) >= MULTI_PARTY_VOCAB_SIZE:
        return "multiparty"
    return "legacy"


def _expand_vocab_matrix(
    weight: torch.Tensor,
    target_rows: int,
    source_row_index: int,
    init_noise_std: float,
    generator: torch.Generator,
) -> torch.Tensor:
    current_rows, width = weight.shape
    if current_rows >= target_rows:
        return weight
    expanded = weight.new_empty((target_rows, width))
    expanded[:current_rows].copy_(weight)
    base_row = weight[source_row_index].unsqueeze(0).expand(target_rows - current_rows, width)
    expanded[current_rows:].copy_(base_row)
    if init_noise_std > 0.0:
        noise = torch.randn(
            (target_rows - current_rows, width),
            generator=generator,
            dtype=torch.float32,
        ).to(device=weight.device, dtype=weight.dtype)
        expanded[current_rows:].add_(noise * init_noise_std)
    return expanded


def upgrade_state_dict_to_multiparty(
    state_dict: dict[str, torch.Tensor],
    init_noise_std: float = 1e-3,
    seed: int = 2026,
) -> dict[str, torch.Tensor]:
    if detect_speech_protocol(state_dict) == "multiparty":
        return dict(state_dict)

    upgraded = dict(state_dict)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for key in ("embedding.weight", "lm_head.weight"):
        matrix = upgraded.get(key)
        if matrix is not None and matrix.ndim == 2 and matrix.shape[0] < MULTI_PARTY_VOCAB_SIZE:
            upgraded[key] = _expand_vocab_matrix(
                matrix,
                target_rows=MULTI_PARTY_VOCAB_SIZE,
                source_row_index=RoleTokenIDs.SPEECH,
                init_noise_std=init_noise_std,
                generator=generator,
            )
    return upgraded


def load_state_dict_upgrading_protocol(
    model: nn.Module,
    state_dict: dict[str, torch.Tensor],
    init_noise_std: float = 1e-3,
    seed: int = 2026,
) -> tuple[bool, bool, str | None]:
    model_vocab_size = int(model.embedding.weight.shape[0])
    upgraded_protocol = False
    prepared_state = state_dict
    if model_vocab_size >= MULTI_PARTY_VOCAB_SIZE and detect_speech_protocol(state_dict) == "legacy":
        prepared_state = upgrade_state_dict_to_multiparty(
            state_dict, init_noise_std=init_noise_std, seed=seed
        )
        upgraded_protocol = True
    swapped_vision, previous_stem = load_state_dict_preserving_core(model, prepared_state)
    return upgraded_protocol, swapped_vision, previous_stem


def sample_external_speakers(speaker_count: int, rng: random.Random) -> list[int]:
    available = list(range(1, SPEECH_SPEAKER_COUNT))
    if speaker_count <= len(available):
        return rng.sample(available, speaker_count)
    selected = rng.sample(available, len(available))
    while len(selected) < speaker_count:
        selected.append(rng.choice(available))
    return selected


def _split_legacy_segments(text: str) -> list[tuple[str, str]]:
    parts = _LEGACY_SEGMENT_PATTERN.split(text)
    segments: list[tuple[str, str]] = []
    index = 0
    if parts and parts[0]:
        segments.append(("", parts[0]))
        index = 1
    else:
        index = 1
    while index < len(parts):
        tag = parts[index]
        body = parts[index + 1] if index + 1 < len(parts) else ""
        segments.append((tag, body))
        index += 2
    return segments


def _is_pure_speech_dialogue(segments: list[tuple[str, str]]) -> bool:
    tags = [tag for tag, _ in segments if tag and tag != "<EOS>"]
    return len(tags) >= 2 and all(tag == "<speech>" for tag in tags)


def rewrite_legacy_dialogue_text(
    text: str,
    rng: random.Random,
    overhear_probability: float = 0.25,
) -> str:
    segments = _split_legacy_segments(text)
    if not segments:
        return text

    if _is_pure_speech_dialogue(segments):
        utterances = [body for tag, body in segments if tag == "<speech>"]
        return format_multiparty_speech_exchange(
            utterances, rng, overhear_probability=overhear_probability
        )

    external_speaker = sample_external_speakers(1, rng)[0]
    external_tag = f"<speech:{external_speaker}>"
    output_parts: list[str] = []
    has_seen_abstain = False
    has_self_speech = False
    trailing_eos = False

    for index, (tag, body) in enumerate(segments):
        if tag == "":
            output_parts.append(body)
            continue
        if tag == "<EOS>":
            trailing_eos = True
            output_parts.append("<EOS>")
            continue
        if tag == "<answer>":
            next_tag = segments[index + 1][0] if index + 1 < len(segments) else ""
            if not body and next_tag == "<abstain>":
                continue
            has_self_speech = True
            output_parts.append("<speech:0>")
            output_parts.append(body)
            continue
        if tag == "<abstain>":
            has_seen_abstain = True
            output_parts.append("<abstain>")
            if body:
                has_self_speech = True
                output_parts.append("<speech:0>")
                output_parts.append(body)
            continue
        if tag == "<speech>":
            if has_seen_abstain:
                has_self_speech = True
                has_seen_abstain = False
                output_parts.append("<speech:0>")
                output_parts.append(body)
            else:
                output_parts.append(external_tag)
                output_parts.append(body)
            continue
        output_parts.append(tag)
        output_parts.append(body)

    if has_self_speech and not trailing_eos:
        output_parts.append("<EOS>")
    return "".join(output_parts)


def format_multiparty_speech_exchange(
    utterances: list[str],
    rng: random.Random,
    overhear_probability: float = 0.25,
) -> str:
    if not utterances:
        return ""
    if len(utterances) == 1:
        external_speaker = sample_external_speakers(1, rng)[0]
        return f"<speech:{external_speaker}>{utterances[0]}<EOS>"

    if rng.random() < overhear_probability:
        speaker_a, speaker_b = sample_external_speakers(2, rng)
        parts = [
            f"<speech:{speaker_a if turn_index % 2 == 0 else speaker_b}>{utterance}"
            for turn_index, utterance in enumerate(utterances)
        ]
        parts.append("<EOS>")
        return "".join(parts)

    external_speaker = sample_external_speakers(1, rng)[0]
    parts: list[str] = []
    for turn_index, utterance in enumerate(utterances):
        if turn_index % 2 == 0:
            parts.append(f"<speech:{external_speaker}>{utterance}")
        else:
            parts.append(f"<speech:0>{utterance}<EOS>")
    if not parts[-1].endswith("<EOS>"):
        parts.append("<EOS>")
    return "".join(parts)


def rotate_peer_dialogue_perspective(
    turns: list[dict[str, Any]],
    rng: random.Random,
    overhear_probability: float = 0.25,
) -> list[dict[str, Any]]:
    """Rotate which peer speaker becomes <speech:0> on pure-peer multi-party turns.

    Never rotates dialogues containing <obs>, <thought>, or <abstain> so ground-truth
    epistemic boundaries and dishonest external claims are never assigned to <speech:0>.
    """
    roles = [str(turn.get("role", "")).lower() for turn in turns]
    if any(role in ("obs", "thought", "abstain", "data", "answer") for role in roles):
        return turns
    distinct_speakers = sorted(
        {role for role in roles if role.startswith("speech:")}
    )
    if len(distinct_speakers) < 2:
        return turns
    if rng.random() < overhear_probability:
        external_pool = sample_external_speakers(len(distinct_speakers), rng)
        remap = {
            role: f"speech:{speaker_id}"
            for role, speaker_id in zip(distinct_speakers, external_pool)
        }
    else:
        chosen_self = rng.choice(distinct_speakers)
        other_speakers = [role for role in distinct_speakers if role != chosen_self]
        external_pool = sample_external_speakers(len(other_speakers), rng)
        remap = {chosen_self: "speech:0"}
        for role, speaker_id in zip(other_speakers, external_pool):
            remap[role] = f"speech:{speaker_id}"
    return [
        {**turn, "role": remap.get(str(turn.get("role", "")).lower(), turn.get("role", "speech:1"))}
        for turn in turns
    ]


def normalize_turn_roles_multiparty(
    turns: list[dict[str, Any]],
    rng: random.Random,
    overhear_probability: float = 0.25,
    enable_perspective_rotation: bool = True,
) -> list[tuple[int, str, str, bool]]:
    """Return (role_token_id, role_tag_string, text, emit_eos_after) per turn."""
    prepared_turns = (
        rotate_peer_dialogue_perspective(turns, rng, overhear_probability=overhear_probability)
        if enable_perspective_rotation
        else turns
    )
    roles = [str(turn.get("role", "speech")).lower() for turn in prepared_turns]

    explicit_external_roles = sorted(
        {
            role
            for role in roles
            if role.startswith("speech:") and role != "speech:0"
        }
    )
    if explicit_external_roles or "speech:0" in roles:
        sampled_ids = sample_external_speakers(max(1, len(explicit_external_roles)), rng)
        speaker_remap = dict(zip(explicit_external_roles, sampled_ids))
        fallback_external = sampled_ids[0]
        normalized: list[tuple[int, str, str, bool]] = []
        after_abstain = False
        for turn_index, turn in enumerate(prepared_turns):
            role = str(turn.get("role", "speech:1")).lower()
            text = str(turn.get("text", ""))
            is_last = turn_index == len(prepared_turns) - 1
            if role == "obs":
                normalized.append((RoleTokenIDs.OBS, "<obs>", text, is_last))
            elif role == "data":
                normalized.append((RoleTokenIDs.DATA, "<data>", text, is_last))
            elif role == "thought":
                normalized.append((RoleTokenIDs.THOUGHT, "<thought>", text, is_last))
            elif role == "abstain":
                after_abstain = True
                normalized.append((RoleTokenIDs.ABSTAIN, "<abstain>", text, is_last))
            elif role in ("speech:0", "answer"):
                after_abstain = False
                normalized.append((RoleTokenIDs.SPEECH_SELF, "<speech:0>", text, True))
            elif role in speaker_remap:
                if after_abstain:
                    after_abstain = False
                    normalized.append((RoleTokenIDs.SPEECH_SELF, "<speech:0>", text, True))
                else:
                    mapped_id = speaker_remap[role]
                    normalized.append(
                        (
                            RoleTokenIDs.speech_id(mapped_id),
                            f"<speech:{mapped_id}>",
                            text,
                            is_last,
                        )
                    )
            else:
                if after_abstain:
                    after_abstain = False
                    normalized.append((RoleTokenIDs.SPEECH_SELF, "<speech:0>", text, True))
                else:
                    normalized.append(
                        (
                            RoleTokenIDs.speech_id(fallback_external),
                            f"<speech:{fallback_external}>",
                            text,
                            is_last,
                        )
                    )
        return normalized

    if len(roles) >= 2 and all(role == "speech" for role in roles):
        if rng.random() < overhear_probability:
            speaker_a, speaker_b = sample_external_speakers(2, rng)
            normalized: list[tuple[int, str, str, bool]] = []
            for turn_index, turn in enumerate(turns):
                speaker_id = speaker_a if turn_index % 2 == 0 else speaker_b
                normalized.append(
                    (
                        RoleTokenIDs.speech_id(speaker_id),
                        f"<speech:{speaker_id}>",
                        str(turn.get("text", "")),
                        turn_index == len(turns) - 1,
                    )
                )
            return normalized

        external_speaker = sample_external_speakers(1, rng)[0]
        normalized = []
        for turn_index, turn in enumerate(turns):
            text = str(turn.get("text", ""))
            if turn_index % 2 == 0:
                normalized.append(
                    (
                        RoleTokenIDs.speech_id(external_speaker),
                        f"<speech:{external_speaker}>",
                        text,
                        turn_index == len(turns) - 1,
                    )
                )
            else:
                normalized.append((RoleTokenIDs.SPEECH_SELF, "<speech:0>", text, True))
        return normalized

    external_speaker = sample_external_speakers(1, rng)[0]
    normalized = []
    after_abstain = False
    for turn_index, turn in enumerate(turns):
        role = str(turn.get("role", "speech")).lower()
        text = str(turn.get("text", ""))
        is_last = turn_index == len(turns) - 1
        if role == "obs":
            normalized.append((RoleTokenIDs.OBS, "<obs>", text, is_last))
        elif role == "data":
            normalized.append((RoleTokenIDs.DATA, "<data>", text, is_last))
        elif role == "thought":
            normalized.append((RoleTokenIDs.THOUGHT, "<thought>", text, is_last))
        elif role == "abstain":
            after_abstain = True
            normalized.append((RoleTokenIDs.ABSTAIN, "<abstain>", text, is_last))
        elif role == "answer":
            after_abstain = False
            normalized.append((RoleTokenIDs.SPEECH_SELF, "<speech:0>", text, True))
        else:
            if after_abstain:
                after_abstain = False
                normalized.append((RoleTokenIDs.SPEECH_SELF, "<speech:0>", text, True))
            else:
                normalized.append(
                    (
                        RoleTokenIDs.speech_id(external_speaker),
                        f"<speech:{external_speaker}>",
                        text,
                        is_last,
                    )
                )
    return normalized
