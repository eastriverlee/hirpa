"""Anti-memorization slot renderer, first-mention entity loss masker, and shard auditor."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.speech_protocol import (
    normalize_turn_roles_multiparty,
    rewrite_legacy_dialogue_text,
)

ALLOWED_SLOT_NAMES: frozenset[str] = frozenset(
    {"p1", "p2", "p3", "obj1", "obj2", "place1", "place2", "term1", "num1"}
)

SLOT_PATTERN = re.compile(r"\{([a-z0-9_]+)(?::([^}]+))?\}")
HARDCODED_KO_PARTICLE_PATTERN = re.compile(
    r"\{(?:p[1-3]|obj[1-2]|place[1-2]|term1)\}(?:은|는|이|가|을|를|과|와|으로|로|이란|란|이라는|라는)(?=[\s.,?!\"')\]<]|$)"
)

BANNED_PHRASES: tuple[str, ...] = (
    "as an ai",
    "as a language model",
    "great question",
    "certainly!",
    "i'd be happy to",
    "here is a summary",
    "in conclusion,",
    "to summarize,",
    "**question:**",
    "**answer:**",
    "partner:",
    "상대방:",
    "우리 아기",
    "옹알이",
    "결론적으로",
    "요약하자면",
    "중요한 점은",
    "인공지능으로서",
    "언어 모델로서",
)

TRAIN_ENTITY_POOLS: dict[str, tuple[str, ...]] = {
    "person_ko": (
        "민수", "서연", "도윤", "하린", "지훈", "유진", "태현", "수빈", "은우", "채원",
        "정우", "다은", "현준", "소연", "시우", "가은", "승민", "예린", "재원", "나연",
        "우진", "지민", "건우", "하윤", "준호", "민지", "성민", "아린", "동현", "수아",
        "재현", "서현", "민재", "유나", "경민", "보람", "세훈", "지혜", "태윤", "은지",
    ),
    "person_en": (
        "Hannah", "Daniel", "Claire", "Marcus", "Nora", "Owen", "Tessa", "Liam", "Maya", "Caleb",
        "Elena", "Victor", "Grace", "Julian", "Naomi", "Simon", "Rachel", "Arthur", "Lydia", "Henry",
        "Audrey", "Martin", "Sophie", "Peter", "Irene", "Nathan", "Clara", "Isaac", "Miriam", "Colin",
        "Phoebe", "Grant", "Alice", "Philip", "Helen", "Gavin", "Esther", "Trevor", "Martha", "Roman",
    ),
    "object_ko": (
        "우산", "머그컵", "노트북", "열쇠", "안경", "가방", "수첩", "충전기", "자전거", "시계",
        "접시", "주전자", "스웨터", "장갑", "이어폰", "책갈피", "필통", "물병", "손전등", "나침반",
        "쿠션", "달력", "서류철", "도장", "지갑", "스탠드", "리모컨", "거울", "바구니", "화분",
    ),
    "object_en": (
        "umbrella", "mug", "notebook", "keychain", "glasses", "backpack", "folder", "charger", "bicycle", "watch",
        "teapot", "sweater", "gloves", "bookmark", "flask", "flashlight", "compass", "calendar", "binder", "wallet",
        "lamp", "remote", "mirror", "basket", "planter", "tray", "scarf", "pitcher", "stapler", "ledger",
    ),
    "place_ko": (
        "서점", "도서관", "카페", "현관", "옥상", "복도", "회의실", "창고", "정류장", "공원",
        "식당", "주방", "거실", "작업실", "지하철역", "문구점", "세탁소", "약국", "벤치", "테라스",
        "주차장", "다락방", "베란다", "상담실", "우체국", "제과점", "전시실", "휴게실",
    ),
    "place_en": (
        "bookstore", "library", "cafe", "hallway", "rooftop", "corridor", "meeting room", "storage room",
        "bus stop", "park", "kitchen", "living room", "studio", "station", "stationery shop", "pharmacy",
        "terrace", "parking lot", "attic", "balcony", "post office", "bakery", "gallery", "lounge",
    ),
    "term_ko": (
        "카르넬", "솔리안", "벤토라", "미르칸", "테르노", "라베르", "코델라", "드라빈", "페르온", "나르빅",
        "칼모스", "로렌타", "세르반", "올리안", "바르텐", "루메나", "타르빈", "제노아르", "노르텍", "실바론",
        "메르토", "브라논", "엘도라", "파르센", "키르온", "하르벤", "다르코", "벨로아", "트레빈", "아르몬",
    ),
    "term_en": (
        "vortel", "selvik", "caldra", "marvix", "torben", "dravin", "lumenor", "kestrelin", "norvex", "brenor",
        "talvis", "corlan", "meridian-k", "fendral", "sornak", "valenis", "quoril", "pelmar", "arnex", "dorvel",
        "halven", "vernix", "trelis", "orbanic", "zeltor", "carmex", "rivenor", "paltin", "solvian", "delrik",
    ),
}

EVAL_ENTITY_POOLS: dict[str, tuple[str, ...]] = {
    "person_ko": ("영호", "미라", "찬우", "세라", "진수", "해인", "규민", "아영", "상훈", "윤서"),
    "person_en": ("Desmond", "Beatrice", "Kieran", "Margo", "Cedric", "Fiona", "Gideon", "Laurel", "Tobias", "Willa"),
    "object_ko": ("라디오", "만년필", "보온병", "모래시계", "탁상시계", "손수건", "종이컵", "클립보드"),
    "object_en": ("radio", "fountain pen", "thermos", "hourglass", "handkerchief", "clipboard", "satchel", "lantern"),
    "place_ko": ("온실", "강당", "선착장", "교실", "지하실", "화랑", "다방", "옥탑방"),
    "place_en": ("greenhouse", "auditorium", "pier", "classroom", "basement", "courtyard", "observatory", "veranda"),
    "term_ko": ("오르반", "클라렌", "네르바", "피르온", "살토르", "베르단", "루카스톤", "말로렌"),
    "term_en": ("orvan", "claren", "nerval", "pyronis", "saltor", "verdan", "maloren", "kaldor"),
}

SLOT_CATEGORY_MAP: dict[str, str] = {
    "p1": "person",
    "p2": "person",
    "p3": "person",
    "obj1": "object",
    "obj2": "object",
    "place1": "place",
    "place2": "place",
    "term1": "term",
    "num1": "number",
}


@dataclass
class RenderedMaskedSequence:
    text: str
    token_ids: list[int]
    loss_weights: list[float]
    masked_token_count: int
    total_token_count: int
    bindings: dict[str, str]


def _korean_batchim_info(word: str) -> tuple[bool, bool]:
    stripped = word.strip()
    if not stripped:
        return False, False
    last_char = stripped[-1]
    code = ord(last_char)
    if 0xAC00 <= code <= 0xD7A3:
        jongseong = (code - 0xAC00) % 28
        return jongseong != 0, jongseong == 8
    if last_char in "013678":
        return True, last_char in "178"
    return False, False


def attach_korean_particle(word: str, particle_spec: str) -> str:
    if "/" not in particle_spec:
        return particle_spec
    with_batchim, without_batchim = particle_spec.split("/", 1)
    has_batchim, is_rieul = _korean_batchim_info(word)
    if with_batchim == "으로" and without_batchim == "로":
        return without_batchim if (not has_batchim or is_rieul) else with_batchim
    return with_batchim if has_batchim else without_batchim


def sample_slot_bindings(
    lang: str,
    slot_names: set[str],
    rng: random.Random,
    split: str = "train",
) -> dict[str, str]:
    pools = TRAIN_ENTITY_POOLS if split == "train" else EVAL_ENTITY_POOLS
    suffix = "ko" if lang == "ko" else "en"
    bindings: dict[str, str] = {}
    used_per_category: dict[str, set[str]] = {}

    for slot_name in sorted(slot_names):
        category = SLOT_CATEGORY_MAP.get(slot_name, "")
        if category == "number":
            candidates = list(range(3, 60, 2)) if split == "train" else list(range(4, 62, 2))
            bindings[slot_name] = str(rng.choice(candidates))
            continue
        pool_key = f"{category}_{suffix}"
        pool = pools.get(pool_key, ())
        if not pool:
            bindings[slot_name] = slot_name
            continue
        used = used_per_category.setdefault(pool_key, set())
        available = [item for item in pool if item not in used]
        chosen = rng.choice(available or list(pool))
        used.add(chosen)
        bindings[slot_name] = chosen
    return bindings


def _role_token_for_name(role_name: str) -> int:
    mapping = {
        "speech": RoleTokenIDs.SPEECH,
        "obs": RoleTokenIDs.OBS,
        "data": RoleTokenIDs.DATA,
        "thought": RoleTokenIDs.THOUGHT,
        "answer": RoleTokenIDs.ANSWER,
        "abstain": RoleTokenIDs.ABSTAIN,
    }
    return mapping.get(role_name.lower(), RoleTokenIDs.SPEECH)


def _append_masked_template_text(
    template_text: str,
    bindings: dict[str, str],
    seen_slots: set[str],
    tokenizer: ProtectedByteSubwordTokenizer,
    first_mention_weight: float,
    token_ids: list[int],
    loss_weights: list[float],
    rendered_parts: list[str],
) -> None:
    cursor = 0
    for match in SLOT_PATTERN.finditer(template_text):
        plain_segment = template_text[cursor : match.start()]
        if plain_segment:
            plain_tokens = tokenizer.encode(plain_segment)
            token_ids.extend(plain_tokens)
            loss_weights.extend([1.0] * len(plain_tokens))
            rendered_parts.append(plain_segment)

        slot_name = match.group(1)
        particle_spec = match.group(2)
        entity_value = bindings.get(slot_name, match.group(0))
        is_first_mention = slot_name not in seen_slots
        seen_slots.add(slot_name)

        entity_tokens = tokenizer.encode(entity_value)
        entity_weight = first_mention_weight if is_first_mention else 1.0
        token_ids.extend(entity_tokens)
        loss_weights.extend([entity_weight] * len(entity_tokens))
        rendered_parts.append(entity_value)

        if particle_spec:
            particle = attach_korean_particle(entity_value, particle_spec)
            if particle:
                particle_tokens = tokenizer.encode(particle)
                token_ids.extend(particle_tokens)
                loss_weights.extend([1.0] * len(particle_tokens))
                rendered_parts.append(particle)
        cursor = match.end()

    tail_segment = template_text[cursor:]
    if tail_segment:
        tail_tokens = tokenizer.encode(tail_segment)
        token_ids.extend(tail_tokens)
        loss_weights.extend([1.0] * len(tail_tokens))
        rendered_parts.append(tail_segment)


def render_masked_dialogue(
    record: dict[str, Any],
    tokenizer: ProtectedByteSubwordTokenizer,
    rng: random.Random,
    split: str = "train",
    first_mention_weight: float = 0.0,
) -> RenderedMaskedSequence:
    lang = str(record.get("lang", "en"))
    turns = list(record.get("turns", []))
    found_slots: set[str] = set()
    for turn in turns:
        for match in SLOT_PATTERN.finditer(str(turn.get("text", ""))):
            found_slots.add(match.group(1))
    bindings = sample_slot_bindings(lang, found_slots, rng, split=split)

    seen_slots: set[str] = set()
    token_ids: list[int] = []
    loss_weights: list[float] = []
    rendered_parts: list[str] = []

    if tokenizer.enable_multi_party_speech:
        for role_id, role_tag, template_text, emit_eos in normalize_turn_roles_multiparty(turns, rng):
            token_ids.append(role_id)
            loss_weights.append(1.0)
            rendered_parts.append(role_tag)
            _append_masked_template_text(
                template_text,
                bindings,
                seen_slots,
                tokenizer,
                first_mention_weight,
                token_ids,
                loss_weights,
                rendered_parts,
            )
            if emit_eos:
                token_ids.append(RoleTokenIDs.EOS)
                loss_weights.append(1.0)
                rendered_parts.append("<EOS>")
    else:
        previous_role = ""
        for turn in turns:
            role_name = str(turn.get("role", "speech")).lower()
            if role_name == "abstain" and previous_role != "answer":
                token_ids.append(RoleTokenIDs.ANSWER)
                loss_weights.append(1.0)
                rendered_parts.append("<answer>")
            role_id = _role_token_for_name(role_name)
            token_ids.append(role_id)
            loss_weights.append(1.0)
            rendered_parts.append(f"<{role_name}>")
            previous_role = role_name
            _append_masked_template_text(
                str(turn.get("text", "")),
                bindings,
                seen_slots,
                tokenizer,
                first_mention_weight,
                token_ids,
                loss_weights,
                rendered_parts,
            )
        token_ids.append(RoleTokenIDs.EOS)
        loss_weights.append(1.0)
        rendered_parts.append("<EOS>")

    masked_count = sum(1 for weight in loss_weights if weight < 0.5)
    return RenderedMaskedSequence(
        text="".join(rendered_parts),
        token_ids=token_ids,
        loss_weights=loss_weights,
        masked_token_count=masked_count,
        total_token_count=len(token_ids),
        bindings=bindings,
    )


ROLE_TAG_SPLIT_PATTERN = re.compile(
    r"(<(?:obs|speech|speech:\d+|thought|answer|abstain|data|action|narration|search|act|EOS|BOS|PAD|UNK|SEP|CLS)>)"
)


def encode_with_first_mention_entity_mask(
    text: str,
    mask_entities: list[str],
    tokenizer: ProtectedByteSubwordTokenizer,
    first_mention_weight: float = 0.0,
) -> tuple[list[int], list[float]]:
    cleaned_entities: list[str] = []
    for entity in mask_entities:
        cleaned = entity.strip()
        if not cleaned or (cleaned.isascii() and len(cleaned) < 2):
            continue
        if cleaned not in cleaned_entities:
            cleaned_entities.append(cleaned)
    if not cleaned_entities:
        tokens = tokenizer.encode(text)
        return tokens, [1.0] * len(tokens)

    remaining = list(cleaned_entities)
    token_ids: list[int] = []
    loss_weights: list[float] = []

    for segment in ROLE_TAG_SPLIT_PATTERN.split(text):
        if not segment:
            continue
        if ROLE_TAG_SPLIT_PATTERN.fullmatch(segment):
            tag_tokens = tokenizer.encode(segment)
            token_ids.extend(tag_tokens)
            loss_weights.extend([1.0] * len(tag_tokens))
            continue

        segment_spans: list[tuple[int, int]] = []
        still_remaining: list[str] = []
        for entity in remaining:
            if entity.isascii():
                match = re.search(rf"\b{re.escape(entity)}\b", segment, flags=re.IGNORECASE)
                if match is not None:
                    segment_spans.append((match.start(), match.end()))
                    continue
            else:
                start = segment.find(entity)
                if start >= 0:
                    segment_spans.append((start, start + len(entity)))
                    continue
            still_remaining.append(entity)
        remaining = still_remaining

        if not segment_spans:
            plain_tokens = tokenizer.encode(segment)
            token_ids.extend(plain_tokens)
            loss_weights.extend([1.0] * len(plain_tokens))
            continue

        segment_spans.sort()
        merged: list[tuple[int, int]] = []
        for start, end in segment_spans:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))

        cursor = 0
        for start, end in merged:
            if start > cursor:
                plain_tokens = tokenizer.encode(segment[cursor:start])
                token_ids.extend(plain_tokens)
                loss_weights.extend([1.0] * len(plain_tokens))
            entity_tokens = tokenizer.encode(segment[start:end])
            token_ids.extend(entity_tokens)
            loss_weights.extend([first_mention_weight] * len(entity_tokens))
            cursor = end
        if cursor < len(segment):
            tail_tokens = tokenizer.encode(segment[cursor:])
            token_ids.extend(tail_tokens)
            loss_weights.extend([1.0] * len(tail_tokens))

    return token_ids, loss_weights


def pack_masked_template_batch(
    template_rows: list[dict[str, Any]],
    batch_size: int,
    sequence_length: int,
    tokenizer: ProtectedByteSubwordTokenizer,
    rng: random.Random,
    split: str = "train",
    first_mention_weight: float = 0.0,
) -> tuple[list[list[int]], list[list[float]]]:
    token_batch: list[list[int]] = []
    weight_batch: list[list[float]] = []
    target_length = sequence_length + 1
    for _ in range(batch_size):
        row_tokens: list[int] = []
        row_weights: list[float] = []
        while len(row_tokens) < target_length:
            record = rng.choice(template_rows)
            if "turns" in record:
                rendered = render_masked_dialogue(
                    record,
                    tokenizer,
                    rng,
                    split=split,
                    first_mention_weight=first_mention_weight,
                )
                row_tokens.extend(rendered.token_ids)
                row_weights.extend(rendered.loss_weights)
            else:
                flat_text = str(record.get("text", ""))
                if tokenizer.enable_multi_party_speech:
                    flat_text = rewrite_legacy_dialogue_text(flat_text, rng)
                flat_tokens, flat_weights = encode_with_first_mention_entity_mask(
                    flat_text,
                    list(record.get("mask_entities") or []),
                    tokenizer,
                    first_mention_weight=first_mention_weight,
                )
                row_tokens.extend(flat_tokens)
                row_weights.extend(flat_weights)
        token_batch.append(row_tokens[:target_length])
        weight_batch.append(row_weights[:target_length])
    return token_batch, weight_batch


def audit_surface_repetition(
    jsonl_path: Path,
    max_segment_repeat: int = 3,
    min_segment_length: int = 16,
) -> dict[str, Any]:
    segment_counts: Counter[str] = Counter()
    total_segments = 0
    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        record = json.loads(raw_line)
        if "turns" in record:
            for turn in record["turns"]:
                cleaned = " ".join(str(turn.get("text", "")).split())
                if len(cleaned) >= min_segment_length:
                    segment_counts[cleaned] += 1
                    total_segments += 1
        elif "text" in record:
            for segment in ROLE_TAG_SPLIT_PATTERN.split(str(record["text"])):
                if not segment or ROLE_TAG_SPLIT_PATTERN.fullmatch(segment):
                    continue
                cleaned = " ".join(segment.split())
                if len(cleaned) >= min_segment_length:
                    segment_counts[cleaned] += 1
                    total_segments += 1

    offenders = [
        {"count": count, "text": text[:120]}
        for text, count in segment_counts.most_common(10)
        if count > max_segment_repeat
    ]
    max_repeat = segment_counts.most_common(1)[0][1] if segment_counts else 0
    repeated_occurrences = sum(
        count for count in segment_counts.values() if count > max_segment_repeat
    )
    return {
        "file": jsonl_path.name,
        "total_segments": total_segments,
        "unique_segments": len(segment_counts),
        "max_segment_repeat": max_repeat,
        "repeated_segment_ratio": round(repeated_occurrences / max(1, total_segments), 4),
        "passed": max_repeat <= max_segment_repeat,
        "top_offenders": offenders,
    }


def assert_zero_boilerplate(
    jsonl_path: Path,
    max_segment_repeat: int = 3,
    min_segment_length: int = 16,
) -> dict[str, Any]:
    report = audit_surface_repetition(
        jsonl_path,
        max_segment_repeat=max_segment_repeat,
        min_segment_length=min_segment_length,
    )
    if not report["passed"]:
        raise ValueError(
            f"Surface repetition audit failed for {jsonl_path}: "
            f"max_segment_repeat={report['max_segment_repeat']} > {max_segment_repeat}; "
            f"offenders={report['top_offenders'][:3]}"
        )
    return report


def audit_helium_shard(
    shard_path: Path,
    heldout_texts: set[str] | None = None,
) -> dict[str, Any]:
    tokenizer = ProtectedByteSubwordTokenizer()
    rng = random.Random(2026)
    lines = [line for line in shard_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    issues: list[str] = []
    valid_rows = 0
    slotted_rows = 0
    ko_bytes = 0
    en_bytes = 0
    seen_texts: set[str] = set()
    duplicate_count = 0
    heldout_leak_count = 0
    masked_tokens_total = 0
    tokens_total = 0

    for line_number, raw_line in enumerate(lines, start=1):
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as error:
            issues.append(f"line {line_number}: invalid JSON ({error})")
            continue

        lang = str(record.get("lang", ""))
        turns = record.get("turns")
        if lang not in ("ko", "en") or not isinstance(turns, list) or len(turns) < 2:
            issues.append(f"line {line_number}: invalid lang or fewer than 2 turns")
            continue

        joined_template = " ".join(str(turn.get("text", "")) for turn in turns)
        lowered = joined_template.lower()
        for banned in BANNED_PHRASES:
            if banned in lowered:
                issues.append(f"line {line_number}: banned phrase {banned!r}")
                break

        if lang == "ko" and HARDCODED_KO_PARTICLE_PATTERN.search(joined_template):
            issues.append(f"line {line_number}: hardcoded Korean particle right after bare slot")

        unknown_slots = {
            match.group(1)
            for match in SLOT_PATTERN.finditer(joined_template)
            if match.group(1) not in ALLOWED_SLOT_NAMES
        }
        if unknown_slots:
            issues.append(f"line {line_number}: unknown slots {sorted(unknown_slots)}")
            continue

        normalized_template = " ".join(joined_template.split())
        if normalized_template in seen_texts:
            duplicate_count += 1
            continue
        seen_texts.add(normalized_template)

        if heldout_texts and normalized_template in heldout_texts:
            heldout_leak_count += 1

        if SLOT_PATTERN.search(joined_template):
            slotted_rows += 1

        rendered = render_masked_dialogue(record, tokenizer, rng, split="train", first_mention_weight=0.0)
        byte_len = len(rendered.text.encode("utf-8"))
        if lang == "ko":
            ko_bytes += byte_len
        else:
            en_bytes += byte_len
        masked_tokens_total += rendered.masked_token_count
        tokens_total += rendered.total_token_count
        valid_rows += 1

    return {
        "file": shard_path.name,
        "total_lines": len(lines),
        "valid_rows": valid_rows,
        "slotted_rows": slotted_rows,
        "slotted_ratio": round(slotted_rows / max(1, valid_rows), 4),
        "duplicate_count": duplicate_count,
        "heldout_leak_count": heldout_leak_count,
        "ko_bytes": ko_bytes,
        "en_bytes": en_bytes,
        "masked_token_ratio": round(masked_tokens_total / max(1, tokens_total), 4),
        "issue_count": len(issues),
        "sample_issues": issues[:10],
    }
