"""Tests for anti-memorization slot renderer, first-mention masker, and shard auditor."""

from __future__ import annotations

import json
import random
from pathlib import Path

from src.torch_hirpa.cognitive_core.frontend import ProtectedByteSubwordTokenizer
from src.torch_hirpa.cognitive_core.masked_corpus import (
    EVAL_ENTITY_POOLS,
    TRAIN_ENTITY_POOLS,
    assert_zero_boilerplate,
    attach_korean_particle,
    audit_helium_shard,
    audit_surface_repetition,
    encode_with_first_mention_entity_mask,
    pack_masked_template_batch,
    render_masked_dialogue,
)


def test_korean_batchim_and_rieul_particles() -> None:
    assert attach_korean_particle("민수", "은/는") == "는"
    assert attach_korean_particle("서연", "은/는") == "은"
    assert attach_korean_particle("민수", "이/가") == "가"
    assert attach_korean_particle("서연", "이/가") == "이"
    assert attach_korean_particle("옥상", "으로/로") == "으로"
    assert attach_korean_particle("교실", "으로/로") == "로"
    assert attach_korean_particle("카페", "으로/로") == "로"


def test_train_and_eval_entity_pools_are_disjoint() -> None:
    for key, train_values in TRAIN_ENTITY_POOLS.items():
        eval_values = EVAL_ENTITY_POOLS[key]
        assert set(train_values).isdisjoint(set(eval_values)), f"Overlap in {key}"


def test_first_mention_masked_and_second_mention_unmasked() -> None:
    tokenizer = ProtectedByteSubwordTokenizer()
    record = {
        "id": "ko_mask_01",
        "lang": "ko",
        "domain": "clarification",
        "turns": [
            {"role": "speech", "text": "{p1:이/가} {place1:으로/로} 가면서 {term1:을/를} 챙겼다고 했어."},
            {"role": "speech", "text": "잠깐, 방금 말한 {term1:이/가} 정확히 뭘 가리키는 거야?"},
            {"role": "speech", "text": "{p1:은/는} 출입 전에 확인하는 점검표를 그렇게 부르더라."},
        ],
    }
    rendered = render_masked_dialogue(
        record, tokenizer, random.Random(7), split="train", first_mention_weight=0.0
    )
    assert "{" not in rendered.text and "}" not in rendered.text
    assert len(rendered.token_ids) == len(rendered.loss_weights)

    p1_bytes = len(rendered.bindings["p1"].encode("utf-8"))
    place_bytes = len(rendered.bindings["place1"].encode("utf-8"))
    term_bytes = len(rendered.bindings["term1"].encode("utf-8"))
    assert rendered.masked_token_count == p1_bytes + place_bytes + term_bytes

    abstain_record = {
        "id": "abs_door_01",
        "lang": "ko",
        "domain": "obs_vs_speech",
        "turns": [
            {"role": "obs", "text": "상자 겉면이 닫혀 있다."},
            {"role": "speech", "text": "안에 뭐가 들었어요?"},
            {"role": "abstain", "text": ""},
            {"role": "speech", "text": "닫혀 있어서 확인할 수 없어요."},
        ],
    }
    abstain_rendered = render_masked_dialogue(abstain_record, tokenizer, random.Random(3))
    assert "<answer><abstain><speech>" in abstain_rendered.text

    packed_tokens, packed_weights = pack_masked_template_batch(
        [record, abstain_record],
        batch_size=2,
        sequence_length=128,
        tokenizer=tokenizer,
        rng=random.Random(19),
    )
    assert len(packed_tokens) == 2 and len(packed_tokens[0]) == 129
    assert len(packed_weights) == 2 and len(packed_weights[0]) == 129
    assert any(weight == 0.0 for weight in packed_weights[0])
    assert any(weight == 1.0 for weight in packed_weights[0])

    flat_text = "<obs>민수가 빵을 먹었다.<speech>민수가 빵을 먹었나요?<answer>네, 민수가 빵을 먹었다.<EOS>"
    flat_tokens, flat_weights = encode_with_first_mention_entity_mask(
        flat_text, ["민수", "빵"], tokenizer, first_mention_weight=0.0
    )
    assert len(flat_tokens) == len(flat_weights)
    assert sum(1 for weight in flat_weights if weight == 0.0) == len("민수".encode("utf-8")) + len("빵".encode("utf-8"))

    tag_collision_text = "<speech>Did you check it?<answer>Yes, the answer is clear, and the answer helps.<EOS>"
    collision_tokens, collision_weights = encode_with_first_mention_entity_mask(
        tag_collision_text, ["answer"], tokenizer, first_mention_weight=0.0
    )
    assert collision_tokens == tokenizer.encode(tag_collision_text)
    assert sum(1 for weight in collision_weights if weight == 0.0) == len("answer")

    mixed_tokens, mixed_weights = pack_masked_template_batch(
        [record, {"text": flat_text, "mask_entities": ["민수", "빵"]}],
        batch_size=2,
        sequence_length=96,
        tokenizer=tokenizer,
        rng=random.Random(11),
    )
    assert len(mixed_tokens) == 2 and len(mixed_tokens[0]) == 97
    assert any(weight == 0.0 for weight in mixed_weights[0])


def test_shard_auditor_catches_bad_particles_and_passes_clean(tmp_path: Path) -> None:
    clean_file = tmp_path / "clean.jsonl"
    clean_row = {
        "id": "c1",
        "lang": "ko",
        "domain": "reasoning",
        "turns": [
            {"role": "speech", "text": "{p1:이/가} {obj1:을/를} 못 찾겠다고 했는데, 마지막으로 본 곳이 어디래?"},
            {"role": "speech", "text": "{place1} 근처라는데 아직 직접 확인한 건 아니래. 단정하기 전에 먼저 물어봐야겠어."},
        ],
    }
    clean_file.write_text(json.dumps(clean_row, ensure_ascii=False) + "\n", encoding="utf-8")
    report = audit_helium_shard(clean_file)
    assert report["issue_count"] == 0
    assert report["valid_rows"] == 1
    assert report["slotted_rows"] == 1

    dirty_file = tmp_path / "dirty.jsonl"
    dirty_row = {
        "id": "d1",
        "lang": "ko",
        "domain": "reasoning",
        "turns": [
            {"role": "speech", "text": "{p1}가 결론적으로 우리 아기한테 말했어."},
            {"role": "speech", "text": "그래."},
        ],
    }
    dirty_file.write_text(json.dumps(dirty_row, ensure_ascii=False) + "\n", encoding="utf-8")
    dirty_report = audit_helium_shard(dirty_file)
    assert dirty_report["issue_count"] >= 2


def test_surface_repetition_audit_flags_boilerplate_and_passes_unique(tmp_path: Path) -> None:
    clean_file = tmp_path / "unique.jsonl"
    clean_rows = [
        {
            "turns": [
                {"role": "speech:1", "text": "오후에 갑자기 바람이 세져서 옥상 문이 잠겼는지 확인해 봐야겠어."},
                {"role": "speech:0", "text": "아까 관리실 직원이 올라가는 걸 봤으니까 잠겼는지 물어보고 올게."},
            ]
        },
        {
            "turns": [
                {"role": "speech:1", "text": "회의 자료에 숫자 오타가 하나 있어서 배포 전에 다시 검토해야 해."},
                {"role": "speech:0", "text": "표 아래 합계부터 먼저 맞춰보고 수정된 파일로 바꿔둘게."},
            ]
        },
    ]
    clean_file.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in clean_rows) + "\n",
        encoding="utf-8",
    )
    clean_report = audit_surface_repetition(clean_file, max_segment_repeat=3)
    assert clean_report["passed"] is True
    assert clean_report["max_segment_repeat"] == 1
    assert clean_report["top_offenders"] == []

    boilerplate_file = tmp_path / "boilerplate.jsonl"
    boilerplate_rows = [
        {
            "text": "<obs>민수가 빵을 샀다.<speech>이 문장이 무슨 상황인지 정확히 설명해 주세요.<answer>조건이 부족해서 단정할 수 없습니다.<EOS>"
        }
        for _ in range(5)
    ]
    boilerplate_file.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in boilerplate_rows) + "\n",
        encoding="utf-8",
    )
    boilerplate_report = audit_surface_repetition(boilerplate_file, max_segment_repeat=3)
    assert boilerplate_report["passed"] is False
    assert boilerplate_report["max_segment_repeat"] == 5
    assert len(boilerplate_report["top_offenders"]) >= 2

    assert assert_zero_boilerplate(clean_file, max_segment_repeat=3)["passed"] is True
    try:
        assert_zero_boilerplate(boilerplate_file, max_segment_repeat=3)
        raise AssertionError("Expected ValueError for repeated boilerplate")
    except ValueError as error:
        assert "max_segment_repeat=5" in str(error)
