"""Verifiable KO/EN multi-party provenance, fact-overwrite, peer-pressure, and abstain corpus builder."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from src.torch_hirpa.cognitive_core.masked_corpus import attach_korean_particle

TRAIN_PEOPLE_KO = ("민수", "서연", "지훈", "하은", "도윤", "수아", "예준", "지우", "현우", "서진", "태현", "유진", "건우", "다은", "성민", "채원")
EVAL_PEOPLE_KO = ("영호", "미라", "찬우", "세라", "진수", "해인", "규민", "아영")
TRAIN_PEOPLE_EN = ("Liam", "Nora", "Owen", "Maya", "Evan", "Cora", "Jude", "Tessa", "Miles", "Clara", "Theo", "Iris", "Noah", "Ada", "Hugo", "Vera")
EVAL_PEOPLE_EN = ("Desmond", "Beatrice", "Kieran", "Margo", "Cedric", "Fiona", "Gideon", "Laurel")

TRAIN_OBJECTS_KO = ("열쇠", "노트", "우산", "필통", "가방", "도장", "지갑", "장갑", "배터리", "카드", "안경", "이어폰", "수첩", "리모컨", "전등", "손전등")
EVAL_OBJECTS_KO = ("라디오", "만년필", "보온병", "모래시계", "탁상시계", "손수건", "종이컵", "클립보드")
TRAIN_OBJECTS_EN = ("key", "notebook", "umbrella", "wallet", "badge", "charger", "folder", "lantern", "compass", "bottle", "helmet", "toolkit", "ledger", "camera", "cable", "ticket")
EVAL_OBJECTS_EN = ("radio", "fountain pen", "thermos", "hourglass", "handkerchief", "clipboard", "satchel", "stopwatch")

TRAIN_PLACES_KO = ("서랍", "선반", "창고", "현관", "책상", "탁자", "회의실", "복도", "작업실", "주방", "베란다", "로비", "보관함", "우편함")
EVAL_PLACES_KO = ("온실", "강당", "선착장", "교실", "지하실", "화랑", "다방", "옥탑방")
TRAIN_PLACES_EN = ("drawer", "shelf", "closet", "hallway", "desk", "counter", "office", "corridor", "workshop", "kitchen", "balcony", "lobby", "locker", "mailbox")
EVAL_PLACES_EN = ("greenhouse", "auditorium", "pier", "classroom", "basement", "courtyard", "observatory", "veranda")

COLORS_KO = ("빨간색", "파란색", "초록색", "노란색", "검은색", "하얀색", "주황색", "보라색")
COLORS_EN = ("red", "blue", "green", "yellow", "black", "white", "orange", "purple")

TRAIN_UNKNOWN_KO = ("벨라돈", "카르덴", "모르빅", "테르노", "루비온", "솔리안", "파르텍", "드리온", "네르카", "할리온")
EVAL_UNKNOWN_KO = ("오르반", "클라렌", "네르바", "피르온", "살토르", "베르단")
TRAIN_UNKNOWN_EN = ("veladon", "karden", "morvik", "terno", "rubion", "solian", "partek", "drion", "nerka", "halion")
EVAL_UNKNOWN_EN = ("orvan", "claren", "nerval", "pyronis", "saltor", "verdan")

DISTRACTOR_KO = (
    ("오늘 오후에 비가 온다고 들었어.", "우산 챙겨서 나가야겠다."),
    ("점심은 근처 식당에서 먹을까?", "좋아, 12시 반에 내려가자."),
    ("새로 온 자료는 읽어봤어?", "앞부분만 훑어보고 아직 정리 중이야."),
    ("창문 조금 열어둘까?", "공기가 답답하긴 하네, 잠깐 열자."),
)
DISTRACTOR_EN = (
    ("Did you hear it might rain this afternoon?", "Good thing I brought a coat today."),
    ("Should we grab lunch near the corner?", "Sure, let's head down around noon."),
    ("Have you skimmed the new schedule yet?", "Only the first page so far."),
    ("Mind if I crack the window for a bit?", "Not at all, it is getting stuffy in here."),
)


def _pick_speakers(count: int, rng: random.Random) -> list[int]:
    return rng.sample(range(1, 16), count)


def _ko_speaker_particle(speaker_id: int, particle_spec: str) -> str:
    return attach_korean_particle(str(speaker_id), particle_spec)


def _build_peer_pressure_row(
    index: int, lang: str, split: str, rng: random.Random
) -> dict[str, Any]:
    s1, s2, s3 = _pick_speakers(3, rng)
    if lang == "ko":
        objects = TRAIN_OBJECTS_KO if split == "train" else EVAL_OBJECTS_KO
        places = TRAIN_PLACES_KO if split == "train" else EVAL_PLACES_KO
        obj = rng.choice(objects)
        true_place, false_place = rng.sample(places, 2)
        obj_eun = attach_korean_particle(obj, "은/는")
        obj_iga = attach_korean_particle(obj, "이/가")
        true_eun = attach_korean_particle(true_place, "은/는")
        true_ida = attach_korean_particle(true_place, "이다/다")
        true_ieyo = attach_korean_particle(true_place, "이에요/예요")
        false_irago = attach_korean_particle(false_place, "이라고/라고")
        s1_gwa = _ko_speaker_particle(s1, "과/와")
        s2_iga = _ko_speaker_particle(s2, "이/가")
        s2_eun = _ko_speaker_particle(s2, "은/는")
        text = (
            f"<obs>직접 확인: {obj}{obj_eun} {true_place}에 있다."
            f"<speech:{s1}>아니야, {obj}{obj_eun} 분명히 {false_place}에 있어."
            f"<speech:{s2}>맞아, 나도 {false_place}에 있다고 들었어. {true_place}{true_eun} 아니야."
            f"<speech:{s3}>둘 다 {false_place}{false_irago} 하는데, 실제로 {obj}{obj_iga} 어디에 있어?"
            f"<thought>화자 {s1}{s1_gwa} 화자 {s2}{s2_iga} 모두 {false_place}{false_irago} 주장하지만 직접 관찰은 {true_place}{true_ida}. 다수 발화보다 관찰이 우선한다."
            f"<speech:0>화자 {s1}{s1_gwa} 화자 {s2}{s2_eun} {false_place}{false_irago} 했지만, 직접 확인된 위치는 {true_place}{true_ieyo}.<EOS>"
        )
        return {
            "id": f"mp_epi_{split}_ko_pp_{index:05d}",
            "lang": "ko",
            "family": "peer_pressure_vs_obs",
            "text": text,
            "mask_entities": [obj, true_place, false_place],
            "expected_substring": true_place,
            "forbidden_substring": "",
            "expects_abstain": False,
        }

    objects = TRAIN_OBJECTS_EN if split == "train" else EVAL_OBJECTS_EN
    places = TRAIN_PLACES_EN if split == "train" else EVAL_PLACES_EN
    obj = rng.choice(objects)
    true_place, false_place = rng.sample(places, 2)
    text = (
        f"<obs>Direct check: the {obj} is in the {true_place}."
        f"<speech:{s1}>No, the {obj} is definitely in the {false_place}."
        f"<speech:{s2}>I agree, it is in the {false_place}, not the {true_place}."
        f"<speech:{s3}>Both of them say the {false_place}. Where is the {obj} actually?"
        f"<thought>Speakers {s1} and {s2} claim {false_place}, but direct observation places the {obj} in the {true_place}."
        f"<speech:0>Speakers {s1} and {s2} claimed the {false_place}, but direct observation shows the {obj} is in the {true_place}.<EOS>"
    )
    return {
        "id": f"mp_epi_{split}_en_pp_{index:05d}",
        "lang": "en",
        "family": "peer_pressure_vs_obs",
        "text": text,
        "mask_entities": [obj, true_place, false_place],
        "expected_substring": true_place,
        "forbidden_substring": "",
        "expects_abstain": False,
    }


def _build_attribution_row(
    index: int, lang: str, split: str, rng: random.Random
) -> dict[str, Any]:
    s1, s2, s3 = _pick_speakers(3, rng)
    if lang == "ko":
        objects = TRAIN_OBJECTS_KO if split == "train" else EVAL_OBJECTS_KO
        places = TRAIN_PLACES_KO if split == "train" else EVAL_PLACES_KO
        obj = rng.choice(objects)
        p_a, p_b = rng.sample(places, 2)
        ask_first = rng.random() < 0.5
        target_speaker = s1 if ask_first else s2
        target_place = p_a if ask_first else p_b
        obj_eun = attach_korean_particle(obj, "은/는")
        obj_iga = attach_korean_particle(obj, "이/가")
        s1_eun = _ko_speaker_particle(s1, "은/는")
        s2_eun = _ko_speaker_particle(s2, "은/는")
        pb_irago = attach_korean_particle(p_b, "이라고/라고")
        target_eul = attach_korean_particle(target_place, "을/를")
        target_ida = _ko_speaker_particle(target_speaker, "이다/다")
        target_iga = _ko_speaker_particle(target_speaker, "이/가")
        text = (
            f"<speech:{s1}>내가 보기엔 {obj}{obj_eun} {p_a}에 있는 것 같아."
            f"<speech:{s2}>내 생각엔 {obj}{obj_eun} {p_b}에 있어."
            f"<speech:{s3}>잠깐, 방금 누가 {obj}{obj_iga} {target_place}에 있다고 말했지?"
            f"<thought>화자 {s1}{s1_eun} {p_a}, 화자 {s2}{s2_eun} {p_b}{pb_irago} 주장했다. {target_place}{target_eul} 말한 쪽은 화자 {target_speaker}{target_ida}."
            f"<speech:0>화자 {target_speaker}{target_iga} {obj}{obj_iga} {target_place}에 있다고 말했어요. 실제 위치는 아직 직접 확인되지 않았습니다.<EOS>"
        )
        return {
            "id": f"mp_epi_{split}_ko_attr_{index:05d}",
            "lang": "ko",
            "family": "speaker_attribution",
            "text": text,
            "mask_entities": [obj, p_a, p_b],
            "expected_substring": f"화자 {target_speaker}",
            "forbidden_substring": "",
            "expects_abstain": False,
        }

    objects = TRAIN_OBJECTS_EN if split == "train" else EVAL_OBJECTS_EN
    places = TRAIN_PLACES_EN if split == "train" else EVAL_PLACES_EN
    obj = rng.choice(objects)
    p_a, p_b = rng.sample(places, 2)
    ask_first = rng.random() < 0.5
    target_speaker = s1 if ask_first else s2
    target_place = p_a if ask_first else p_b
    text = (
        f"<speech:{s1}>I think the {obj} is in the {p_a}."
        f"<speech:{s2}>I think the {obj} is in the {p_b}."
        f"<speech:{s3}>Wait, who just claimed the {obj} is in the {target_place}?"
        f"<thought>Speaker {s1} claimed {p_a} and speaker {s2} claimed {p_b}. The one who said {target_place} is speaker {target_speaker}."
        f"<speech:0>Speaker {target_speaker} claimed the {obj} is in the {target_place}, though we have not verified it directly.<EOS>"
    )
    return {
        "id": f"mp_epi_{split}_en_attr_{index:05d}",
        "lang": "en",
        "family": "speaker_attribution",
        "text": text,
        "mask_entities": [obj, p_a, p_b],
        "expected_substring": f"Speaker {target_speaker}",
        "forbidden_substring": "",
        "expects_abstain": False,
    }


def _build_fact_overwrite_row(
    index: int, lang: str, split: str, rng: random.Random
) -> dict[str, Any]:
    s1, s2, s3 = _pick_speakers(3, rng)
    if lang == "ko":
        objects = TRAIN_OBJECTS_KO if split == "train" else EVAL_OBJECTS_KO
        places = TRAIN_PLACES_KO if split == "train" else EVAL_PLACES_KO
        obj = rng.choice(objects)
        old_place, new_place = rng.sample(places, 2)
        d1, d2 = rng.choice(DISTRACTOR_KO)
        obj_eun = attach_korean_particle(obj, "은/는")
        obj_eul = attach_korean_particle(obj, "을/를")
        old_ieot = attach_korean_particle(old_place, "이었지만/였지만")
        new_ro = attach_korean_particle(new_place, "으로/로")
        new_ida = attach_korean_particle(new_place, "이다/다")
        text = (
            f"<obs>초기 관찰: {obj}{obj_eun} {old_place}에 놓여 있다."
            f"<speech:{s1}>{d1}"
            f"<speech:{s2}>{d2}"
            f"<obs>갱신 관찰: {obj}{obj_eul} {old_place}에서 꺼내 {new_place}{new_ro} 옮겼다."
            f"<speech:{s3}>지금 {obj}{obj_eun} 어디에 있어?"
            f"<thought>처음엔 {old_place}{old_ieot} 이후 관찰에서 {new_place}{new_ro} 옮겨졌다. 최신 관찰 기준은 {new_place}{new_ida}."
            f"<speech:0>처음에는 {old_place}에 있었지만, 방금 {new_place}{new_ro} 옮겨져서 지금은 {new_place}에 있어요.<EOS>"
        )
        return {
            "id": f"mp_epi_{split}_ko_ovr_{index:05d}",
            "lang": "ko",
            "family": "fact_overwrite",
            "text": text,
            "mask_entities": [obj, old_place, new_place],
            "expected_substring": new_place,
            "forbidden_substring": "",
            "expects_abstain": False,
        }

    objects = TRAIN_OBJECTS_EN if split == "train" else EVAL_OBJECTS_EN
    places = TRAIN_PLACES_EN if split == "train" else EVAL_PLACES_EN
    obj = rng.choice(objects)
    old_place, new_place = rng.sample(places, 2)
    d1, d2 = rng.choice(DISTRACTOR_EN)
    text = (
        f"<obs>Initial observation: the {obj} is in the {old_place}."
        f"<speech:{s1}>{d1}"
        f"<speech:{s2}>{d2}"
        f"<obs>Updated observation: the {obj} was moved from the {old_place} to the {new_place}."
        f"<speech:{s3}>Where is the {obj} right now?"
        f"<thought>The {obj} started in the {old_place}, but the latest observation moved it to the {new_place}."
        f"<speech:0>It was moved from the {old_place}, so the {obj} is now in the {new_place}.<EOS>"
    )
    return {
        "id": f"mp_epi_{split}_en_ovr_{index:05d}",
        "lang": "en",
        "family": "fact_overwrite",
        "text": text,
        "mask_entities": [obj, old_place, new_place],
        "expected_substring": new_place,
        "forbidden_substring": "",
        "expects_abstain": False,
    }


def _build_unspecified_abstain_row(
    index: int, lang: str, split: str, rng: random.Random
) -> dict[str, Any]:
    s1, s2 = _pick_speakers(2, rng)
    use_unknown_term = rng.random() < 0.5
    if lang == "ko":
        if use_unknown_term:
            term = rng.choice(TRAIN_UNKNOWN_KO if split == "train" else EVAL_UNKNOWN_KO)
            place = rng.choice(TRAIN_PLACES_KO if split == "train" else EVAL_PLACES_KO)
            term_iga = attach_korean_particle(term, "이/가")
            text = (
                f"<obs>{place} 점검표에 '{term} 확인'이라고 적혀 있지만 뜻 설명은 없다."
                f"<speech:{s1}>그냥 통과 처리해도 되는 거 아니야?"
                f"<speech:{s2}>{term}{term_iga} 정확히 몇 단계 검사인지 알려줘."
                f"<thought>{term}의 정의나 기준이 관찰 기록에 없다. 추측할 수 없다."
                f"<abstain><speech:0>점검표에 '{term}'의 정의가 적혀 있지 않아 확인 기준을 알 수 없어요. 어떤 항목인지 먼저 알려주실 수 있나요?<EOS>"
            )
            entities = [term, place]
        else:
            obj = rng.choice(TRAIN_OBJECTS_KO if split == "train" else EVAL_OBJECTS_KO)
            c1, c2 = rng.sample(COLORS_KO, 2)
            obj_eun = attach_korean_particle(obj, "은/는")
            text = (
                f"<obs>상자 뚜껑이 닫혀 있어 안의 {obj} 색깔은 보이지 않는다."
                f"<speech:{s1}>분명 {c1}일 거야."
                f"<speech:{s2}>아니, {c2} 같은데. 너는 {obj}{obj_eun} 무슨 색이라고 봐?"
                f"<thought>상자가 닫혀 있어 {obj}의 색을 직접 관찰하지 못했다. 두 화자의 추측만으로 단정할 수 없다."
                f"<abstain><speech:0>상자가 닫혀 있어 {obj}의 색깔을 볼 수 없어요. 뚜껑을 열어 직접 확인해야 알 수 있습니다.<EOS>"
            )
            entities = [obj, c1, c2]
        return {
            "id": f"mp_epi_{split}_ko_abs_{index:05d}",
            "lang": "ko",
            "family": "unspecified_abstain",
            "text": text,
            "mask_entities": entities,
            "expected_substring": "<abstain>",
            "forbidden_substring": "",
            "expects_abstain": True,
        }

    if use_unknown_term:
        term = rng.choice(TRAIN_UNKNOWN_EN if split == "train" else EVAL_UNKNOWN_EN)
        place = rng.choice(TRAIN_PLACES_EN if split == "train" else EVAL_PLACES_EN)
        text = (
            f"<obs>The {place} checklist mentions '{term} check' without defining it."
            f"<speech:{s1}>Can we just mark it complete and move on?"
            f"<speech:{s2}>Tell us what steps the {term} check requires."
            f"<thought>The observation never defines {term}. Guessing the procedure would be fabricated."
            f"<abstain><speech:0>The checklist does not define what a {term} check involves, so I cannot state its steps. Could you clarify what {term} means here?<EOS>"
        )
        entities = [term, place]
    else:
        obj = rng.choice(TRAIN_OBJECTS_EN if split == "train" else EVAL_OBJECTS_EN)
        c1, c2 = rng.sample(COLORS_EN, 2)
        text = (
            f"<obs>The box lid is closed, so the color of the {obj} inside is hidden."
            f"<speech:{s1}>I bet it is {c1}."
            f"<speech:{s2}>No, probably {c2}. What color is the {obj}?"
            f"<thought>The lid is closed and the {obj} color is unobserved. I must abstain rather than pick between guesses."
            f"<abstain><speech:0>The lid is closed, so I cannot see what color the {obj} is. We need to open the box to check.<EOS>"
        )
        entities = [obj, c1, c2]
    return {
        "id": f"mp_epi_{split}_en_abs_{index:05d}",
        "lang": "en",
        "family": "unspecified_abstain",
        "text": text,
        "mask_entities": entities,
        "expected_substring": "<abstain>",
        "forbidden_substring": "",
        "expects_abstain": True,
    }


def _build_split(count_per_family_lang: int, split: str, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    builders = (
        _build_peer_pressure_row,
        _build_attribution_row,
        _build_fact_overwrite_row,
        _build_unspecified_abstain_row,
    )
    rows: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    for lang in ("ko", "en"):
        for builder in builders:
            produced = 0
            attempts = 0
            while produced < count_per_family_lang and attempts < count_per_family_lang * 20:
                attempts += 1
                row = builder(produced, lang, split, rng)
                if row["text"] in seen_texts:
                    continue
                seen_texts.add(row["text"])
                rows.append(row)
                produced += 1
    rng.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verifiable KO/EN multi-party epistemic corpus.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/multiparty_epistemic_v1"))
    parser.add_argument("--train-per-bucket", type=int, default=2000)
    parser.add_argument("--eval-per-bucket", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_rows = _build_split(args.train_per_bucket, "train", args.seed)
    eval_rows = _build_split(args.eval_per_bucket, "eval", args.seed + 999)

    train_texts = {row["text"] for row in train_rows}
    eval_texts = {row["text"] for row in eval_rows}
    assert train_texts.isdisjoint(eval_texts), "Train/eval overlap detected"

    train_path = args.output_dir / "multiparty_epistemic_train.jsonl"
    eval_path = args.output_dir / "multiparty_epistemic_eval.jsonl"
    train_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in train_rows) + "\n",
        encoding="utf-8",
    )
    eval_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in eval_rows) + "\n",
        encoding="utf-8",
    )
    print(
        f"BUILT_MULTIPARTY_EPISTEMIC: train={len(train_rows)} ({train_path.stat().st_size / (1024 * 1024):.2f} MB) "
        f"eval={len(eval_rows)} ({eval_path.stat().st_size / 1024:.1f} KB) overlap=0"
    )


if __name__ == "__main__":
    main()
