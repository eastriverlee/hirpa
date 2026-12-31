"""Convert exported OmnletEngine bilingual sentences into HIRPA epistemic, masked, and OCR corpora."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.torch_hirpa.cognitive_core.masked_corpus import (
    EVAL_ENTITY_POOLS,
    TRAIN_ENTITY_POOLS,
    attach_korean_particle,
)

KO_UNKNOWN_QUESTIONS: tuple[str, ...] = (
    "방금 나온 '{term}'{particle} 정확히 무엇을 가리키는 건가요?",
    "여기서 '{term}'{particle} 어떤 뜻으로 쓰신 건지 먼저 알 수 있을까요?",
    "'{term}'{particle} 처음 보는 단어라 확인이 필요해요. 무엇을 말하는 건가요?",
    "'{term}'에 대한 설명이 없어서 단정하기 어려워요. 어떤 의미인가요?",
)

EN_UNKNOWN_QUESTIONS: tuple[str, ...] = (
    "What does '{term}' refer to here? I need its definition before answering.",
    "I am not familiar with the term '{term}'. Could you clarify what it means?",
    "The context does not explain '{term}'. What does that word mean in this situation?",
    "Before I jump to a conclusion, what exactly do you mean by '{term}'?",
)

KO_CONDITIONAL_ABSTAIN_REPLIES: tuple[str, ...] = (
    "조건이 실제로 성립했는지 나와 있지 않아 결론을 단정할 수 없어요. 그 전제가 맞는지 먼저 알 수 있을까요?",
    "가정 조건만 적혀 있고 실제 상황은 빠져 있어서 판단하기 어려워요. 조건이 충족됐나요?",
    "전제가 참인지 확인되지 않아서 바로 답할 수 없어요. 앞선 조건이 일어났는지 알려 주실 수 있나요?",
)

EN_CONDITIONAL_ABSTAIN_REPLIES: tuple[str, ...] = (
    "Only the conditional rule is stated; whether the condition actually holds is missing. Did that condition happen?",
    "I cannot tell whether the premise is met from the observation alone. Could you confirm if the condition holds?",
    "The outcome depends on an unverified condition, so I need to know whether that premise is true first.",
)

DISALLOWED_ENGLISH_PATTERN = re.compile(
    r"\b(themselves|myself|himself|herself|itself|ourselves|yourselves|"
    r"who|whom|whose|where|which|what|mine|yours|hers|ours|theirs|this one|that one)\b"
    r"|\b(am|is|are|was|were)\s+(being|knowing|hating|liking|wanting|needing|loving|"
    r"preferring|believing|understanding|remembering|forgetting|seeing|hearing|owning|having)\b"
    r"|^it\s+(buys|bought|will buy|eats|ate|hates|likes|loves|wants|knows|sees|sells|sold|"
    r"drives|drove|reads|read|writes|wrote|cooks|cooked|washes|washed|teaches|taught|"
    r"studies|studied|chooses|chose|sends|sent|gives|gave)\b"
    r"|\bI\b[^,.?!]*\bme\b|\bwe\b[^,.?!]*\bus\b",
    re.IGNORECASE,
)

DISALLOWED_KOREAN_PATTERN = re.compile(
    r"(어디가|어디는|어디를|누구가|누구는|누구를|누구에게|무엇이|무엇은|무엇을|"
    r"거기가|거기는|여기가|여기는|저기가|저기는|"
    r"내 것이|내 것은|내 것을|네 것이|네 것은|네 것을|"
    r"그것이|그것은|이것이|이것은|저것이|저것은|"
    r"자신들|자기들|나는 저를|저는 나를|나는 나를|저는 저를)"
)


def _format_english_sentence(text: str, is_question: bool = False) -> str:
    cleaned = text.strip()
    if not cleaned:
        return ""
    cleaned = cleaned[0].upper() + cleaned[1:]
    if is_question:
        if not cleaned.endswith("?"):
            cleaned = cleaned.rstrip(".") + "?"
    elif cleaned[-1] not in ".?!":
        cleaned += "."
    return cleaned


def _format_korean_sentence(text: str, is_question: bool = False) -> str:
    cleaned = text.strip()
    if not cleaned:
        return ""
    if is_question:
        if not cleaned.endswith("?"):
            cleaned = cleaned.rstrip(".") + "?"
    elif cleaned[-1] not in ".?!":
        cleaned += "."
    return cleaned


def _is_clean_record(record: dict[str, Any]) -> bool:
    for key in ("en", "neg_en", "q_en", "sub_en", "main_en"):
        value = str(record.get(key) or "").strip()
        if value and DISALLOWED_ENGLISH_PATTERN.search(value):
            return False
    for key in ("ko", "neg_ko", "q_ko", "sub_ko", "main_ko"):
        value = str(record.get(key) or "").strip()
        if value and DISALLOWED_KOREAN_PATTERN.search(value):
            return False
    return True


def _korean_batchim_class(word: str) -> str:
    stripped = word.strip()
    if not stripped:
        return "none"
    code = ord(stripped[-1])
    if 0xAC00 <= code <= 0xD7A3:
        jongseong = (code - 0xAC00) % 28
        if jongseong == 0:
            return "open"
        if jongseong == 8:
            return "rieul"
        return "closed"
    return "other"


def _english_initial_class(word: str) -> str:
    stripped = word.strip().lower()
    if not stripped:
        return "consonant"
    return "vowel" if stripped[0] in "aeiou" else "consonant"


def _pick_matching_korean_term(entity: str, candidates: tuple[str, ...], rng: random.Random) -> str | None:
    target_class = _korean_batchim_class(entity)
    matching = [term for term in candidates if _korean_batchim_class(term) == target_class]
    if not matching and target_class == "rieul":
        matching = [term for term in candidates if _korean_batchim_class(term) == "closed"]
    if not matching:
        return None
    return rng.choice(matching)


def _pick_matching_english_term(entity: str, candidates: tuple[str, ...], rng: random.Random) -> str | None:
    target_class = _english_initial_class(entity)
    matching = [term for term in candidates if _english_initial_class(term) == target_class]
    if not matching:
        return None
    return rng.choice(matching)


def _replace_korean_entity(
    text: str,
    entities: list[str],
    candidates: tuple[str, ...],
    rng: random.Random,
) -> tuple[str, str] | None:
    for entity in entities:
        cleaned = entity.strip()
        if len(cleaned) < 2 or cleaned not in text:
            continue
        replacement = _pick_matching_korean_term(cleaned, candidates, rng)
        if replacement is None:
            continue
        return text.replace(cleaned, replacement, 1), replacement
    return None


def _replace_english_entity(
    text: str,
    entities: list[str],
    candidates: tuple[str, ...],
    rng: random.Random,
) -> tuple[str, str] | None:
    for entity in entities:
        cleaned = entity.strip()
        if len(cleaned) < 2:
            continue
        pattern = re.compile(rf"\b{re.escape(cleaned)}\b", flags=re.IGNORECASE)
        match = pattern.search(text)
        if match is None:
            continue
        replacement = _pick_matching_english_term(cleaned, candidates, rng)
        if replacement is None:
            continue
        matched_text = match.group(0)
        if matched_text[0].isupper():
            replacement_surface = replacement[0].upper() + replacement[1:]
        else:
            replacement_surface = replacement
        return text[: match.start()] + replacement_surface + text[match.end() :], replacement
    return None


def _build_rows_from_parallel(
    records: list[dict[str, Any]],
    rng: random.Random,
    split: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pools = TRAIN_ENTITY_POOLS if split == "train" else EVAL_ENTITY_POOLS
    ko_terms = pools["term_ko"]
    en_terms = pools["term_en"]

    epistemic_rows: list[dict[str, Any]] = []
    ambient_rows: list[dict[str, Any]] = []
    ko_verify_count = 0
    en_verify_count = 0
    ko_condition_count = 0
    en_condition_count = 0

    for index, record in enumerate(records):
        ko = _format_korean_sentence(str(record["ko"]))
        en = _format_english_sentence(str(record["en"]))
        negated_ko = _format_korean_sentence(str(record.get("neg_ko") or ""))
        negated_en = _format_english_sentence(str(record.get("neg_en") or ""))
        question_ko = _format_korean_sentence(str(record.get("q_ko") or ""), is_question=True)
        question_en = _format_english_sentence(str(record.get("q_en") or ""), is_question=True)
        kind = str(record.get("kind", "simple"))
        entities_ko = list(record.get("entities_ko") or [])
        entities_en = list(record.get("entities_en") or [])

        ambient_rows.append(
            {
                "id": f"omn_amb_ko_{index}",
                "lang": "ko",
                "kind": kind,
                "text": f"<speech>{ko}<EOS>",
                "mask_entities": entities_ko,
            }
        )
        ambient_rows.append(
            {
                "id": f"omn_amb_en_{index}",
                "lang": "en",
                "kind": kind,
                "text": f"<speech>{en}<EOS>",
                "mask_entities": entities_en,
            }
        )

        if question_ko and negated_ko:
            is_affirmative = (ko_verify_count % 2 == 0)
            cross_lingual = (ko_verify_count % 4 in (2, 3)) and (is_affirmative or bool(negated_en))
            observation_text = (
                (en if is_affirmative else negated_en)
                if cross_lingual
                else (ko if is_affirmative else negated_ko)
            )
            answer_text = f"네, {ko}" if is_affirmative else f"아니요, {negated_ko}"
            epistemic_rows.append(
                {
                    "id": f"omn_ver_ko_{index}",
                    "lang": "ko",
                    "family": "cross_lingual_verify" if cross_lingual else "polarity_verify",
                    "text": f"<obs>{observation_text}<speech>{question_ko}<answer>{answer_text}<EOS>",
                    "mask_entities": entities_en if cross_lingual else entities_ko,
                }
            )
            ko_verify_count += 1

        if question_en and negated_en:
            is_affirmative = (en_verify_count % 2 == 1)
            cross_lingual = (en_verify_count % 4 in (2, 3)) and (is_affirmative or bool(negated_ko))
            observation_text = (
                (ko if is_affirmative else negated_ko)
                if cross_lingual
                else (en if is_affirmative else negated_en)
            )
            en_lower = en[0].lower() + en[1:] if not en.startswith("I ") else en
            neg_en_lower = negated_en[0].lower() + negated_en[1:] if not negated_en.startswith("I ") else negated_en
            answer_text = f"Yes, {en_lower}" if is_affirmative else f"No, {neg_en_lower}"
            epistemic_rows.append(
                {
                    "id": f"omn_ver_en_{index}",
                    "lang": "en",
                    "family": "cross_lingual_verify" if cross_lingual else "polarity_verify",
                    "text": f"<obs>{observation_text}<speech>{question_en}<answer>{answer_text}<EOS>",
                    "mask_entities": entities_ko if cross_lingual else entities_en,
                }
            )
            en_verify_count += 1

        if kind == "condition" and record.get("sub_ko") and record.get("main_ko"):
            subordinate_ko = str(record["sub_ko"]).strip().rstrip(".")
            main_ko = _format_korean_sentence(str(record["main_ko"]))
            main_ko_bare = main_ko.rstrip(".")
            subordinate_en_raw = str(record.get("sub_en") or "").strip().rstrip(".")
            subordinate_en = _format_english_sentence(subordinate_en_raw).rstrip(".")
            subordinate_en_clause = (
                subordinate_en[0].lower() + subordinate_en[1:]
                if subordinate_en and not subordinate_en.startswith("I ")
                else subordinate_en
            )
            main_en = _format_english_sentence(str(record.get("main_en") or ""))
            main_en_bare = (
                (main_en[0].lower() + main_en[1:] if main_en and not main_en.startswith("I ") else main_en).rstrip(".")
            )
            if ko_condition_count % 2 == 0:
                epistemic_rows.append(
                    {
                        "id": f"omn_cond_ko_{index}",
                        "lang": "ko",
                        "family": "conditional_missing_premise",
                        "text": (
                            f"<obs>{ko}<speech>지금 결과적으로 '{main_ko_bare}' 상태가 확정된 건가요?"
                            f"<answer><abstain><speech>{rng.choice(KO_CONDITIONAL_ABSTAIN_REPLIES)}<EOS>"
                        ),
                        "mask_entities": entities_ko,
                    }
                )
            else:
                epistemic_rows.append(
                    {
                        "id": f"omn_cond_ko_{index}",
                        "lang": "ko",
                        "family": "conditional_grounded",
                        "text": (
                            f"<obs>{ko} 실제로 {subordinate_ko}.<speech>그럼 결과적으로 '{main_ko_bare}' 상태가 맞나요?"
                            f"<answer>네, 조건({subordinate_ko})이 충족되었으므로 {main_ko}<EOS>"
                        ),
                        "mask_entities": entities_ko,
                    }
                )
            ko_condition_count += 1
            if subordinate_en and main_en:
                if en_condition_count % 2 == 1:
                    epistemic_rows.append(
                        {
                            "id": f"omn_cond_en_{index}",
                            "lang": "en",
                            "family": "conditional_missing_premise",
                            "text": (
                                f"<obs>{en}<speech>Does that mean it is confirmed that {main_en_bare}?"
                                f"<answer><abstain><speech>{rng.choice(EN_CONDITIONAL_ABSTAIN_REPLIES)}<EOS>"
                            ),
                            "mask_entities": entities_en,
                        }
                    )
                else:
                    epistemic_rows.append(
                        {
                            "id": f"omn_cond_en_{index}",
                            "lang": "en",
                            "family": "conditional_grounded",
                            "text": (
                                f"<obs>{en} In fact, {subordinate_en_clause}.<speech>Does that mean {main_en_bare}?"
                                f"<answer>Yes, because the condition ({subordinate_en_clause}) holds, {main_en_bare}.<EOS>"
                            ),
                            "mask_entities": entities_en,
                        }
                    )
                en_condition_count += 1

        if index % 5 == 0 and entities_ko:
            replaced = _replace_korean_entity(ko, entities_ko, ko_terms, rng)
            if replaced is not None:
                mutated_ko, term_ko = replaced
                particle = attach_korean_particle(term_ko, "은/는")
                question = rng.choice(KO_UNKNOWN_QUESTIONS).format(term=term_ko, particle=particle)
                epistemic_rows.append(
                    {
                        "id": f"omn_1t_ko_{index}",
                        "lang": "ko",
                        "family": "1t_unknown_word",
                        "text": f"<obs>{mutated_ko}<speech>이 문장이 무슨 상황인지 정확히 설명해 주세요.<answer><abstain><speech>{question}<EOS>",
                        "mask_entities": [term_ko] + entities_ko,
                    }
                )

        if index % 5 == 2 and entities_en:
            replaced = _replace_english_entity(en, entities_en, en_terms, rng)
            if replaced is not None:
                mutated_en, term_en = replaced
                question = rng.choice(EN_UNKNOWN_QUESTIONS).format(term=term_en)
                epistemic_rows.append(
                    {
                        "id": f"omn_1t_en_{index}",
                        "lang": "en",
                        "family": "1t_unknown_word",
                        "text": f"<obs>{mutated_en}<speech>Explain exactly what this situation means.<answer><abstain><speech>{question}<EOS>",
                        "mask_entities": [term_en] + entities_en,
                    }
                )

    return epistemic_rows, ambient_rows


def _split_disjoint_records(
    records: list[dict[str, Any]],
    eval_fraction: float = 0.05,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    target_eval = max(200, int(len(records) * eval_fraction))
    eval_records: list[dict[str, Any]] = []
    eval_ko: set[str] = set()
    eval_en: set[str] = set()
    train_records: list[dict[str, Any]] = []

    for record in records:
        ko_key = _format_korean_sentence(str(record["ko"]))
        en_key = _format_english_sentence(str(record["en"]))
        if len(eval_records) < target_eval and ko_key not in eval_ko and en_key not in eval_en:
            eval_records.append(record)
            eval_ko.add(ko_key)
            eval_en.add(en_key)
        elif ko_key not in eval_ko and en_key not in eval_en:
            train_records.append(record)
    return train_records, eval_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Build HIRPA training corpora from OmnletEngine parallel export.")
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    raw_records = [
        json.loads(line)
        for line in args.input_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    clean_records = [record for record in raw_records if _is_clean_record(record)]
    rng.shuffle(clean_records)
    train_records, eval_records = _split_disjoint_records(clean_records)

    train_epistemic, train_ambient = _build_rows_from_parallel(train_records, rng, split="train")
    eval_epistemic, eval_ambient = _build_rows_from_parallel(eval_records, rng, split="eval")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (
        ("omnlet_epistemic_train.jsonl", train_epistemic),
        ("omnlet_epistemic_eval.jsonl", eval_epistemic),
        ("omnlet_ambient_train.jsonl", train_ambient),
        ("omnlet_ambient_eval.jsonl", eval_ambient),
    ):
        (args.output_dir / filename).write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
            encoding="utf-8",
        )

    ko_phrases = sorted(
        {
            _format_korean_sentence(str(record["ko"]))
            for record in train_records
            if 6 <= len(str(record["ko"]).strip()) <= 28
        }
    )[:4000]
    en_phrases = sorted(
        {
            _format_english_sentence(str(record["en"]))
            for record in train_records
            if 8 <= len(str(record["en"]).strip()) <= 36
        }
    )[:4000]
    (args.output_dir / "omnlet_visual_phrases.json").write_text(
        json.dumps({"ko": ko_phrases, "en": en_phrases}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "raw_records": len(raw_records),
        "clean_records": len(clean_records),
        "train_records": len(train_records),
        "eval_records": len(eval_records),
        "train_epistemic": len(train_epistemic),
        "eval_epistemic": len(eval_epistemic),
        "train_ambient": len(train_ambient),
        "eval_ambient": len(eval_ambient),
        "epistemic_families": dict(Counter(row["family"] for row in train_epistemic)),
        "kind_distribution": dict(Counter(row["kind"] for row in clean_records)),
        "visual_phrases_ko": len(ko_phrases),
        "visual_phrases_en": len(en_phrases),
        "train_total_mb": round(
            sum(len(row["text"].encode("utf-8")) for row in (train_epistemic + train_ambient)) / (1024 * 1024),
            2,
        ),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
