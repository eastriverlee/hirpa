"""Korean slot-filling with particle (조사) agreement rules.

Korean postpositions change form based on whether the preceding
syllable has a 받침 (final consonant, jongseong):

| Marker            | With 받침 | Without 받침 |
|-------------------|-----------|--------------|
| Subject (주격)    | 이        | 가           |
| Object (목적격)   | 을        | 를           |
| Topic (보조사)    | 은        | 는           |

This agreement is **deterministic** — it depends only on the final
syllable of the preceding noun. Hangul's decompose primitive gives
us `has_batchim`; the particle selectors layer directly on top.

BPE-based models often tokenize `민수가` and `책은` into different
fragments from the bare noun, blurring this structural regularity.
A char-level model processing Hangul syllables individually can
learn the rule exactly — it's a natural demonstration of the
architecture's advantage.

Scope: three particle selectors + a tiny Korean noun/verb bank +
a few SOV sentence templates. Honorifics, tense, topic-nuance
("은/는" as contrast) are out of scope for this initial cut.
"""

from std.random import random_si64

from src.data.hangul import (
    has_batchim,
    hangul_syllable_codepoints,
)


def _last_hangul_syllable_has_batchim(noun: String) raises -> Bool:
    var syllables = hangul_syllable_codepoints(noun)
    if len(syllables) == 0:
        raise Error("_last_hangul_syllable_has_batchim: no Hangul syllables")
    var last_syllable_codepoint = syllables[len(syllables) - 1]
    return has_batchim(last_syllable_codepoint)


def select_subject_particle(noun: String) raises -> String:
    if _last_hangul_syllable_has_batchim(noun):
        return String("이")
    return String("가")


def select_object_particle(noun: String) raises -> String:
    if _last_hangul_syllable_has_batchim(noun):
        return String("을")
    return String("를")


def select_topic_particle(noun: String) raises -> String:
    if _last_hangul_syllable_has_batchim(noun):
        return String("은")
    return String("는")


def default_korean_noun_bank() -> List[String]:
    var bank = List[String]()
    bank.append(String("고양이"))   # no batchim
    bank.append(String("강아지"))   # no batchim
    bank.append(String("친구"))     # no batchim
    bank.append(String("나비"))     # no batchim
    bank.append(String("사자"))     # no batchim
    bank.append(String("바다"))     # no batchim
    bank.append(String("나무"))     # no batchim
    bank.append(String("의자"))     # no batchim
    bank.append(String("사람"))     # batchim ㅁ
    bank.append(String("집"))       # batchim ㅂ
    bank.append(String("밥"))       # batchim ㅂ
    bank.append(String("물"))       # batchim ㄹ
    bank.append(String("책"))       # batchim ㄱ
    bank.append(String("공원"))     # batchim ㄴ
    bank.append(String("학생"))     # batchim ㅇ
    bank.append(String("산"))       # batchim ㄴ
    bank.append(String("꽃"))       # batchim ㅊ
    bank.append(String("별"))       # batchim ㄹ
    return bank^


def default_korean_verb_bank() -> List[String]:
    var bank = List[String]()
    bank.append(String("먹는다"))
    bank.append(String("마신다"))
    bank.append(String("본다"))
    bank.append(String("한다"))
    bank.append(String("간다"))
    bank.append(String("온다"))
    bank.append(String("잔다"))
    bank.append(String("읽는다"))
    bank.append(String("듣는다"))
    bank.append(String("부른다"))
    return bank^


def _pick_random_entry(bank: List[String]) raises -> String:
    var last_index = len(bank) - 1
    var picked_index = Int(random_si64(0, Int64(last_index)))
    return String(bank[picked_index])


def generate_korean_topic_sentence(
    noun_bank: List[String],
    verb_bank: List[String],
) raises -> String:
    var subject = _pick_random_entry(noun_bank)
    var verb = _pick_random_entry(verb_bank)
    var topic_particle = select_topic_particle(subject)
    return subject + topic_particle + String(" ") + verb


def generate_korean_transitive_sentence(
    noun_bank: List[String],
    verb_bank: List[String],
) raises -> String:
    var subject = _pick_random_entry(noun_bank)
    var obj = _pick_random_entry(noun_bank)
    var verb = _pick_random_entry(verb_bank)
    var subject_particle = select_subject_particle(subject)
    var object_particle = select_object_particle(obj)
    return (
        subject + subject_particle + String(" ")
        + obj + object_particle + String(" ")
        + verb
    )
