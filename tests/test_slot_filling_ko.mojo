"""Mojo TestSuite for Korean particle-aware slot filling (M4c)."""

from std.random import seed
from std.testing import TestSuite, assert_true

from src.data.slot_filling_ko import (
    default_korean_noun_bank,
    default_korean_verb_bank,
    generate_korean_topic_sentence,
    generate_korean_transitive_sentence,
    select_object_particle,
    select_subject_particle,
    select_topic_particle,
)


def test_subject_particle_with_batchim() raises:
    # 사람 ends in 람 (ㅁ batchim) → 이
    assert_true(select_subject_particle(String("사람")) == String("이"))
    # 책 ends in 책 (ㄱ batchim) → 이
    assert_true(select_subject_particle(String("책")) == String("이"))
    # 학생 ends in 생 (ㅇ batchim) → 이
    assert_true(select_subject_particle(String("학생")) == String("이"))


def test_subject_particle_without_batchim() raises:
    # 고양이 ends in 이 (no batchim) → 가
    assert_true(select_subject_particle(String("고양이")) == String("가"))
    # 나비 ends in 비 (no batchim) → 가
    assert_true(select_subject_particle(String("나비")) == String("가"))


def test_object_particle_respects_batchim_rule() raises:
    assert_true(select_object_particle(String("밥")) == String("을"))      # batchim
    assert_true(select_object_particle(String("사과")) == String("를"))    # no batchim
    assert_true(select_object_particle(String("물")) == String("을"))      # batchim
    assert_true(select_object_particle(String("바다")) == String("를"))    # no batchim


def test_topic_particle_respects_batchim_rule() raises:
    assert_true(select_topic_particle(String("책")) == String("은"))
    assert_true(select_topic_particle(String("고양이")) == String("는"))
    assert_true(select_topic_particle(String("집")) == String("은"))
    assert_true(select_topic_particle(String("의자")) == String("는"))


def test_generated_topic_sentence_is_nonempty() raises:
    seed(0)
    var noun_bank = default_korean_noun_bank()
    var verb_bank = default_korean_verb_bank()
    for _ in range(16):
        var sentence = generate_korean_topic_sentence(noun_bank, verb_bank)
        assert_true(len(sentence.as_bytes()) > 0)


def test_generated_transitive_sentence_has_space_separators() raises:
    seed(1)
    var noun_bank = default_korean_noun_bank()
    var verb_bank = default_korean_verb_bank()
    for _ in range(16):
        var sentence = generate_korean_transitive_sentence(noun_bank, verb_bank)
        var bytes = sentence.as_bytes()
        var space_count = 0
        for byte_index in range(len(bytes)):
            if bytes[byte_index] == UInt8(ord(" ")):
                space_count += 1
        # S+particle OBJ+particle V → exactly 2 spaces between 3 parts
        assert_true(space_count == 2)


def test_particle_selection_without_hangul_raises() raises:
    var raised = False
    try:
        var _particle = select_subject_particle(String("hello"))
    except Error:
        raised = True
    assert_true(raised)


def test_default_banks_have_entries() raises:
    var noun_bank = default_korean_noun_bank()
    var verb_bank = default_korean_verb_bank()
    assert_true(len(noun_bank) >= 8)
    assert_true(len(verb_bank) >= 5)


def test_noun_bank_covers_both_batchim_classes() raises:
    var noun_bank = default_korean_noun_bank()
    var saw_batchim = False
    var saw_no_batchim = False
    for noun_index in range(len(noun_bank)):
        var noun = String(noun_bank[noun_index])
        var subject_particle = select_subject_particle(noun)
        if subject_particle == String("이"):
            saw_batchim = True
        else:
            saw_no_batchim = True
    assert_true(saw_batchim)
    assert_true(saw_no_batchim)


def main() raises:
    var suite = TestSuite()
    suite.test[test_subject_particle_with_batchim]()
    suite.test[test_subject_particle_without_batchim]()
    suite.test[test_object_particle_respects_batchim_rule]()
    suite.test[test_topic_particle_respects_batchim_rule]()
    suite.test[test_generated_topic_sentence_is_nonempty]()
    suite.test[test_generated_transitive_sentence_has_space_separators]()
    suite.test[test_particle_selection_without_hangul_raises]()
    suite.test[test_default_banks_have_entries]()
    suite.test[test_noun_bank_covers_both_batchim_classes]()
    suite^.run()
