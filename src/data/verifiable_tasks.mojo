"""Level 1.5 verifiable-task generators (Category A: deterministic char manipulation).

Each generator produces a `(question, answer)` pair where the answer is
computed by the same primitive the question describes — generation and
verification share the same code path. That makes these tasks infinitely
scalable with zero annotation and a trivially correct ground truth.

M4b initial scope: ASCII-only English tasks covering character count,
string length, repetition, reversal, and 1-indexed position query. The
Korean jamo-level, CJK stroke-count, and Devanagari matra tasks from
`ideas/data-verifiable-tasks.md` §A.2–A.5 are deferred until the
tokenizer's corpus-scan flow lands so we can draw from a multilingual
word bank.

Callers seed `std.random` before generating if they want reproducibility —
RNG state is global.
"""

from std.random import random_si64

from src.data.hangul import (
    ChoseongCount,
    choseong_compatibility_codepoint,
    count_hangul_syllables,
    decompose_hangul_syllable,
    hangul_syllable_codepoints,
    has_batchim,
    jongseong_compatibility_codepoint,
    jungseong_compatibility_codepoint,
)
from src.data.kana import (
    add_dakuten_codepoint,
    add_handakuten_codepoint,
    can_take_dakuten,
    can_take_handakuten,
    convert_hiragana_to_katakana,
    convert_katakana_to_hiragana,
    count_japanese_morae,
)
from src.data.tokenizer import _decode_utf8_codepoint
from src.data.cyrillic import (
    convert_cyrillic_to_lowercase,
    convert_cyrillic_to_uppercase,
    count_russian_vowels,
)
from src.data.latin_diacritics import (
    count_diacritics,
    strip_diacritics,
)
from src.data.cjk import (
    count_cjk_ideographs,
)
from src.data.curated_haiku import (
    CuratedHaiku,
    default_public_domain_haiku_bank,
)
from src.data.cjk_readings import (
    CjkReading,
    CjkReadingsTable,
    default_cjk_readings_table,
)
from src.data.slot_filling_ko import (
    default_korean_noun_bank,
    select_object_particle,
    select_subject_particle,
    select_topic_particle,
)
from src.data.slot_filling_fr import (
    default_french_noun_bank,
    default_french_short_word_bank,
    elide_short_word,
)
from src.data.arabic import (
    prepend_definite_article,
    starts_with_arabic_sun_letter,
    strip_arabic_harakat,
)
from src.data.arithmetic import (
    add,
    compare,
    count_digits,
    divide_quotient,
    divide_remainder,
    factorial,
    is_even,
    is_prime,
    max_digit,
    min_digit,
    multiply,
    reverse_digits_string,
    sorted_digits_ascending_string,
    subtract,
    sum_of_digits,
)
from src.data.number_words import (
    number_to_word,
    word_to_number,
)
from src.data.cipher import (
    are_brackets_balanced,
    caesar_shift,
    dedup_consecutive,
    is_anagram,
    most_common_character,
    rot13,
)
from src.data.prompt_variants import (
    addition_variants,
    fill_binary_variant,
    multiplication_variants,
    pick_random_variant,
    subtraction_variants,
)
from src.data.formatting import (
    IsoDate,
    day_of_week_iso,
    days_between_dates,
    days_in_month,
    format_iso_date,
    format_localized_date,
    is_leap_year,
    pad_number_with_zeros,
)
from src.data.devanagari import (
    attach_matra_to_consonant,
    count_devanagari_letters,
)


struct VerifiableExample(Copyable, Movable):
    var question: String
    var answer: String

    def __init__(out self, question: String, answer: String):
        self.question = question
        self.answer = answer


def default_ascii_word_bank() -> List[String]:
    var bank = List[String]()
    bank.append(String("apple"))
    bank.append(String("banana"))
    bank.append(String("strawberry"))
    bank.append(String("orange"))
    bank.append(String("grape"))
    bank.append(String("mango"))
    bank.append(String("pineapple"))
    bank.append(String("peach"))
    bank.append(String("melon"))
    bank.append(String("cherry"))
    bank.append(String("lemon"))
    bank.append(String("coconut"))
    bank.append(String("hello"))
    bank.append(String("world"))
    bank.append(String("ocean"))
    bank.append(String("mountain"))
    bank.append(String("river"))
    bank.append(String("forest"))
    bank.append(String("garden"))
    bank.append(String("window"))
    return bank^


def count_ascii_character(text: String, target: String) -> Int:
    var text_bytes = text.as_bytes()
    var target_bytes = target.as_bytes()
    if len(target_bytes) != 1:
        return 0
    var needle = target_bytes[0]
    var count = 0
    for index in range(len(text_bytes)):
        if text_bytes[index] == needle:
            count += 1
    return count


def reverse_ascii(text: String) -> String:
    var reversed = String("")
    var bytes = text.as_bytes()
    for reverse_index in range(len(bytes) - 1, -1, -1):
        reversed += chr(Int(bytes[reverse_index]))
    return reversed


def repeat_ascii(text: String, times: Int) -> String:
    var result = String("")
    for _ in range(times):
        result += text
    return result


def ascii_character_at(text: String, position_one_indexed: Int) -> String:
    var bytes = text.as_bytes()
    if position_one_indexed < 1 or position_one_indexed > len(bytes):
        return String("")
    return String(chr(Int(bytes[position_one_indexed - 1])))


def _pick_random_word(word_bank: List[String]) raises -> String:
    var last_index = len(word_bank) - 1
    var picked_index = Int(random_si64(0, Int64(last_index)))
    return String(word_bank[picked_index])


def _pick_random_lowercase_letter() raises -> String:
    var offset = Int(random_si64(0, 25))
    return String(chr(ord("a") + offset))


def _phrase_char_count_question(word: String, letter: String) raises -> String:
    var kind = Int(random_si64(0, 2))
    if kind == 0:
        return (
            String("How many '") + letter + String("' in '") + word
            + String("'? Answer with a number only.")
        )
    if kind == 1:
        return (
            String("Count the letter '") + letter + String("' in '") + word
            + String("'. Answer with a number only.")
        )
    return (
        String("How many times does '") + letter + String("' appear in '")
        + word + String("'?")
    )


def generate_char_count_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var letter = _pick_random_lowercase_letter()
    var count = count_ascii_character(word, letter)
    var question = _phrase_char_count_question(word, letter)
    return VerifiableExample(question, String(count))


def generate_random_ascii_string(
    min_length: Int, max_length: Int
) raises -> String:
    var length = Int(random_si64(Int64(min_length), Int64(max_length)))
    var result = String("")
    for _ in range(length):
        var letter_offset = Int(random_si64(0, 25))
        result += chr(ord("a") + letter_offset)
    return result


def perturb_ascii_string(
    text: String, perturbation_count: Int
) raises -> String:
    var bytes = text.as_bytes()
    var length = len(bytes)
    if length == 0 or perturbation_count <= 0:
        return String(text)
    var characters = List[Int]()
    for index in range(length):
        characters.append(Int(bytes[index]))
    for _ in range(perturbation_count):
        var position = Int(random_si64(0, Int64(length - 1)))
        var new_letter_offset = Int(random_si64(0, 25))
        characters[position] = ord("a") + new_letter_offset
    var result = String("")
    for index in range(len(characters)):
        result += chr(characters[index])
    return result


def generate_nonsense_char_count_example() raises -> VerifiableExample:
    """Count occurrences of a letter in a random gibberish string.

    No dictionary: the string is a uniformly sampled run of lowercase
    letters, so the model can't rely on memorized word-level patterns."""
    var word = generate_random_ascii_string(5, 12)
    var letter = _pick_random_lowercase_letter()
    var count = count_ascii_character(word, letter)
    var question = _phrase_char_count_question(word, letter)
    return VerifiableExample(question, String(count))


def generate_perturbed_char_count_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    """Count occurrences in a real word with 1–2 random letter swaps.

    Forces the model to look at the actual characters rather than
    matching the familiar word shape (e.g. strawberry → strawperry)."""
    var original = _pick_random_word(word_bank)
    var perturbation_count = Int(random_si64(1, 2))
    var perturbed = perturb_ascii_string(original, perturbation_count)
    var letter = _pick_random_lowercase_letter()
    var count = count_ascii_character(perturbed, letter)
    var question = _phrase_char_count_question(perturbed, letter)
    return VerifiableExample(question, String(count))


def _phrase_length_question(word: String) raises -> String:
    var kind = Int(random_si64(0, 2))
    if kind == 0:
        return (
            String("How many characters are in '") + word
            + String("'? Answer with a number only.")
        )
    if kind == 1:
        return String("What is the length of '") + word + String("'?")
    return String("Count the characters in '") + word + String("'.")


def generate_length_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var length = len(word.as_bytes())
    var question = _phrase_length_question(word)
    return VerifiableExample(question, String(length))


def _phrase_repeat_question(word: String, times: Int) raises -> String:
    var kind = Int(random_si64(0, 2))
    var times_text = String(times)
    if kind == 0:
        return (
            String("Repeat '") + word + String("' ") + times_text
            + String(" times with no separator.")
        )
    if kind == 1:
        return (
            String("Write '") + word + String("' repeated ") + times_text
            + String(" times.")
        )
    return (
        String("Concatenate '") + word + String("' with itself ") + times_text
        + String(" times.")
    )


def generate_repeat_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var times = Int(random_si64(2, 4))
    var repeated = repeat_ascii(word, times)
    var question = _phrase_repeat_question(word, times)
    return VerifiableExample(question, repeated)


def _phrase_reverse_question(word: String) raises -> String:
    var kind = Int(random_si64(0, 2))
    if kind == 0:
        return String("Reverse '") + word + String("' character by character.")
    if kind == 1:
        return String("Write '") + word + String("' backwards.")
    return String("What is '") + word + String("' reversed?")


def generate_reverse_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var reversed_word = reverse_ascii(word)
    var question = _phrase_reverse_question(word)
    return VerifiableExample(question, reversed_word)


def _phrase_position_question(word: String, position: Int) raises -> String:
    var kind = Int(random_si64(0, 2))
    var position_text = String(position)
    if kind == 0:
        return (
            String("What is the character at position ") + position_text
            + String(" (1-indexed) of '") + word + String("'?")
        )
    if kind == 1:
        return (
            String("Which character is at the ") + position_text
            + String("th position of '") + word + String("'? (1-indexed)")
        )
    return (
        String("Read the ") + position_text
        + String("th letter of '") + word + String("'.")
    )


def generate_position_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var last_position = len(word.as_bytes())
    var position = Int(random_si64(1, Int64(last_position)))
    var character = ascii_character_at(word, position)
    var question = _phrase_position_question(word, position)
    return VerifiableExample(question, character)


def count_ascii_substring(text: String, substring: String) -> Int:
    var text_bytes = text.as_bytes()
    var substring_bytes = substring.as_bytes()
    var text_length = len(text_bytes)
    var substring_length = len(substring_bytes)
    if substring_length == 0 or substring_length > text_length:
        return 0
    var count = 0
    var start_index = 0
    while start_index <= text_length - substring_length:
        var matches = True
        for offset in range(substring_length):
            if text_bytes[start_index + offset] != substring_bytes[offset]:
                matches = False
                break
        if matches:
            count += 1
        start_index += 1
    return count


def replace_ascii_character(text: String, original: String, replacement: String) -> String:
    var text_bytes = text.as_bytes()
    var original_bytes = original.as_bytes()
    var replacement_bytes = replacement.as_bytes()
    if len(original_bytes) != 1 or len(replacement_bytes) != 1:
        return String(text)
    var target = original_bytes[0]
    var substitute = Int(replacement_bytes[0])
    var result = String("")
    for index in range(len(text_bytes)):
        if text_bytes[index] == target:
            result += chr(substitute)
        else:
            result += chr(Int(text_bytes[index]))
    return result


def count_unique_ascii_characters(text: String) -> Int:
    var text_bytes = text.as_bytes()
    var seen = List[Bool]()
    for _ in range(256):
        seen.append(False)
    var unique_count = 0
    for index in range(len(text_bytes)):
        var byte_value = Int(text_bytes[index])
        if not seen[byte_value]:
            seen[byte_value] = True
            unique_count += 1
    return unique_count


def is_ascii_palindrome(text: String) -> Bool:
    var text_bytes = text.as_bytes()
    var length = len(text_bytes)
    for offset in range(length // 2):
        if text_bytes[offset] != text_bytes[length - 1 - offset]:
            return False
    return True


def sort_ascii_characters(text: String) -> String:
    var bytes = text.as_bytes()
    var byte_values = List[Int]()
    for index in range(len(bytes)):
        byte_values.append(Int(bytes[index]))
    # insertion sort — small strings, simple and stable
    for i in range(1, len(byte_values)):
        var current = byte_values[i]
        var j = i - 1
        while j >= 0 and byte_values[j] > current:
            byte_values[j + 1] = byte_values[j]
            j -= 1
        byte_values[j + 1] = current
    var result = String("")
    for index in range(len(byte_values)):
        result += chr(byte_values[index])
    return result


def first_occurrence_position(text: String, target: String) -> Int:
    var text_bytes = text.as_bytes()
    var target_bytes = target.as_bytes()
    if len(target_bytes) != 1:
        return 0
    var needle = target_bytes[0]
    for index in range(len(text_bytes)):
        if text_bytes[index] == needle:
            return index + 1
    return 0


def to_ascii_uppercase(text: String) -> String:
    var bytes = text.as_bytes()
    var result = String("")
    for index in range(len(bytes)):
        var byte_value = Int(bytes[index])
        if byte_value >= Int(ord("a")) and byte_value <= Int(ord("z")):
            result += chr(byte_value - 32)
        else:
            result += chr(byte_value)
    return result


def to_ascii_lowercase(text: String) -> String:
    var bytes = text.as_bytes()
    var result = String("")
    for index in range(len(bytes)):
        var byte_value = Int(bytes[index])
        if byte_value >= Int(ord("A")) and byte_value <= Int(ord("Z")):
            result += chr(byte_value + 32)
        else:
            result += chr(byte_value)
    return result


def is_ascii_isogram(text: String) -> Bool:
    var bytes = text.as_bytes()
    var seen = List[Bool]()
    for _ in range(256):
        seen.append(False)
    for index in range(len(bytes)):
        var byte_value = Int(bytes[index])
        if seen[byte_value]:
            return False
        seen[byte_value] = True
    return True


def contains_ascii_substring(text: String, substring: String) -> Bool:
    return count_ascii_substring(text, substring) > 0


def avoids_ascii_character(text: String, target: String) -> Bool:
    return count_ascii_character(text, target) == 0


def starts_with_ascii(text: String, prefix: String) -> Bool:
    var text_bytes = text.as_bytes()
    var prefix_bytes = prefix.as_bytes()
    if len(prefix_bytes) > len(text_bytes):
        return False
    for byte_index in range(len(prefix_bytes)):
        if text_bytes[byte_index] != prefix_bytes[byte_index]:
            return False
    return True


def ends_with_ascii(text: String, suffix: String) -> Bool:
    var text_bytes = text.as_bytes()
    var suffix_bytes = suffix.as_bytes()
    if len(suffix_bytes) > len(text_bytes):
        return False
    var text_start = len(text_bytes) - len(suffix_bytes)
    for byte_index in range(len(suffix_bytes)):
        if text_bytes[text_start + byte_index] != suffix_bytes[byte_index]:
            return False
    return True


def is_ascii_pangram(text: String) -> Bool:
    var bytes = text.as_bytes()
    var seen_letters = List[Bool]()
    for _ in range(26):
        seen_letters.append(False)
    for index in range(len(bytes)):
        var byte_value = Int(bytes[index])
        var lowercase_value = byte_value
        if byte_value >= Int(ord("A")) and byte_value <= Int(ord("Z")):
            lowercase_value = byte_value + 32
        if lowercase_value >= Int(ord("a")) and lowercase_value <= Int(ord("z")):
            seen_letters[lowercase_value - Int(ord("a"))] = True
    for letter_index in range(26):
        if not seen_letters[letter_index]:
            return False
    return True


def _pick_character_from_word(word: String) raises -> String:
    var word_bytes = word.as_bytes()
    var position = Int(random_si64(0, Int64(len(word_bytes) - 1)))
    return String(chr(Int(word_bytes[position])))


def _pick_distinct_lowercase_letter(avoided: String) raises -> String:
    var avoided_bytes = avoided.as_bytes()
    var avoided_value = Int(avoided_bytes[0]) if len(avoided_bytes) == 1 else -1
    while True:
        var candidate = _pick_random_lowercase_letter()
        var candidate_bytes = candidate.as_bytes()
        if Int(candidate_bytes[0]) != avoided_value:
            return candidate


def generate_substring_count_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var first_character = _pick_character_from_word(word)
    var second_character = _pick_random_lowercase_letter()
    var substring = first_character + second_character
    var occurrence_count = count_ascii_substring(word, substring)
    var question = (
        String("How many times does the substring '") + substring
        + String("' appear in '") + word
        + String("'? Answer with a number only.")
    )
    return VerifiableExample(question, String(occurrence_count))


def generate_replace_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var original = _pick_character_from_word(word)
    var replacement = _pick_distinct_lowercase_letter(original)
    var replaced = replace_ascii_character(word, original, replacement)
    var question = (
        String("In '") + word
        + String("', replace every '") + original
        + String("' with '") + replacement
        + String("'. Answer with the resulting word only.")
    )
    return VerifiableExample(question, replaced)


def generate_unique_characters_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var unique_count = count_unique_ascii_characters(word)
    var question = (
        String("How many distinct characters are in '") + word
        + String("'? Answer with a number only.")
    )
    return VerifiableExample(question, String(unique_count))


def default_korean_word_bank() -> List[String]:
    var bank = List[String]()
    bank.append(String("안녕"))
    bank.append(String("사과"))
    bank.append(String("학교"))
    bank.append(String("바다"))
    bank.append(String("나무"))
    bank.append(String("하늘"))
    bank.append(String("구름"))
    bank.append(String("강아지"))
    bank.append(String("사랑"))
    bank.append(String("행복"))
    bank.append(String("친구"))
    bank.append(String("한국"))
    bank.append(String("서울"))
    bank.append(String("음악"))
    bank.append(String("책상"))
    return bank^


def generate_has_batchim_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var syllables = hangul_syllable_codepoints(word)
    if len(syllables) == 0:
        raise Error("generate_has_batchim_example: word has no Hangul syllables")
    var syllable_index = Int(random_si64(0, Int64(len(syllables) - 1)))
    var selected_codepoint = syllables[syllable_index]
    var selected_syllable = String(chr(selected_codepoint))
    var answer = String("yes") if has_batchim(selected_codepoint) else String("no")
    var question = (
        String("'") + selected_syllable
        + String("'에 받침이 있나요? 'yes' 또는 'no'로 답하세요.")
    )
    return VerifiableExample(question, answer)


def generate_choseong_extraction_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var syllables = hangul_syllable_codepoints(word)
    if len(syllables) == 0:
        raise Error("generate_choseong_extraction_example: word has no Hangul syllables")
    var answer = String("")
    for syllable_index in range(len(syllables)):
        var indices = decompose_hangul_syllable(syllables[syllable_index])
        var choseong_cp = choseong_compatibility_codepoint(indices.choseong_index)
        answer += chr(choseong_cp)
    var question = (
        String("'") + word + String("'의 초성만 추출하세요.")
    )
    return VerifiableExample(question, answer)


def generate_jungseong_extraction_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var syllables = hangul_syllable_codepoints(word)
    if len(syllables) == 0:
        raise Error("generate_jungseong_extraction_example: word has no Hangul syllables")
    var answer = String("")
    for syllable_index in range(len(syllables)):
        var indices = decompose_hangul_syllable(syllables[syllable_index])
        var jungseong_cp = jungseong_compatibility_codepoint(indices.jungseong_index)
        answer += chr(jungseong_cp)
    var question = (
        String("'") + word + String("'의 중성(모음)만 추출하세요.")
    )
    return VerifiableExample(question, answer)


def count_jamo_in_word(word: String, target_jamo_codepoint: Int) raises -> Int:
    var syllables = hangul_syllable_codepoints(word)
    var count = 0
    for syllable_index in range(len(syllables)):
        var indices = decompose_hangul_syllable(syllables[syllable_index])
        var choseong_cp = choseong_compatibility_codepoint(indices.choseong_index)
        var jungseong_cp = jungseong_compatibility_codepoint(indices.jungseong_index)
        if choseong_cp == target_jamo_codepoint:
            count += 1
        if jungseong_cp == target_jamo_codepoint:
            count += 1
        if indices.jongseong_index != 0:
            var jongseong_cp = jongseong_compatibility_codepoint(indices.jongseong_index)
            if jongseong_cp == target_jamo_codepoint:
                count += 1
    return count


comptime KoreanParticleKindSubject = 0
comptime KoreanParticleKindObject = 1
comptime KoreanParticleKindTopic = 2
comptime KoreanParticleKindCount = 3


def generate_korean_particle_example(
    noun_bank: List[String],
) raises -> VerifiableExample:
    var noun = _pick_random_word(noun_bank)
    var particle_kind = Int(random_si64(0, Int64(KoreanParticleKindCount - 1)))
    if particle_kind == KoreanParticleKindSubject:
        var particle = select_subject_particle(noun)
        var question = (
            String("'") + noun
            + String("' 다음에 올 올바른 주격조사는? (이/가)")
        )
        return VerifiableExample(question, particle)
    if particle_kind == KoreanParticleKindObject:
        var particle = select_object_particle(noun)
        var question = (
            String("'") + noun
            + String("' 다음에 올 올바른 목적격조사는? (을/를)")
        )
        return VerifiableExample(question, particle)
    var particle = select_topic_particle(noun)
    var question = (
        String("'") + noun
        + String("' 다음에 올 올바른 보조사는? (은/는)")
    )
    return VerifiableExample(question, particle)


def generate_jamo_count_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var choseong_pool_index = Int(random_si64(0, Int64(ChoseongCount - 1)))
    var target_jamo_cp = choseong_compatibility_codepoint(choseong_pool_index)
    var target_jamo = String(chr(target_jamo_cp))
    var occurrence_count = count_jamo_in_word(word, target_jamo_cp)
    var question = (
        String("'") + word + String("'에 '") + target_jamo
        + String("' 자모는 몇 개 나오나요? 숫자만 답하세요.")
    )
    return VerifiableExample(question, String(occurrence_count))


def _phrase_palindrome_question(subject: String) raises -> String:
    var kind = Int(random_si64(0, 2))
    if kind == 0:
        return (
            String("Is '") + subject
            + String("' a palindrome? Answer with 'yes' or 'no'.")
        )
    if kind == 1:
        return (
            String("Does '") + subject
            + String("' read the same forwards and backwards? 'yes' or 'no'.")
        )
    return (
        String("Check if '") + subject
        + String("' is a palindrome. Answer 'yes' or 'no'.")
    )


def generate_palindrome_check_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var test_against = _pick_random_lowercase_letter()
    var coin = Int(random_si64(0, 1))
    var subject = reverse_ascii(word) + test_against + word if coin == 1 else word
    var answer = String("yes") if is_ascii_palindrome(subject) else String("no")
    var question = _phrase_palindrome_question(subject)
    return VerifiableExample(question, answer)


def split_text_lines(text: String) raises -> List[String]:
    var lines = List[String]()
    var current_line = String("")
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        if decoded.codepoint == Int(ord("\n")):
            lines.append(current_line)
            current_line = String("")
        else:
            current_line += chr(decoded.codepoint)
        offset += decoded.byte_length
    lines.append(current_line)
    return lines^


def first_codepoint_of_text(text: String) raises -> Int:
    var bytes = text.as_bytes()
    if len(bytes) == 0:
        return -1
    var decoded = _decode_utf8_codepoint(text, 0)
    return decoded.codepoint


def _join_with_newlines(var pieces: List[String]) -> String:
    var result = String("")
    for piece_index in range(len(pieces)):
        if piece_index > 0:
            result += chr(Int(ord("\n")))
        result += pieces[piece_index]
    return result


def default_pangram_sentence_bank() -> List[String]:
    var bank = List[String]()
    bank.append(String("The quick brown fox jumps over the lazy dog"))
    bank.append(String("Pack my box with five dozen liquor jugs"))
    bank.append(String("How vexingly quick daft zebras jump"))
    bank.append(String("Sphinx of black quartz judge my vow"))
    bank.append(String("Amazingly few discotheques provide jukeboxes"))
    bank.append(String("Apple pie is delicious and sweet"))
    bank.append(String("The cat sat on the mat"))
    bank.append(String("Red roses bloom in spring gardens"))
    bank.append(String("Tests are useful tools for engineers"))
    bank.append(String("Monkeys climb trees in tropical forests"))
    return bank^


def generate_sort_characters_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var sorted_word = sort_ascii_characters(word)
    var question = (
        String("Sort the characters of '") + word
        + String("' in ASCII order. Answer with the sorted string only.")
    )
    return VerifiableExample(question, sorted_word)


def generate_first_occurrence_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var target_letter = _pick_character_from_word(word)
    var position = first_occurrence_position(word, target_letter)
    var question = (
        String("At what 1-indexed position does '") + target_letter
        + String("' first appear in '") + word
        + String("'? Answer with a number only.")
    )
    return VerifiableExample(question, String(position))


def generate_to_uppercase_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var uppercase_word = to_ascii_uppercase(word)
    var question = (
        String("Convert '") + word
        + String("' to uppercase. Answer with the uppercase form only.")
    )
    return VerifiableExample(question, uppercase_word)


def generate_to_lowercase_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var uppercase_word = to_ascii_uppercase(word)
    var lowercase_word = to_ascii_lowercase(uppercase_word)
    var question = (
        String("Convert '") + uppercase_word
        + String("' to lowercase. Answer with the lowercase form only.")
    )
    return VerifiableExample(question, lowercase_word)


def generate_is_isogram_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var answer = String("yes") if is_ascii_isogram(word) else String("no")
    var question = (
        String("Is '") + word
        + String("' an isogram (all characters unique)? Answer with 'yes' or 'no'.")
    )
    return VerifiableExample(question, answer)


def _pick_substring_of_length_from_word(word: String, length: Int) raises -> String:
    var bytes = word.as_bytes()
    if length >= len(bytes):
        return String(word)
    var start_index = Int(random_si64(0, Int64(len(bytes) - length)))
    var result = String("")
    for offset in range(length):
        result += chr(Int(bytes[start_index + offset]))
    return result


def _pick_random_letter_pair() raises -> String:
    var first = _pick_random_lowercase_letter()
    var second = _pick_random_lowercase_letter()
    return first + second


def generate_contains_substring_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var use_word_substring = Int(random_si64(0, 1)) == 1
    var substring = (
        _pick_substring_of_length_from_word(word, 2) if use_word_substring
        else _pick_random_letter_pair()
    )
    var answer = (
        String("yes") if contains_ascii_substring(word, substring)
        else String("no")
    )
    var question = (
        String("Does '") + word + String("' contain '") + substring
        + String("' as a substring? Answer with 'yes' or 'no'.")
    )
    return VerifiableExample(question, answer)


def generate_avoids_letter_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var letter = _pick_random_lowercase_letter()
    var answer = (
        String("yes") if avoids_ascii_character(word, letter) else String("no")
    )
    var question = (
        String("Does '") + word + String("' avoid the letter '") + letter
        + String("'? Answer with 'yes' or 'no'.")
    )
    return VerifiableExample(question, answer)


def generate_starts_with_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var use_first_letter = Int(random_si64(0, 1)) == 1
    var prefix = (
        String(chr(Int(word.as_bytes()[0]))) if use_first_letter
        else _pick_random_lowercase_letter()
    )
    var answer = (
        String("yes") if starts_with_ascii(word, prefix) else String("no")
    )
    var question = (
        String("Does '") + word + String("' start with '") + prefix
        + String("'? Answer with 'yes' or 'no'.")
    )
    return VerifiableExample(question, answer)


def generate_ends_with_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var word_bytes = word.as_bytes()
    var use_last_letter = Int(random_si64(0, 1)) == 1
    var suffix = (
        String(chr(Int(word_bytes[len(word_bytes) - 1]))) if use_last_letter
        else _pick_random_lowercase_letter()
    )
    var answer = (
        String("yes") if ends_with_ascii(word, suffix) else String("no")
    )
    var question = (
        String("Does '") + word + String("' end with '") + suffix
        + String("'? Answer with 'yes' or 'no'.")
    )
    return VerifiableExample(question, answer)


def generate_is_pangram_example(
    sentence_bank: List[String],
) raises -> VerifiableExample:
    var sentence = _pick_random_word(sentence_bank)
    var answer = String("yes") if is_ascii_pangram(sentence) else String("no")
    var question = (
        String("Is '") + sentence
        + String("' a pangram (contains every letter a-z)? Answer with 'yes' or 'no'.")
    )
    return VerifiableExample(question, answer)


comptime TaskKindCharCount = 0
comptime TaskKindLength = 1
comptime TaskKindRepeat = 2
comptime TaskKindReverse = 3
comptime TaskKindPosition = 4
comptime TaskKindSubstringCount = 5
comptime TaskKindReplace = 6
comptime TaskKindUniqueCharacters = 7
comptime TaskKindPalindromeCheck = 8
comptime TaskKindSortCharacters = 9
comptime TaskKindFirstOccurrence = 10
comptime TaskKindToUppercase = 11
comptime TaskKindToLowercase = 12
comptime TaskKindIsIsogram = 13
comptime TaskKindContainsSubstring = 14
comptime TaskKindAvoidsLetter = 15
comptime TaskKindStartsWith = 16
comptime TaskKindEndsWith = 17
comptime TaskKindNonsenseCharCount = 18
comptime TaskKindPerturbedCharCount = 19
comptime TaskKindCount = 20


comptime KoreanTaskKindHasBatchim = 0
comptime KoreanTaskKindChoseongExtraction = 1
comptime KoreanTaskKindJungseongExtraction = 2
comptime KoreanTaskKindJamoCount = 3
comptime KoreanTaskKindParticle = 4
comptime KoreanTaskKindCount = 5


comptime JapaneseTaskKindHiraganaToKatakana = 0
comptime JapaneseTaskKindKatakanaToHiragana = 1
comptime JapaneseTaskKindCount = 2


comptime RussianTaskKindVowelCount = 0
comptime RussianTaskKindToUppercase = 1
comptime RussianTaskKindToLowercase = 2
comptime RussianTaskKindCount = 3


comptime EuropeanTaskKindStripDiacritics = 0
comptime EuropeanTaskKindDiacriticCount = 1
comptime EuropeanTaskKindCount = 2


def default_chinese_word_bank() -> List[String]:
    var bank = List[String]()
    bank.append(String("你好"))
    bank.append(String("世界"))
    bank.append(String("学生"))
    bank.append(String("老师"))
    bank.append(String("朋友"))
    bank.append(String("家"))
    bank.append(String("水"))
    bank.append(String("火"))
    bank.append(String("山"))
    bank.append(String("书"))
    bank.append(String("雨"))
    bank.append(String("太阳"))
    bank.append(String("月亮"))
    bank.append(String("今天"))
    bank.append(String("明天"))
    return bank^


def default_arabic_word_bank() -> List[String]:
    var bank = List[String]()
    bank.append(String("مَرْحَبًا"))
    bank.append(String("كِتَابٌ"))
    bank.append(String("قَلَمٌ"))
    bank.append(String("جَمِيلٌ"))
    bank.append(String("شُكْرًا"))
    bank.append(String("سَلَامٌ"))
    bank.append(String("مَدْرَسَةٌ"))
    bank.append(String("طَالِبٌ"))
    bank.append(String("مُعَلِّمٌ"))
    bank.append(String("صَدِيقٌ"))
    bank.append(String("بَيْتٌ"))
    bank.append(String("شَمْسٌ"))
    return bank^


def default_hindi_word_bank() -> List[String]:
    var bank = List[String]()
    bank.append(String("नमस्ते"))
    bank.append(String("पानी"))
    bank.append(String("घर"))
    bank.append(String("किताब"))
    bank.append(String("दोस्त"))
    bank.append(String("सूरज"))
    bank.append(String("चाँद"))
    bank.append(String("फूल"))
    bank.append(String("नदी"))
    bank.append(String("बादल"))
    bank.append(String("आकाश"))
    bank.append(String("पेड़"))
    return bank^


def default_swahili_word_bank() -> List[String]:
    var bank = List[String]()
    bank.append(String("habari"))
    bank.append(String("jambo"))
    bank.append(String("rafiki"))
    bank.append(String("chakula"))
    bank.append(String("maji"))
    bank.append(String("nyumba"))
    bank.append(String("mtoto"))
    bank.append(String("kitabu"))
    bank.append(String("shule"))
    bank.append(String("kazi"))
    bank.append(String("asante"))
    bank.append(String("karibu"))
    bank.append(String("ndio"))
    bank.append(String("hapana"))
    return bank^


def generate_cjk_count_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var cjk_count = count_cjk_ideographs(word)
    var question = (
        String("How many CJK characters are in '") + word
        + String("'? Answer with a number only.")
    )
    return VerifiableExample(question, String(cjk_count))


def generate_strip_harakat_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var stripped = strip_arabic_harakat(word)
    var question = (
        String("Remove Arabic harakat (diacritics) from '") + word
        + String("'. Answer with the bare letters only.")
    )
    return VerifiableExample(question, stripped)


def generate_devanagari_letter_count_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var letter_count = count_devanagari_letters(word)
    var question = (
        String("How many Devanagari letters are in '") + word
        + String("'? Answer with a number only.")
    )
    return VerifiableExample(question, String(letter_count))


def default_hindi_consonant_bank() -> List[Int]:
    var bank = List[Int]()
    bank.append(0x0915)   # क
    bank.append(0x0917)   # ग
    bank.append(0x091A)   # च
    bank.append(0x091C)   # ज
    bank.append(0x091F)   # ट
    bank.append(0x0921)   # ड
    bank.append(0x0924)   # त
    bank.append(0x0926)   # द
    bank.append(0x0928)   # न
    bank.append(0x092A)   # प
    bank.append(0x092C)   # ब
    bank.append(0x092E)   # म
    bank.append(0x092F)   # य
    bank.append(0x0930)   # र
    bank.append(0x0932)   # ल
    bank.append(0x0935)   # व
    bank.append(0x0938)   # स
    bank.append(0x0939)   # ह
    return bank^


def default_hindi_matra_bank() -> List[Int]:
    var bank = List[Int]()
    bank.append(0x093E)   # ा (aa)
    bank.append(0x093F)   # ि (i)
    bank.append(0x0940)   # ी (ii)
    bank.append(0x0941)   # ु (u)
    bank.append(0x0942)   # ू (uu)
    bank.append(0x0947)   # े (e)
    bank.append(0x0948)   # ै (ai)
    bank.append(0x094B)   # ो (o)
    bank.append(0x094C)   # ौ (au)
    return bank^


def generate_attach_matra_example(
    consonant_bank: List[Int],
    matra_bank: List[Int],
) raises -> VerifiableExample:
    var consonant_index = Int(random_si64(0, Int64(len(consonant_bank) - 1)))
    var matra_index = Int(random_si64(0, Int64(len(matra_bank) - 1)))
    var consonant_codepoint = consonant_bank[consonant_index]
    var matra_codepoint = matra_bank[matra_index]
    var composed = attach_matra_to_consonant(consonant_codepoint, matra_codepoint)
    var question = (
        String("व्यंजन '") + String(chr(consonant_codepoint))
        + String("' और मात्रा '") + String(chr(matra_codepoint))
        + String("' को जोड़िए। केवल संयुक्त अक्षर उत्तर में दें।")
    )
    return VerifiableExample(question, composed)


def generate_arabic_sun_letter_check_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    # Strip harakat first so first-letter check doesn't trip on diacritics
    var stripped_word = strip_arabic_harakat(word)
    var answer = (
        String("yes") if starts_with_arabic_sun_letter(stripped_word)
        else String("no")
    )
    var question = (
        String("Does '") + stripped_word
        + String("' start with a sun letter (حرف شمسي)? Answer 'yes' or 'no'.")
    )
    return VerifiableExample(question, answer)


def generate_arabic_definite_article_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var stripped_word = strip_arabic_harakat(word)
    var with_article = prepend_definite_article(stripped_word)
    var question = (
        String("Prepend the Arabic definite article ال to '") + stripped_word
        + String("'. Answer with the definite form only.")
    )
    return VerifiableExample(question, with_article)


comptime LanguageCodeEnglish = "en"
comptime LanguageCodeKorean = "ko"
comptime LanguageCodeJapanese = "ja"
comptime LanguageCodeChinese = "zh"
comptime LanguageCodeSpanish = "es"
comptime LanguageCodeFrench = "fr"
comptime LanguageCodeGerman = "de"
comptime LanguageCodeRussian = "ru"
comptime LanguageCodeArabic = "ar"
comptime LanguageCodeHindi = "hi"
comptime LanguageCodeSwahili = "sw"


def supported_language_codes() -> List[String]:
    var codes = List[String]()
    codes.append(String("en"))
    codes.append(String("ko"))
    codes.append(String("ja"))
    codes.append(String("zh"))
    codes.append(String("es"))
    codes.append(String("fr"))
    codes.append(String("de"))
    codes.append(String("ru"))
    codes.append(String("ar"))
    codes.append(String("hi"))
    codes.append(String("sw"))
    return codes^


def _pick_random_language_code() raises -> String:
    var codes = supported_language_codes()
    var picked_index = Int(random_si64(0, Int64(len(codes) - 1)))
    return String(codes[picked_index])


def _format_binary_operation_question(
    left: Int,
    right: Int,
    operator: String,
    language: String,
) raises -> String:
    var expression = String(left) + String(" ") + operator + String(" ") + String(right)
    if language == String("en"):
        return String("What is ") + expression + String("? Answer with a number only.")
    if language == String("ko"):
        return expression + String(" = ? 숫자만 답하세요.")
    if language == String("ja"):
        return expression + String(" は? 数字のみで答えてください。")
    if language == String("zh"):
        return expression + String(" 等于多少? 只回答数字。")
    if language == String("es"):
        return String("¿Cuánto es ") + expression + String("? Responda solo con un número.")
    if language == String("fr"):
        return String("Combien font ") + expression + String(" ? Répondez uniquement par un nombre.")
    if language == String("de"):
        return String("Was ist ") + expression + String("? Antworten Sie nur mit einer Zahl.")
    if language == String("ru"):
        return String("Сколько будет ") + expression + String("? Ответьте только числом.")
    if language == String("ar"):
        return String("كم يساوي ") + expression + String("؟ أجب برقم فقط.")
    if language == String("hi"):
        return expression + String(" का उत्तर क्या है? केवल संख्या में उत्तर दें।")
    if language == String("sw"):
        return String("Jumla ya ") + expression + String(" ni ngapi? Jibu kwa nambari tu.")
    raise Error("_format_binary_operation_question: unsupported language")


def _format_digit_sum_question(value: Int, language: String) raises -> String:
    var number_text = String(value)
    if language == String("en"):
        return String("What is the sum of the digits of ") + number_text + String("? Answer with a number only.")
    if language == String("ko"):
        return number_text + String("의 자릿수 합은? 숫자만 답하세요.")
    if language == String("ja"):
        return number_text + String(" の各桁の合計は? 数字のみで答えてください。")
    if language == String("zh"):
        return number_text + String(" 各位数字之和是多少? 只回答数字。")
    if language == String("es"):
        return String("¿Cuál es la suma de los dígitos de ") + number_text + String("? Responda solo con un número.")
    if language == String("fr"):
        return String("Quelle est la somme des chiffres de ") + number_text + String(" ? Répondez par un nombre.")
    if language == String("de"):
        return String("Was ist die Quersumme von ") + number_text + String("? Antworten Sie nur mit einer Zahl.")
    if language == String("ru"):
        return String("Какова сумма цифр числа ") + number_text + String("? Ответьте только числом.")
    if language == String("ar"):
        return String("ما مجموع أرقام ") + number_text + String("؟ أجب برقم فقط.")
    if language == String("hi"):
        return number_text + String(" के अंकों का योग क्या है? केवल संख्या में उत्तर दें।")
    if language == String("sw"):
        return String("Jumla ya tarakimu za ") + number_text + String(" ni ngapi? Jibu kwa nambari tu.")
    raise Error("_format_digit_sum_question: unsupported language")


def _format_digit_count_question(value: Int, language: String) raises -> String:
    var number_text = String(value)
    if language == String("en"):
        return String("How many digits does ") + number_text + String(" have? Answer with a number only.")
    if language == String("ko"):
        return number_text + String("의 자릿수는? 숫자만 답하세요.")
    if language == String("ja"):
        return number_text + String(" は何桁? 数字のみで答えてください。")
    if language == String("zh"):
        return number_text + String(" 有多少位数字? 只回答数字。")
    if language == String("es"):
        return String("¿Cuántos dígitos tiene ") + number_text + String("? Responda solo con un número.")
    if language == String("fr"):
        return String("Combien de chiffres a ") + number_text + String(" ? Répondez par un nombre.")
    if language == String("de"):
        return String("Wie viele Ziffern hat ") + number_text + String("? Antworten Sie nur mit einer Zahl.")
    if language == String("ru"):
        return String("Сколько цифр в числе ") + number_text + String("? Ответьте только числом.")
    if language == String("ar"):
        return String("كم عدد أرقام ") + number_text + String("؟ أجب برقم فقط.")
    if language == String("hi"):
        return number_text + String(" में कितने अंक हैं? केवल संख्या में उत्तर दें।")
    if language == String("sw"):
        return number_text + String(" ina tarakimu ngapi? Jibu kwa nambari tu.")
    raise Error("_format_digit_count_question: unsupported language")


def _format_digit_reverse_question(value: Int, language: String) raises -> String:
    var number_text = String(value)
    if language == String("en"):
        return String("Reverse the digits of ") + number_text + String(". Answer with digits only.")
    if language == String("ko"):
        return number_text + String("의 자릿수를 역순으로. 숫자만 답하세요.")
    if language == String("ja"):
        return number_text + String(" の桁を逆順に。数字のみで答えてください。")
    if language == String("zh"):
        return String("将 ") + number_text + String(" 的数字顺序反转。只回答数字。")
    if language == String("es"):
        return String("Invierta los dígitos de ") + number_text + String(". Responda solo con dígitos.")
    if language == String("fr"):
        return String("Inversez les chiffres de ") + number_text + String(". Répondez avec les chiffres.")
    if language == String("de"):
        return String("Kehren Sie die Ziffern von ") + number_text + String(" um. Antworten Sie nur mit Ziffern.")
    if language == String("ru"):
        return String("Переверните цифры числа ") + number_text + String(". Ответьте только цифрами.")
    if language == String("ar"):
        return String("اعكس أرقام ") + number_text + String(". أجب بالأرقام فقط.")
    if language == String("hi"):
        return number_text + String(" के अंकों को उलट दें। केवल अंकों में उत्तर दें।")
    if language == String("sw"):
        return String("Pindua tarakimu za ") + number_text + String(". Jibu kwa tarakimu tu.")
    raise Error("_format_digit_reverse_question: unsupported language")


def _format_digit_sort_question(value: Int, language: String) raises -> String:
    var number_text = String(value)
    if language == String("en"):
        return String("Sort the digits of ") + number_text + String(" in ascending order. Answer with digits only.")
    if language == String("ko"):
        return number_text + String("의 자릿수를 오름차순 정렬. 숫자만 답하세요.")
    if language == String("ja"):
        return number_text + String(" の桁を昇順にソート。数字のみで答えてください。")
    if language == String("zh"):
        return String("将 ") + number_text + String(" 的数字按升序排列。只回答数字。")
    if language == String("es"):
        return String("Ordene los dígitos de ") + number_text + String(" en orden ascendente.")
    if language == String("fr"):
        return String("Triez les chiffres de ") + number_text + String(" dans l'ordre croissant.")
    if language == String("de"):
        return String("Sortieren Sie die Ziffern von ") + number_text + String(" aufsteigend.")
    if language == String("ru"):
        return String("Отсортируйте цифры числа ") + number_text + String(" по возрастанию.")
    if language == String("ar"):
        return String("رتب أرقام ") + number_text + String(" تصاعديًا.")
    if language == String("hi"):
        return number_text + String(" के अंकों को आरोही क्रम में छाँटें।")
    if language == String("sw"):
        return String("Panga tarakimu za ") + number_text + String(" kwa mpangilio wa kupanda.")
    raise Error("_format_digit_sort_question: unsupported language")


def _format_division_question(
    left: Int, right: Int, language: String
) raises -> String:
    var expression = String(left) + String(" ÷ ") + String(right)
    if language == String("en"):
        return String("What is ") + expression + String("? Answer with the quotient only (integer division).")
    if language == String("ko"):
        return expression + String(" = ? 몫만 숫자로 답하세요.")
    if language == String("ja"):
        return expression + String(" は? 商だけを数字で答えてください。")
    if language == String("zh"):
        return expression + String(" 的商是多少? 只回答整数部分。")
    if language == String("es"):
        return String("¿Cuánto es ") + expression + String("? Responda solo con el cociente entero.")
    if language == String("fr"):
        return String("Combien font ") + expression + String(" ? Répondez uniquement avec le quotient entier.")
    if language == String("de"):
        return String("Was ist ") + expression + String("? Antworten Sie nur mit dem ganzzahligen Quotienten.")
    if language == String("ru"):
        return String("Сколько будет ") + expression + String("? Ответьте только целой частью.")
    if language == String("ar"):
        return String("كم يساوي ") + expression + String("؟ أجب بالخارج الصحيح فقط.")
    if language == String("hi"):
        return expression + String(" का भागफल क्या है? केवल पूर्णांक में उत्तर दें।")
    if language == String("sw"):
        return expression + String(" ni sawa na? Jibu kwa kipimo kizima tu.")
    raise Error("_format_division_question: unsupported language")


def _format_modulo_question(
    left: Int, right: Int, language: String
) raises -> String:
    var left_text = String(left)
    var right_text = String(right)
    if language == String("en"):
        return String("What is ") + left_text + String(" mod ") + right_text + String("? Answer with the remainder only.")
    if language == String("ko"):
        return left_text + String("을 ") + right_text + String("으로 나눈 나머지는? 숫자만 답하세요.")
    if language == String("ja"):
        return left_text + String(" を ") + right_text + String(" で割った余りは? 数字のみで答えてください。")
    if language == String("zh"):
        return left_text + String(" 除以 ") + right_text + String(" 的余数是多少? 只回答数字。")
    if language == String("es"):
        return String("¿Cuál es el resto de ") + left_text + String(" dividido por ") + right_text + String("? Responda solo con el resto.")
    if language == String("fr"):
        return String("Quel est le reste de ") + left_text + String(" divisé par ") + right_text + String(" ? Répondez par le reste uniquement.")
    if language == String("de"):
        return String("Was ist der Rest von ") + left_text + String(" geteilt durch ") + right_text + String("?")
    if language == String("ru"):
        return String("Каков остаток от деления ") + left_text + String(" на ") + right_text + String("?")
    if language == String("ar"):
        return String("ما باقي قسمة ") + left_text + String(" على ") + right_text + String("؟")
    if language == String("hi"):
        return left_text + String(" को ") + right_text + String(" से भाग देने पर शेषफल क्या है?")
    if language == String("sw"):
        return String("Baki ya ") + left_text + String(" kugawanywa na ") + right_text + String(" ni ngapi?")
    raise Error("_format_modulo_question: unsupported language")


def _format_even_odd_question(value: Int, language: String) raises -> String:
    var value_text = String(value)
    if language == String("en"):
        return String("Is ") + value_text + String(" even? Answer with 'yes' or 'no'.")
    if language == String("ko"):
        return value_text + String("은(는) 짝수인가요? 'yes' 또는 'no'로 답하세요.")
    if language == String("ja"):
        return value_text + String(" は偶数ですか? 'yes' か 'no' で答えてください。")
    if language == String("zh"):
        return value_text + String(" 是偶数吗? 用 'yes' 或 'no' 回答。")
    if language == String("es"):
        return String("¿Es ") + value_text + String(" par? Responda con 'yes' o 'no'.")
    if language == String("fr"):
        return String("Est-ce que ") + value_text + String(" est pair ? Répondez par 'yes' ou 'no'.")
    if language == String("de"):
        return String("Ist ") + value_text + String(" gerade? Antworten Sie mit 'yes' oder 'no'.")
    if language == String("ru"):
        return String("Является ли ") + value_text + String(" чётным? Ответьте 'yes' или 'no'.")
    if language == String("ar"):
        return String("هل ") + value_text + String(" زوجي؟ أجب بـ 'yes' أو 'no'.")
    if language == String("hi"):
        return String("क्या ") + value_text + String(" सम संख्या है? 'yes' या 'no' में उत्तर दें।")
    if language == String("sw"):
        return String("Je, ") + value_text + String(" ni sawa? Jibu 'yes' au 'no'.")
    raise Error("_format_even_odd_question: unsupported language")


def _format_prime_check_question(value: Int, language: String) raises -> String:
    var value_text = String(value)
    if language == String("en"):
        return String("Is ") + value_text + String(" a prime number? Answer with 'yes' or 'no'.")
    if language == String("ko"):
        return value_text + String("은(는) 소수인가요? 'yes' 또는 'no'로 답하세요.")
    if language == String("ja"):
        return value_text + String(" は素数ですか? 'yes' か 'no' で答えてください。")
    if language == String("zh"):
        return value_text + String(" 是质数吗? 用 'yes' 或 'no' 回答。")
    if language == String("es"):
        return String("¿Es ") + value_text + String(" un número primo? Responda con 'yes' o 'no'.")
    if language == String("fr"):
        return String("Est-ce que ") + value_text + String(" est un nombre premier ? Répondez par 'yes' ou 'no'.")
    if language == String("de"):
        return String("Ist ") + value_text + String(" eine Primzahl? Antworten Sie mit 'yes' oder 'no'.")
    if language == String("ru"):
        return String("Является ли ") + value_text + String(" простым числом? Ответьте 'yes' или 'no'.")
    if language == String("ar"):
        return String("هل ") + value_text + String(" عدد أولي؟ أجب بـ 'yes' أو 'no'.")
    if language == String("hi"):
        return String("क्या ") + value_text + String(" एक अभाज्य संख्या है? 'yes' या 'no' में उत्तर दें।")
    if language == String("sw"):
        return String("Je, ") + value_text + String(" ni nambari tasa? Jibu 'yes' au 'no'.")
    raise Error("_format_prime_check_question: unsupported language")


def _format_compare_question(
    left: Int, right: Int, language: String
) raises -> String:
    var left_text = String(left)
    var right_text = String(right)
    if language == String("en"):
        return String("Which is larger, ") + left_text + String(" or ") + right_text + String("? Answer with the larger number, or 'equal' if they are equal.")
    if language == String("ko"):
        return left_text + String("과(와) ") + right_text + String(" 중 어느 것이 더 큰가요? 더 큰 수로 답하거나 같으면 'equal'로 답하세요.")
    if language == String("ja"):
        return left_text + String(" と ") + right_text + String(" のどちらが大きいですか? 大きい数字、または等しければ 'equal' と答えてください。")
    if language == String("zh"):
        return left_text + String(" 和 ") + right_text + String(" 哪个大? 用较大的数字回答,相等则回答 'equal'。")
    if language == String("es"):
        return String("¿Cuál es mayor, ") + left_text + String(" o ") + right_text + String("? Responda con el número mayor, o 'equal' si son iguales.")
    if language == String("fr"):
        return String("Lequel est plus grand, ") + left_text + String(" ou ") + right_text + String(" ? Répondez par le plus grand, ou 'equal' s'ils sont égaux.")
    if language == String("de"):
        return String("Was ist größer, ") + left_text + String(" oder ") + right_text + String("? Antworten Sie mit der größeren Zahl oder 'equal'.")
    if language == String("ru"):
        return String("Что больше, ") + left_text + String(" или ") + right_text + String("? Ответьте большим числом или 'equal'.")
    if language == String("ar"):
        return String("أيهما أكبر، ") + left_text + String(" أم ") + right_text + String("؟ أجب بالرقم الأكبر أو 'equal'.")
    if language == String("hi"):
        return left_text + String(" और ") + right_text + String(" में से कौन बड़ा है? बड़ी संख्या या 'equal' में उत्तर दें।")
    if language == String("sw"):
        return String("Ni ipi kubwa, ") + left_text + String(" au ") + right_text + String("? Jibu kwa nambari kubwa zaidi au 'equal' ikiwa sawa.")
    raise Error("_format_compare_question: unsupported language")


def _format_factorial_question(value: Int, language: String) raises -> String:
    var value_text = String(value)
    if language == String("en"):
        return String("What is ") + value_text + String("! (factorial)? Answer with a number only.")
    if language == String("ko"):
        return value_text + String("! (팩토리얼) 은? 숫자만 답하세요.")
    if language == String("ja"):
        return value_text + String("! (階乗) は? 数字のみで答えてください。")
    if language == String("zh"):
        return value_text + String(" 的阶乘是多少? 只回答数字。")
    if language == String("es"):
        return String("¿Cuánto es ") + value_text + String("! (factorial)? Responda solo con un número.")
    if language == String("fr"):
        return String("Combien font ") + value_text + String(" ! (factorielle) ? Répondez par un nombre.")
    if language == String("de"):
        return String("Was ist ") + value_text + String("! (Fakultät)? Antworten Sie nur mit einer Zahl.")
    if language == String("ru"):
        return String("Чему равен ") + value_text + String("! (факториал)? Ответьте только числом.")
    if language == String("ar"):
        return String("ما قيمة ") + value_text + String("! (مضروب)؟ أجب برقم فقط.")
    if language == String("hi"):
        return value_text + String("! (क्रमगुणित) क्या है? केवल संख्या में उत्तर दें।")
    if language == String("sw"):
        return value_text + String("! (faktoria) ni ngapi? Jibu kwa nambari tu.")
    raise Error("_format_factorial_question: unsupported language")


def _format_number_to_word_question(value: Int, language: String) raises -> String:
    var value_text = String(value)
    if language == String("en"):
        return String("Write the number ") + value_text + String(" as an English word.")
    if language == String("ko"):
        return String("숫자 ") + value_text + String("을(를) 한국어로 쓰면? (한자어 기준)")
    if language == String("ja"):
        return String("数字 ") + value_text + String(" を漢字一文字で書くと?")
    if language == String("zh"):
        return String("数字 ") + value_text + String(" 用汉字怎么写?")
    if language == String("es"):
        return String("Escribe el número ") + value_text + String(" en palabras en español.")
    if language == String("fr"):
        return String("Écrivez le nombre ") + value_text + String(" en toutes lettres en français.")
    if language == String("de"):
        return String("Schreibe die Zahl ") + value_text + String(" als deutsches Wort.")
    if language == String("ru"):
        return String("Напишите число ") + value_text + String(" словом по-русски.")
    if language == String("ar"):
        return String("اكتب الرقم ") + value_text + String(" بالكلمات العربية.")
    if language == String("hi"):
        return String("संख्या ") + value_text + String(" को हिन्दी शब्दों में लिखें।")
    if language == String("sw"):
        return String("Andika nambari ") + value_text + String(" kwa neno la Kiswahili.")
    raise Error("_format_number_to_word_question: unsupported language")


def _format_word_to_number_question(word: String, language: String) raises -> String:
    if language == String("en"):
        return String("What number does the word '") + word + String("' represent? Answer with a number only.")
    if language == String("ko"):
        return String("'") + word + String("'은(는) 숫자로 얼마인가요? 숫자만 답하세요.")
    if language == String("ja"):
        return String("「") + word + String("」は数字でいくつですか? 数字のみで答えてください。")
    if language == String("zh"):
        return String("「") + word + String("」用阿拉伯数字表示是多少? 只回答数字。")
    if language == String("es"):
        return String("¿Qué número representa la palabra '") + word + String("'? Responda solo con un número.")
    if language == String("fr"):
        return String("Quel nombre représente le mot '") + word + String("' ? Répondez par un nombre.")
    if language == String("de"):
        return String("Welche Zahl stellt das Wort '") + word + String("' dar? Antworten Sie nur mit einer Zahl.")
    if language == String("ru"):
        return String("Какое число обозначает слово '") + word + String("'? Ответьте только числом.")
    if language == String("ar"):
        return String("ما الرقم الذي تمثله كلمة '") + word + String("'؟ أجب برقم فقط.")
    if language == String("hi"):
        return String("शब्द '") + word + String("' किस संख्या को दर्शाता है? केवल संख्या में उत्तर दें।")
    if language == String("sw"):
        return String("Neno '") + word + String("' linawakilisha nambari gani? Jibu kwa nambari tu.")
    raise Error("_format_word_to_number_question: unsupported language")


def generate_addition_example(language: String) raises -> VerifiableExample:
    var left = Int(random_si64(0, 99))
    var right = Int(random_si64(0, 99))
    var result = add(left, right)
    var variant = pick_random_variant(addition_variants(language))
    var filled = fill_binary_variant(variant, left, right, result)
    return VerifiableExample(filled[0], filled[1])


def generate_subtraction_example(language: String) raises -> VerifiableExample:
    var left = Int(random_si64(0, 99))
    var right = Int(random_si64(0, Int64(left)))  # prevent negative
    var result = subtract(left, right)
    var variant = pick_random_variant(subtraction_variants(language))
    var filled = fill_binary_variant(variant, left, right, result)
    return VerifiableExample(filled[0], filled[1])


def generate_multiplication_example(language: String) raises -> VerifiableExample:
    var left = Int(random_si64(0, 12))
    var right = Int(random_si64(0, 12))
    var result = multiply(left, right)
    var variant = pick_random_variant(multiplication_variants(language))
    var filled = fill_binary_variant(variant, left, right, result)
    return VerifiableExample(filled[0], filled[1])


def generate_division_example(language: String) raises -> VerifiableExample:
    var right = Int(random_si64(1, 12))
    var left = Int(random_si64(0, 99))
    var quotient = divide_quotient(left, right)
    var question = _format_division_question(left, right, language)
    return VerifiableExample(question, String(quotient))


def generate_modulo_example(language: String) raises -> VerifiableExample:
    var right = Int(random_si64(2, 12))
    var left = Int(random_si64(0, 99))
    var remainder = divide_remainder(left, right)
    var question = _format_modulo_question(left, right, language)
    return VerifiableExample(question, String(remainder))


def generate_even_odd_example(language: String) raises -> VerifiableExample:
    var value = Int(random_si64(0, 99))
    var answer = String("yes") if is_even(value) else String("no")
    var question = _format_even_odd_question(value, language)
    return VerifiableExample(question, answer)


def generate_prime_check_example(language: String) raises -> VerifiableExample:
    var value = Int(random_si64(2, 50))
    var answer = String("yes") if is_prime(value) else String("no")
    var question = _format_prime_check_question(value, language)
    return VerifiableExample(question, answer)


def generate_number_compare_example(
    language: String,
) raises -> VerifiableExample:
    var left = Int(random_si64(0, 99))
    var right = Int(random_si64(0, 99))
    var order = compare(left, right)
    var answer: String
    if order == 0:
        answer = String("equal")
    elif order > 0:
        answer = String(left)
    else:
        answer = String(right)
    var question = _format_compare_question(left, right, language)
    return VerifiableExample(question, answer)


def generate_factorial_example(language: String) raises -> VerifiableExample:
    var value = Int(random_si64(0, 7))
    var result = factorial(value)
    var question = _format_factorial_question(value, language)
    return VerifiableExample(question, String(result))


def generate_number_to_word_example(
    language: String,
) raises -> VerifiableExample:
    var value = Int(random_si64(0, 10))
    var word = number_to_word(language, value)
    var question = _format_number_to_word_question(value, language)
    return VerifiableExample(question, word)


def generate_word_to_number_example(
    language: String,
) raises -> VerifiableExample:
    var value = Int(random_si64(0, 10))
    var word = number_to_word(language, value)
    var question = _format_word_to_number_question(word, language)
    return VerifiableExample(question, String(value))


def generate_caesar_encode_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var shift = Int(random_si64(1, 12))
    var encoded = caesar_shift(word, shift)
    var question = (
        String("Encode '") + word + String("' with a Caesar cipher of shift ")
        + String(shift) + String(". Answer with the encoded text only.")
    )
    return VerifiableExample(question, encoded)


def generate_caesar_decode_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var plaintext = _pick_random_word(word_bank)
    var shift = Int(random_si64(1, 12))
    var ciphertext = caesar_shift(plaintext, shift)
    var question = (
        String("Decode '") + ciphertext
        + String("' as a Caesar cipher with shift ") + String(shift)
        + String(". Answer with the decoded text only.")
    )
    return VerifiableExample(question, plaintext)


def generate_rot13_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var encoded = rot13(word)
    var question = (
        String("Apply ROT13 to '") + word
        + String("'. Answer with the transformed text only.")
    )
    return VerifiableExample(question, encoded)


def _shuffle_ascii_characters(text: String) raises -> String:
    var bytes = text.as_bytes()
    var characters = List[Int]()
    for index in range(len(bytes)):
        characters.append(Int(bytes[index]))
    for position in range(len(characters) - 1, 0, -1):
        var swap_with = Int(random_si64(0, Int64(position)))
        var temporary = characters[position]
        characters[position] = characters[swap_with]
        characters[swap_with] = temporary
    var result = String("")
    for index in range(len(characters)):
        result += chr(characters[index])
    return result


def generate_anagram_check_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var make_anagram = random_si64(0, 1) == 0
    var candidate: String
    if make_anagram:
        candidate = _shuffle_ascii_characters(word)
    else:
        candidate = _pick_random_word(word_bank)
    var answer = String("yes") if is_anagram(word, candidate) else String("no")
    var question = (
        String("Is '") + candidate + String("' an anagram of '") + word
        + String("'? Answer with 'yes' or 'no'.")
    )
    return VerifiableExample(question, answer)


def _generate_random_bracket_string(length: Int) raises -> String:
    var openers = List[String]()
    openers.append(String("("))
    openers.append(String("["))
    openers.append(String("{"))
    var closers = List[String]()
    closers.append(String(")"))
    closers.append(String("]"))
    closers.append(String("}"))
    var stack = List[Int]()
    var result = String("")
    for _ in range(length):
        var can_open = len(stack) < length // 2
        var can_close = len(stack) > 0
        var opens: Bool
        if not can_open:
            opens = False
        elif not can_close:
            opens = True
        else:
            opens = random_si64(0, 1) == 0
        if opens:
            var kind = Int(random_si64(0, 2))
            result += openers[kind]
            stack.append(kind)
        else:
            var kind = stack.pop()
            result += closers[kind]
    while len(stack) > 0:
        var kind = stack.pop()
        result += closers[kind]
    return result


def generate_bracket_match_example() raises -> VerifiableExample:
    var length = Int(random_si64(4, 12))
    var text = _generate_random_bracket_string(length)
    var introduce_mismatch = random_si64(0, 1) == 0
    if introduce_mismatch and len(text.as_bytes()) > 0:
        var bytes = text.as_bytes()
        var swap_index = Int(random_si64(0, Int64(len(bytes) - 1)))
        var characters = List[Int]()
        for index in range(len(bytes)):
            characters.append(Int(bytes[index]))
        var substitutes = List[Int]()
        substitutes.append(Int(ord("(")))
        substitutes.append(Int(ord(")")))
        substitutes.append(Int(ord("[")))
        substitutes.append(Int(ord("]")))
        substitutes.append(Int(ord("{")))
        substitutes.append(Int(ord("}")))
        characters[swap_index] = substitutes[Int(random_si64(0, 5))]
        text = String("")
        for index in range(len(characters)):
            text += chr(characters[index])
    var answer = String("yes") if are_brackets_balanced(text) else String("no")
    var question = (
        String("Are the brackets in '") + text
        + String("' balanced? Answer with 'yes' or 'no'.")
    )
    return VerifiableExample(question, answer)


def _introduce_consecutive_duplicates(text: String) raises -> String:
    var bytes = text.as_bytes()
    if len(bytes) == 0:
        return String("")
    var result = String("")
    for index in range(len(bytes)):
        var byte_value = Int(bytes[index])
        result += chr(byte_value)
        var repeat = Int(random_si64(0, 2))
        for _ in range(repeat):
            result += chr(byte_value)
    return result


def generate_dedup_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var duplicated = _introduce_consecutive_duplicates(word)
    var expected = dedup_consecutive(duplicated)
    var question = (
        String("Remove consecutive duplicate characters from '") + duplicated
        + String("'. Answer with the deduplicated text only.")
    )
    return VerifiableExample(question, expected)


def generate_most_common_char_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var most_common = most_common_character(word)
    var question = (
        String("What is the most common character in '") + word
        + String("'? Answer with a single character only.")
    )
    return VerifiableExample(question, most_common)


def generate_digit_sum_example(language: String) raises -> VerifiableExample:
    var value = Int(random_si64(0, 99999))
    var total = sum_of_digits(value)
    var question = _format_digit_sum_question(value, language)
    return VerifiableExample(question, String(total))


def generate_digit_count_example(language: String) raises -> VerifiableExample:
    var value = Int(random_si64(0, 99999999))
    var digit_count_value = count_digits(value)
    var question = _format_digit_count_question(value, language)
    return VerifiableExample(question, String(digit_count_value))


def generate_digit_reverse_example(language: String) raises -> VerifiableExample:
    var value = Int(random_si64(0, 99999))
    var reversed_text = reverse_digits_string(value)
    var question = _format_digit_reverse_question(value, language)
    return VerifiableExample(question, reversed_text)


def generate_digit_sort_example(language: String) raises -> VerifiableExample:
    var value = Int(random_si64(0, 99999))
    var sorted_text = sorted_digits_ascending_string(value)
    var question = _format_digit_sort_question(value, language)
    return VerifiableExample(question, sorted_text)


def generate_digit_max_example(language: String) raises -> VerifiableExample:
    var value = Int(random_si64(0, 99999))
    var maximum = max_digit(value)
    var number_text = String(value)
    var question: String
    if language == String("en"):
        question = String("What is the largest digit in ") + number_text + String("? Answer with a number only.")
    elif language == String("ko"):
        question = number_text + String("의 가장 큰 자릿수는? 숫자만 답하세요.")
    elif language == String("ja"):
        question = number_text + String(" の最大の桁は? 数字のみで答えてください。")
    elif language == String("zh"):
        question = number_text + String(" 中最大的数字是多少? 只回答数字。")
    elif language == String("es"):
        question = String("¿Cuál es el dígito más grande de ") + number_text + String("?")
    elif language == String("fr"):
        question = String("Quel est le plus grand chiffre de ") + number_text + String(" ?")
    elif language == String("de"):
        question = String("Welche ist die größte Ziffer in ") + number_text + String("?")
    elif language == String("ru"):
        question = String("Какая самая большая цифра в числе ") + number_text + String("?")
    elif language == String("ar"):
        question = String("ما أكبر رقم في ") + number_text + String("؟")
    elif language == String("hi"):
        question = number_text + String(" का सबसे बड़ा अंक क्या है?")
    elif language == String("sw"):
        question = String("Tarakimu kubwa zaidi katika ") + number_text + String(" ni ipi?")
    else:
        raise Error("generate_digit_max_example: unsupported language")
    return VerifiableExample(question, String(maximum))


def generate_digit_min_example(language: String) raises -> VerifiableExample:
    var value = Int(random_si64(0, 99999))
    var minimum = min_digit(value)
    var number_text = String(value)
    var question: String
    if language == String("en"):
        question = String("What is the smallest digit in ") + number_text + String("? Answer with a number only.")
    elif language == String("ko"):
        question = number_text + String("의 가장 작은 자릿수는? 숫자만 답하세요.")
    elif language == String("ja"):
        question = number_text + String(" の最小の桁は? 数字のみで答えてください。")
    elif language == String("zh"):
        question = number_text + String(" 中最小的数字是多少? 只回答数字。")
    elif language == String("es"):
        question = String("¿Cuál es el dígito más pequeño de ") + number_text + String("?")
    elif language == String("fr"):
        question = String("Quel est le plus petit chiffre de ") + number_text + String(" ?")
    elif language == String("de"):
        question = String("Welche ist die kleinste Ziffer in ") + number_text + String("?")
    elif language == String("ru"):
        question = String("Какая самая маленькая цифра в числе ") + number_text + String("?")
    elif language == String("ar"):
        question = String("ما أصغر رقم في ") + number_text + String("؟")
    elif language == String("hi"):
        question = number_text + String(" का सबसे छोटा अंक क्या है?")
    elif language == String("sw"):
        question = String("Tarakimu ndogo zaidi katika ") + number_text + String(" ni ipi?")
    else:
        raise Error("generate_digit_min_example: unsupported language")
    return VerifiableExample(question, String(minimum))


comptime ArithmeticTaskKindAddition = 0
comptime ArithmeticTaskKindSubtraction = 1
comptime ArithmeticTaskKindMultiplication = 2
comptime ArithmeticTaskKindDigitSum = 3
comptime ArithmeticTaskKindDigitCount = 4
comptime ArithmeticTaskKindDigitReverse = 5
comptime ArithmeticTaskKindDigitSort = 6
comptime ArithmeticTaskKindDigitMax = 7
comptime ArithmeticTaskKindDigitMin = 8
comptime ArithmeticTaskKindCount = 9


def generate_random_arithmetic_example(language: String) raises -> VerifiableExample:
    var kind = Int(random_si64(0, Int64(ArithmeticTaskKindCount - 1)))
    if kind == ArithmeticTaskKindAddition:
        return generate_addition_example(language)
    if kind == ArithmeticTaskKindSubtraction:
        return generate_subtraction_example(language)
    if kind == ArithmeticTaskKindMultiplication:
        return generate_multiplication_example(language)
    if kind == ArithmeticTaskKindDigitSum:
        return generate_digit_sum_example(language)
    if kind == ArithmeticTaskKindDigitCount:
        return generate_digit_count_example(language)
    if kind == ArithmeticTaskKindDigitReverse:
        return generate_digit_reverse_example(language)
    if kind == ArithmeticTaskKindDigitSort:
        return generate_digit_sort_example(language)
    if kind == ArithmeticTaskKindDigitMax:
        return generate_digit_max_example(language)
    return generate_digit_min_example(language)


def generate_random_multilingual_arithmetic_example() raises -> VerifiableExample:
    var language = _pick_random_language_code()
    return generate_random_arithmetic_example(language)


def _format_pad_question(value: Int, width: Int, language: String) raises -> String:
    var base = String(value)
    var width_text = String(width)
    if language == String("en"):
        return String("Pad ") + base + String(" with leading zeros to width ") + width_text + String(".")
    if language == String("ko"):
        return base + String("을(를) 자리수 ") + width_text + String("로 0-패딩.")
    if language == String("ja"):
        return base + String(" を幅 ") + width_text + String(" まで0パディング。")
    if language == String("zh"):
        return String("将 ") + base + String(" 用前导零填充到 ") + width_text + String(" 位。")
    if language == String("es"):
        return String("Rellene ") + base + String(" con ceros a la izquierda hasta un ancho de ") + width_text + String(".")
    if language == String("fr"):
        return String("Complétez ") + base + String(" avec des zéros jusqu'à une largeur de ") + width_text + String(".")
    if language == String("de"):
        return String("Fülle ") + base + String(" mit führenden Nullen auf Breite ") + width_text + String(" auf.")
    if language == String("ru"):
        return String("Дополните ") + base + String(" ведущими нулями до ширины ") + width_text + String(".")
    if language == String("ar"):
        return String("املأ ") + base + String(" بالأصفار إلى عرض ") + width_text + String(".")
    if language == String("hi"):
        return base + String(" को ") + width_text + String(" चौड़ाई तक शून्य से पैड करें।")
    if language == String("sw"):
        return String("Jaza ") + base + String(" na sufuri hadi upana wa ") + width_text + String(".")
    raise Error("_format_pad_question: unsupported language")


def generate_zero_pad_example(language: String) raises -> VerifiableExample:
    var value = Int(random_si64(0, 9999))
    var value_digit_count = count_digits(value)
    var width = value_digit_count + Int(random_si64(1, 4))
    var answer = pad_number_with_zeros(value, width)
    var question = _format_pad_question(value, width, language)
    return VerifiableExample(question, answer)


def _format_date_question(iso_text: String, language: String) raises -> String:
    if language == String("en"):
        return String("Reformat the ISO date ") + iso_text + String(" in English long form.")
    if language == String("ko"):
        return String("ISO 날짜 ") + iso_text + String("를 한국어 형식으로 변환.")
    if language == String("ja"):
        return String("ISO日付 ") + iso_text + String(" を日本語形式に変換してください。")
    if language == String("zh"):
        return String("将ISO日期 ") + iso_text + String(" 转换为中文日期格式。")
    if language == String("es"):
        return String("Convierta la fecha ISO ") + iso_text + String(" al formato español.")
    if language == String("fr"):
        return String("Convertissez la date ISO ") + iso_text + String(" au format français.")
    if language == String("de"):
        return String("Wandle das ISO-Datum ") + iso_text + String(" ins deutsche Format um.")
    if language == String("ru"):
        return String("Преобразуйте ISO дату ") + iso_text + String(" в русский формат.")
    if language == String("ar"):
        return String("حوّل التاريخ بصيغة ISO ") + iso_text + String(" إلى الصيغة العربية.")
    if language == String("hi"):
        return String("ISO दिनांक ") + iso_text + String(" को हिंदी प्रारूप में बदलें।")
    if language == String("sw"):
        return String("Badilisha tarehe ya ISO ") + iso_text + String(" kwa muundo wa Kiswahili.")
    raise Error("_format_date_question: unsupported language")


def _pick_random_date() raises -> IsoDate:
    var year = Int(random_si64(1900, 2100))
    var month = Int(random_si64(1, 12))
    var max_day = days_in_month(year, month)
    var day = Int(random_si64(1, Int64(max_day)))
    return IsoDate(year, month, day)


def generate_localized_date_example(language: String) raises -> VerifiableExample:
    var date = _pick_random_date()
    var iso_text = format_iso_date(date)
    var localized = format_localized_date(date, language)
    var question = _format_date_question(iso_text, language)
    return VerifiableExample(question, localized)


def _format_leap_year_question(year: Int, language: String) raises -> String:
    var year_text = String(year)
    if language == String("en"):
        return String("Is ") + year_text + String(" a leap year? Answer with 'yes' or 'no'.")
    if language == String("ko"):
        return year_text + String("년은 윤년인가요? 'yes' 또는 'no'로 답하세요.")
    if language == String("ja"):
        return year_text + String(" 年はうるう年ですか? 'yes' か 'no' で答えてください。")
    if language == String("zh"):
        return year_text + String(" 年是闰年吗? 用 'yes' 或 'no' 回答。")
    if language == String("es"):
        return String("¿Es ") + year_text + String(" un año bisiesto? Responda con 'yes' o 'no'.")
    if language == String("fr"):
        return String("Est-ce que ") + year_text + String(" est une année bissextile ? Répondez par 'yes' ou 'no'.")
    if language == String("de"):
        return String("Ist ") + year_text + String(" ein Schaltjahr? Antworten Sie mit 'yes' oder 'no'.")
    if language == String("ru"):
        return String("Является ли ") + year_text + String(" високосным годом? Ответьте 'yes' или 'no'.")
    if language == String("ar"):
        return String("هل ") + year_text + String(" سنة كبيسة؟ أجب بـ 'yes' أو 'no'.")
    if language == String("hi"):
        return String("क्या ") + year_text + String(" एक लीप वर्ष है? 'yes' या 'no' में उत्तर दें।")
    if language == String("sw"):
        return String("Je, ") + year_text + String(" ni mwaka wa urefu? Jibu 'yes' au 'no'.")
    raise Error("_format_leap_year_question: unsupported language")


def _format_day_of_week_question(
    iso_text: String, language: String
) raises -> String:
    if language == String("en"):
        return String("What is the ISO day-of-week (1=Monday..7=Sunday) for ") + iso_text + String("? Answer with a number only.")
    if language == String("ko"):
        return iso_text + String("는 무슨 요일인가요? (1=월요일 … 7=일요일) 숫자만 답하세요.")
    if language == String("ja"):
        return iso_text + String(" は何曜日ですか? (1=月曜 … 7=日曜) 数字のみで答えてください。")
    if language == String("zh"):
        return iso_text + String(" 是星期几? (1=周一 … 7=周日) 只回答数字。")
    if language == String("es"):
        return String("¿Qué día de la semana es ") + iso_text + String("? (1=Lunes … 7=Domingo) Responda solo con un número.")
    if language == String("fr"):
        return String("Quel jour de la semaine est ") + iso_text + String(" ? (1=Lundi … 7=Dimanche) Répondez par un nombre.")
    if language == String("de"):
        return String("Welcher Wochentag ist ") + iso_text + String("? (1=Montag … 7=Sonntag) Antworten Sie nur mit einer Zahl.")
    if language == String("ru"):
        return String("Какой день недели ") + iso_text + String("? (1=Пн … 7=Вс) Ответьте только числом.")
    if language == String("ar"):
        return String("ما هو يوم الأسبوع لـ ") + iso_text + String("؟ (1=الإثنين … 7=الأحد) أجب برقم فقط.")
    if language == String("hi"):
        return iso_text + String(" कौन सा दिन है? (1=सोमवार … 7=रविवार) केवल संख्या में उत्तर दें।")
    if language == String("sw"):
        return iso_text + String(" ni siku gani ya juma? (1=Jumatatu … 7=Jumapili) Jibu kwa nambari tu.")
    raise Error("_format_day_of_week_question: unsupported language")


def _format_days_between_question(
    iso_a: String, iso_b: String, language: String
) raises -> String:
    if language == String("en"):
        return String("How many days between ") + iso_a + String(" and ") + iso_b + String("? Answer with a number only.")
    if language == String("ko"):
        return iso_a + String("와 ") + iso_b + String(" 사이는 며칠인가요? 숫자만 답하세요.")
    if language == String("ja"):
        return iso_a + String(" と ") + iso_b + String(" の間は何日ですか? 数字のみで答えてください。")
    if language == String("zh"):
        return iso_a + String(" 和 ") + iso_b + String(" 之间相差多少天? 只回答数字。")
    if language == String("es"):
        return String("¿Cuántos días hay entre ") + iso_a + String(" y ") + iso_b + String("? Responda solo con un número.")
    if language == String("fr"):
        return String("Combien de jours entre ") + iso_a + String(" et ") + iso_b + String(" ? Répondez par un nombre.")
    if language == String("de"):
        return String("Wie viele Tage liegen zwischen ") + iso_a + String(" und ") + iso_b + String("? Antworten Sie nur mit einer Zahl.")
    if language == String("ru"):
        return String("Сколько дней между ") + iso_a + String(" и ") + iso_b + String("? Ответьте только числом.")
    if language == String("ar"):
        return String("كم يومًا بين ") + iso_a + String(" و ") + iso_b + String("؟ أجب برقم فقط.")
    if language == String("hi"):
        return iso_a + String(" और ") + iso_b + String(" के बीच कितने दिन हैं? केवल संख्या में उत्तर दें।")
    if language == String("sw"):
        return String("Ni siku ngapi kati ya ") + iso_a + String(" na ") + iso_b + String("? Jibu kwa nambari tu.")
    raise Error("_format_days_between_question: unsupported language")


def _format_days_in_month_question(
    year: Int, month: Int, language: String
) raises -> String:
    var year_text = String(year)
    var month_text = String(month)
    if language == String("en"):
        return String("How many days are in month ") + month_text + String(" of year ") + year_text + String("? Answer with a number only.")
    if language == String("ko"):
        return year_text + String("년 ") + month_text + String("월은 며칠까지 있나요? 숫자만 답하세요.")
    if language == String("ja"):
        return year_text + String(" 年 ") + month_text + String(" 月は何日までありますか? 数字のみで答えてください。")
    if language == String("zh"):
        return year_text + String(" 年 ") + month_text + String(" 月有多少天? 只回答数字。")
    if language == String("es"):
        return String("¿Cuántos días tiene el mes ") + month_text + String(" del año ") + year_text + String("? Responda solo con un número.")
    if language == String("fr"):
        return String("Combien de jours a le mois ") + month_text + String(" de l'année ") + year_text + String(" ? Répondez par un nombre.")
    if language == String("de"):
        return String("Wie viele Tage hat Monat ") + month_text + String(" im Jahr ") + year_text + String("? Antworten Sie nur mit einer Zahl.")
    if language == String("ru"):
        return String("Сколько дней в месяце ") + month_text + String(" года ") + year_text + String("? Ответьте только числом.")
    if language == String("ar"):
        return String("كم يومًا في شهر ") + month_text + String(" من عام ") + year_text + String("؟ أجب برقم فقط.")
    if language == String("hi"):
        return year_text + String(" वर्ष के ") + month_text + String(" महीने में कितने दिन होते हैं? केवल संख्या में उत्तर दें।")
    if language == String("sw"):
        return String("Mwezi wa ") + month_text + String(" mwaka wa ") + year_text + String(" una siku ngapi? Jibu kwa nambari tu.")
    raise Error("_format_days_in_month_question: unsupported language")


def generate_leap_year_example(language: String) raises -> VerifiableExample:
    var year = Int(random_si64(1800, 2400))
    var answer = String("yes") if is_leap_year(year) else String("no")
    var question = _format_leap_year_question(year, language)
    return VerifiableExample(question, answer)


def generate_day_of_week_example(language: String) raises -> VerifiableExample:
    var date = _pick_random_date()
    var iso_text = format_iso_date(date)
    var weekday = day_of_week_iso(date)
    var question = _format_day_of_week_question(iso_text, language)
    return VerifiableExample(question, String(weekday))


def generate_days_between_example(
    language: String,
) raises -> VerifiableExample:
    var left = _pick_random_date()
    var right = _pick_random_date()
    var difference = days_between_dates(left, right)
    var question = _format_days_between_question(
        format_iso_date(left), format_iso_date(right), language
    )
    return VerifiableExample(question, String(difference))


def generate_days_in_month_example(
    language: String,
) raises -> VerifiableExample:
    var year = Int(random_si64(1900, 2100))
    var month = Int(random_si64(1, 12))
    var answer = days_in_month(year, month)
    var question = _format_days_in_month_question(year, month, language)
    return VerifiableExample(question, String(answer))


def generate_random_multilingual_localized_date_example() raises -> VerifiableExample:
    var language = _pick_random_language_code()
    return generate_localized_date_example(language)


def generate_random_multilingual_zero_pad_example() raises -> VerifiableExample:
    var language = _pick_random_language_code()
    return generate_zero_pad_example(language)


def _pick_line_count() raises -> Int:
    return Int(random_si64(2, 4))


def _pick_random_words(word_bank: List[String], count: Int) raises -> List[String]:
    var picked = List[String]()
    for _ in range(count):
        picked.append(_pick_random_word(word_bank))
    return picked^


def _syllable_counts_to_pattern_string(counts: List[Int]) -> String:
    var result = String("")
    for count_index in range(len(counts)):
        if count_index > 0:
            result += String(",")
        result += String(counts[count_index])
    return result


def generate_korean_syllable_pattern_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var line_count = _pick_line_count()
    var lines = _pick_random_words(word_bank, line_count)
    var syllable_counts = List[Int]()
    for line_index in range(line_count):
        syllable_counts.append(count_hangul_syllables(lines[line_index]))
    var answer = _syllable_counts_to_pattern_string(syllable_counts)
    var text = _join_with_newlines(lines^)
    var question = (
        String("다음 텍스트의 줄마다 한글 음절 수를 쉼표로 구분해 답하세요:\n")
        + text
    )
    return VerifiableExample(question, answer)


def generate_japanese_morae_pattern_example(
    hiragana_bank: List[String],
    katakana_bank: List[String],
) raises -> VerifiableExample:
    var line_count = _pick_line_count()
    var lines = List[String]()
    for _ in range(line_count):
        var use_hiragana = Int(random_si64(0, 1)) == 0
        var picked = (
            _pick_random_word(hiragana_bank) if use_hiragana
            else _pick_random_word(katakana_bank)
        )
        lines.append(picked)
    var mora_counts = List[Int]()
    for line_index in range(line_count):
        mora_counts.append(count_japanese_morae(lines[line_index]))
    var answer = _syllable_counts_to_pattern_string(mora_counts)
    var text = _join_with_newlines(lines^)
    var question = (
        String("次のテキストの各行のモーラ数をコンマ区切りで答えてください:\n")
        + text
    )
    return VerifiableExample(question, answer)


def _pick_random_haiku(haiku_bank: List[CuratedHaiku]) raises -> CuratedHaiku:
    var last_index = len(haiku_bank) - 1
    var picked_index = Int(random_si64(0, Int64(last_index)))
    return haiku_bank[picked_index].copy()


def generate_haiku_morae_pattern_example(
    haiku_bank: List[CuratedHaiku],
) raises -> VerifiableExample:
    var haiku = _pick_random_haiku(haiku_bank)
    var answer = (
        String(haiku.line1_morae) + String(",")
        + String(haiku.line2_morae) + String(",")
        + String(haiku.line3_morae)
    )
    var question = (
        String("次の俳句の各行のモーラ数をコンマ区切りで答えてください:\n")
        + haiku.full_text
    )
    return VerifiableExample(question, answer)


def generate_haiku_is_traditional_example(
    haiku_bank: List[CuratedHaiku],
) raises -> VerifiableExample:
    var haiku = _pick_random_haiku(haiku_bank)
    var answer = (
        String("yes") if haiku.is_traditional_five_seven_five() else String("no")
    )
    var question = (
        String("この俳句は伝統的な5-7-5形式ですか? 'yes'か'no'で答えてください:\n")
        + haiku.full_text
    )
    return VerifiableExample(question, answer)


def generate_haiku_furigana_example(
    haiku_bank: List[CuratedHaiku],
) raises -> VerifiableExample:
    var haiku = _pick_random_haiku(haiku_bank)
    var question = (
        String("次の俳句にふりがなをつけてください (全てひらがなで、改行はそのまま):\n")
        + haiku.full_text
    )
    return VerifiableExample(question, haiku.full_furigana())


def _pick_kanji_with_nonempty_japanese(
    table: CjkReadingsTable,
) raises -> CjkReading:
    var last_index = table.size() - 1
    for _ in range(32):
        var picked_index = Int(random_si64(0, Int64(last_index)))
        var entry = table.entries[picked_index].copy()
        if len(entry.japanese.as_bytes()) > 0:
            return entry^
    raise Error("_pick_kanji_with_nonempty_japanese: exhausted retries")


def _pick_kanji_with_nonempty_mandarin(
    table: CjkReadingsTable,
) raises -> CjkReading:
    var last_index = table.size() - 1
    for _ in range(32):
        var picked_index = Int(random_si64(0, Int64(last_index)))
        var entry = table.entries[picked_index].copy()
        if len(entry.mandarin.as_bytes()) > 0:
            return entry^
    raise Error("_pick_kanji_with_nonempty_mandarin: exhausted retries")


def generate_kanji_japanese_reading_example(
    table: CjkReadingsTable,
) raises -> VerifiableExample:
    var entry = _pick_kanji_with_nonempty_japanese(table)
    var kanji_text = String(chr(entry.codepoint))
    var question = (
        String("「") + kanji_text
        + String("」の日本語の読みは? (音読み+訓読みを空白区切りで)")
    )
    return VerifiableExample(question, entry.japanese)


def generate_kanji_mandarin_reading_example(
    table: CjkReadingsTable,
) raises -> VerifiableExample:
    var entry = _pick_kanji_with_nonempty_mandarin(table)
    var kanji_text = String(chr(entry.codepoint))
    var question = (
        String("'") + kanji_text + String("'的普通话拼音是什么?")
    )
    return VerifiableExample(question, entry.mandarin)


def generate_kanji_hangul_reading_example(
    table: CjkReadingsTable,
) raises -> VerifiableExample:
    var last_index = table.size() - 1
    for _ in range(32):
        var picked_index = Int(random_si64(0, Int64(last_index)))
        var entry = table.entries[picked_index].copy()
        if len(entry.hangul.as_bytes()) > 0:
            var kanji_text = String(chr(entry.codepoint))
            var question = (
                String("'") + kanji_text + String("'의 한자음은?")
            )
            return VerifiableExample(question, entry.hangul)
    raise Error("generate_kanji_hangul_reading_example: exhausted retries")


def generate_kanji_stroke_count_example(
    table: CjkReadingsTable,
) raises -> VerifiableExample:
    var last_index = table.size() - 1
    for _ in range(32):
        var picked_index = Int(random_si64(0, Int64(last_index)))
        var entry = table.entries[picked_index].copy()
        if entry.strokes > 0:
            var kanji_text = String(chr(entry.codepoint))
            var question = (
                String("「") + kanji_text
                + String("」の総画数は? (数字のみで答えてください)")
            )
            return VerifiableExample(question, String(entry.strokes))
    raise Error("generate_kanji_stroke_count_example: exhausted retries")


def generate_acrostic_extraction_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var line_count = _pick_line_count()
    var lines = _pick_random_words(word_bank, line_count)
    var acrostic = String("")
    for line_index in range(line_count):
        var first_cp = first_codepoint_of_text(lines[line_index])
        acrostic += chr(first_cp)
    var text = _join_with_newlines(lines^)
    var question = (
        String("What do the first characters of each line spell? Answer with the ")
        + String("concatenation only.\n") + text
    )
    return VerifiableExample(question, acrostic)


def default_european_word_bank() -> List[String]:
    var bank = List[String]()
    bank.append(String("niño"))
    bank.append(String("mañana"))
    bank.append(String("corazón"))
    bank.append(String("señor"))
    bank.append(String("año"))
    bank.append(String("café"))
    bank.append(String("naïve"))
    bank.append(String("être"))
    bank.append(String("château"))
    bank.append(String("garçon"))
    bank.append(String("fête"))
    bank.append(String("œuvre"))
    bank.append(String("über"))
    bank.append(String("schön"))
    bank.append(String("straße"))
    bank.append(String("fröhlich"))
    bank.append(String("groß"))
    bank.append(String("müde"))
    return bank^


def generate_strip_diacritics_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var stripped = strip_diacritics(word)
    var question = (
        String("Remove diacritics from '") + word
        + String("'. Answer with the ASCII form only.")
    )
    return VerifiableExample(question, stripped)


def generate_french_elision_example(
    short_word_bank: List[String],
    noun_bank: List[String],
) raises -> VerifiableExample:
    var short_word = _pick_random_word(short_word_bank)
    var noun = _pick_random_word(noun_bank)
    var elided = elide_short_word(short_word, noun)
    var question = (
        String("Combinez '") + short_word + String("' et '") + noun
        + String("' avec l'élision correcte. Donnez uniquement la forme résultante.")
    )
    return VerifiableExample(question, elided)


def generate_diacritic_count_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var diacritic_count = count_diacritics(word)
    var question = (
        String("How many accented letters are in '") + word
        + String("'? Answer with a number only.")
    )
    return VerifiableExample(question, String(diacritic_count))


def default_russian_word_bank() -> List[String]:
    var bank = List[String]()
    bank.append(String("привет"))
    bank.append(String("мир"))
    bank.append(String("дом"))
    bank.append(String("друг"))
    bank.append(String("школа"))
    bank.append(String("вода"))
    bank.append(String("солнце"))
    bank.append(String("луна"))
    bank.append(String("собака"))
    bank.append(String("кошка"))
    bank.append(String("книга"))
    bank.append(String("окно"))
    bank.append(String("дверь"))
    bank.append(String("ёлка"))
    bank.append(String("молоко"))
    return bank^


def generate_russian_vowel_count_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var vowel_count = count_russian_vowels(word)
    var question = (
        String("Сколько гласных букв в слове '") + word
        + String("'? Ответьте только числом.")
    )
    return VerifiableExample(question, String(vowel_count))


def generate_russian_to_uppercase_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var converted = convert_cyrillic_to_uppercase(word)
    var question = (
        String("Переведите '") + word
        + String("' в верхний регистр.")
    )
    return VerifiableExample(question, converted)


def generate_russian_to_lowercase_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var uppercase_word = convert_cyrillic_to_uppercase(word)
    var converted = convert_cyrillic_to_lowercase(uppercase_word)
    var question = (
        String("Переведите '") + uppercase_word
        + String("' в нижний регистр.")
    )
    return VerifiableExample(question, converted)


def default_hiragana_word_bank() -> List[String]:
    var bank = List[String]()
    bank.append(String("あり"))
    bank.append(String("はな"))
    bank.append(String("さくら"))
    bank.append(String("いぬ"))
    bank.append(String("ねこ"))
    bank.append(String("やま"))
    bank.append(String("みず"))
    bank.append(String("つき"))
    bank.append(String("とり"))
    bank.append(String("ほん"))
    bank.append(String("くも"))
    bank.append(String("ひと"))
    bank.append(String("そら"))
    bank.append(String("うみ"))
    bank.append(String("はる"))
    return bank^


def default_katakana_word_bank() -> List[String]:
    var bank = List[String]()
    bank.append(String("テスト"))
    bank.append(String("ピアノ"))
    bank.append(String("カメラ"))
    bank.append(String("パン"))
    bank.append(String("ケーキ"))
    bank.append(String("ボタン"))
    bank.append(String("カード"))
    bank.append(String("メール"))
    bank.append(String("ノート"))
    bank.append(String("コップ"))
    bank.append(String("ラジオ"))
    bank.append(String("サラダ"))
    return bank^


def generate_hiragana_to_katakana_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var converted = convert_hiragana_to_katakana(word)
    var question = (
        String("'") + word + String("'をカタカナに変換してください。")
    )
    return VerifiableExample(question, converted)


def default_dakuten_capable_hiragana_bank() -> List[String]:
    var bank = List[String]()
    # K-row
    bank.append(String("か"))
    bank.append(String("き"))
    bank.append(String("く"))
    bank.append(String("け"))
    bank.append(String("こ"))
    # S-row
    bank.append(String("さ"))
    bank.append(String("し"))
    bank.append(String("す"))
    bank.append(String("せ"))
    bank.append(String("そ"))
    # T-row
    bank.append(String("た"))
    bank.append(String("ち"))
    bank.append(String("つ"))
    bank.append(String("て"))
    bank.append(String("と"))
    # H-row
    bank.append(String("は"))
    bank.append(String("ひ"))
    bank.append(String("ふ"))
    bank.append(String("へ"))
    bank.append(String("ほ"))
    return bank^


def default_handakuten_capable_hiragana_bank() -> List[String]:
    var bank = List[String]()
    bank.append(String("は"))
    bank.append(String("ひ"))
    bank.append(String("ふ"))
    bank.append(String("へ"))
    bank.append(String("ほ"))
    return bank^


def generate_add_dakuten_example(
    kana_bank: List[String],
) raises -> VerifiableExample:
    var kana = _pick_random_word(kana_bank)
    var bytes = kana.as_bytes()
    var decoded = _decode_utf8_codepoint(kana, 0)
    var voiced_codepoint = add_dakuten_codepoint(decoded.codepoint)
    var answer = String(chr(voiced_codepoint))
    var question = (
        String("「") + kana
        + String("」に濁点をつけてください。結果のひらがな一文字だけを答えてください。")
    )
    return VerifiableExample(question, answer)


def generate_add_handakuten_example(
    kana_bank: List[String],
) raises -> VerifiableExample:
    var kana = _pick_random_word(kana_bank)
    var decoded = _decode_utf8_codepoint(kana, 0)
    var p_voiced_codepoint = add_handakuten_codepoint(decoded.codepoint)
    var answer = String(chr(p_voiced_codepoint))
    var question = (
        String("「") + kana
        + String("」に半濁点をつけてください。結果のひらがな一文字だけを答えてください。")
    )
    return VerifiableExample(question, answer)


def generate_katakana_to_hiragana_example(word_bank: List[String]) raises -> VerifiableExample:
    var word = _pick_random_word(word_bank)
    var converted = convert_katakana_to_hiragana(word)
    var question = (
        String("'") + word + String("'をひらがなに変換してください。")
    )
    return VerifiableExample(question, converted)


def generate_random_example(word_bank: List[String]) raises -> VerifiableExample:
    var task_kind = Int(random_si64(0, Int64(TaskKindCount - 1)))
    if task_kind == TaskKindCharCount:
        return generate_char_count_example(word_bank)
    if task_kind == TaskKindLength:
        return generate_length_example(word_bank)
    if task_kind == TaskKindRepeat:
        return generate_repeat_example(word_bank)
    if task_kind == TaskKindReverse:
        return generate_reverse_example(word_bank)
    if task_kind == TaskKindPosition:
        return generate_position_example(word_bank)
    if task_kind == TaskKindSubstringCount:
        return generate_substring_count_example(word_bank)
    if task_kind == TaskKindReplace:
        return generate_replace_example(word_bank)
    if task_kind == TaskKindUniqueCharacters:
        return generate_unique_characters_example(word_bank)
    if task_kind == TaskKindPalindromeCheck:
        return generate_palindrome_check_example(word_bank)
    if task_kind == TaskKindSortCharacters:
        return generate_sort_characters_example(word_bank)
    if task_kind == TaskKindFirstOccurrence:
        return generate_first_occurrence_example(word_bank)
    if task_kind == TaskKindToUppercase:
        return generate_to_uppercase_example(word_bank)
    if task_kind == TaskKindToLowercase:
        return generate_to_lowercase_example(word_bank)
    if task_kind == TaskKindIsIsogram:
        return generate_is_isogram_example(word_bank)
    if task_kind == TaskKindContainsSubstring:
        return generate_contains_substring_example(word_bank)
    if task_kind == TaskKindAvoidsLetter:
        return generate_avoids_letter_example(word_bank)
    if task_kind == TaskKindStartsWith:
        return generate_starts_with_example(word_bank)
    if task_kind == TaskKindEndsWith:
        return generate_ends_with_example(word_bank)
    if task_kind == TaskKindNonsenseCharCount:
        return generate_nonsense_char_count_example()
    return generate_perturbed_char_count_example(word_bank)


def generate_random_korean_example(word_bank: List[String]) raises -> VerifiableExample:
    var task_kind = Int(random_si64(0, Int64(KoreanTaskKindCount - 1)))
    if task_kind == KoreanTaskKindHasBatchim:
        return generate_has_batchim_example(word_bank)
    if task_kind == KoreanTaskKindChoseongExtraction:
        return generate_choseong_extraction_example(word_bank)
    if task_kind == KoreanTaskKindJungseongExtraction:
        return generate_jungseong_extraction_example(word_bank)
    if task_kind == KoreanTaskKindJamoCount:
        return generate_jamo_count_example(word_bank)
    return generate_korean_particle_example(word_bank)


def generate_random_japanese_example(
    hiragana_bank: List[String],
    katakana_bank: List[String],
) raises -> VerifiableExample:
    var task_kind = Int(random_si64(0, Int64(JapaneseTaskKindCount - 1)))
    if task_kind == JapaneseTaskKindHiraganaToKatakana:
        return generate_hiragana_to_katakana_example(hiragana_bank)
    return generate_katakana_to_hiragana_example(katakana_bank)


def generate_random_russian_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var task_kind = Int(random_si64(0, Int64(RussianTaskKindCount - 1)))
    if task_kind == RussianTaskKindVowelCount:
        return generate_russian_vowel_count_example(word_bank)
    if task_kind == RussianTaskKindToUppercase:
        return generate_russian_to_uppercase_example(word_bank)
    return generate_russian_to_lowercase_example(word_bank)


comptime LanguageChoiceAscii = 0
comptime LanguageChoiceKorean = 1
comptime LanguageChoiceJapanese = 2
comptime LanguageChoiceRussian = 3
comptime LanguageChoiceEuropean = 4
comptime LanguageChoiceChinese = 5
comptime LanguageChoiceArabic = 6
comptime LanguageChoiceHindi = 7
comptime LanguageChoiceSwahili = 8
comptime LanguageChoiceCount = 9


def generate_random_european_example(
    word_bank: List[String],
) raises -> VerifiableExample:
    var task_kind = Int(random_si64(0, Int64(EuropeanTaskKindCount - 1)))
    if task_kind == EuropeanTaskKindStripDiacritics:
        return generate_strip_diacritics_example(word_bank)
    return generate_diacritic_count_example(word_bank)


def generate_random_multilingual_example(
    ascii_bank: List[String],
    korean_bank: List[String],
    hiragana_bank: List[String],
    katakana_bank: List[String],
    russian_bank: List[String],
    european_bank: List[String],
    chinese_bank: List[String],
    arabic_bank: List[String],
    hindi_bank: List[String],
    swahili_bank: List[String],
) raises -> VerifiableExample:
    var language_choice = Int(random_si64(0, Int64(LanguageChoiceCount - 1)))
    if language_choice == LanguageChoiceAscii:
        return generate_random_example(ascii_bank)
    if language_choice == LanguageChoiceKorean:
        return generate_random_korean_example(korean_bank)
    if language_choice == LanguageChoiceJapanese:
        return generate_random_japanese_example(hiragana_bank, katakana_bank)
    if language_choice == LanguageChoiceRussian:
        return generate_random_russian_example(russian_bank)
    if language_choice == LanguageChoiceEuropean:
        return generate_random_european_example(european_bank)
    if language_choice == LanguageChoiceChinese:
        return generate_cjk_count_example(chinese_bank)
    if language_choice == LanguageChoiceArabic:
        return generate_strip_harakat_example(arabic_bank)
    if language_choice == LanguageChoiceHindi:
        return generate_devanagari_letter_count_example(hindi_bank)
    return generate_random_example(swahili_bank)
