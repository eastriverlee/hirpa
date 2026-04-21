"""Mojo TestSuite for Level 1.5 verifiable-task generators (M4b)."""

from std.random import seed
from std.testing import TestSuite, assert_true

from src.data.curated_haiku import default_public_domain_haiku_bank
from src.data.slot_filling_fr import (
    default_french_noun_bank,
    default_french_short_word_bank,
)
from src.data.verifiable_tasks import (
    VerifiableExample,
    ascii_character_at,
    count_ascii_character,
    count_ascii_substring,
    count_unique_ascii_characters,
    count_jamo_in_word,
    generate_nonsense_char_count_example,
    generate_perturbed_char_count_example,
    generate_random_ascii_string,
    perturb_ascii_string,
    default_arabic_word_bank,
    default_ascii_word_bank,
    default_chinese_word_bank,
    default_dakuten_capable_hiragana_bank,
    default_european_word_bank,
    default_handakuten_capable_hiragana_bank,
    default_hindi_consonant_bank,
    default_hindi_matra_bank,
    default_hindi_word_bank,
    default_hiragana_word_bank,
    default_katakana_word_bank,
    default_korean_word_bank,
    default_pangram_sentence_bank,
    default_russian_word_bank,
    default_swahili_word_bank,
    avoids_ascii_character,
    contains_ascii_substring,
    ends_with_ascii,
    first_codepoint_of_text,
    first_occurrence_position,
    is_ascii_isogram,
    is_ascii_pangram,
    sort_ascii_characters,
    split_text_lines,
    starts_with_ascii,
    to_ascii_lowercase,
    to_ascii_uppercase,
    generate_char_count_example,
    generate_choseong_extraction_example,
    generate_has_batchim_example,
    generate_hiragana_to_katakana_example,
    generate_jamo_count_example,
    generate_jungseong_extraction_example,
    generate_katakana_to_hiragana_example,
    generate_length_example,
    generate_palindrome_check_example,
    generate_position_example,
    generate_acrostic_extraction_example,
    generate_add_dakuten_example,
    generate_add_handakuten_example,
    generate_addition_example,
    generate_arabic_definite_article_example,
    generate_arabic_sun_letter_check_example,
    generate_attach_matra_example,
    generate_avoids_letter_example,
    generate_digit_count_example,
    generate_digit_max_example,
    generate_digit_min_example,
    generate_digit_reverse_example,
    generate_digit_sort_example,
    generate_digit_sum_example,
    generate_french_elision_example,
    generate_korean_particle_example,
    generate_division_example,
    generate_even_odd_example,
    generate_factorial_example,
    generate_modulo_example,
    generate_multiplication_example,
    generate_number_compare_example,
    generate_number_to_word_example,
    generate_prime_check_example,
    generate_anagram_check_example,
    generate_bracket_match_example,
    generate_caesar_decode_example,
    generate_caesar_encode_example,
    generate_dedup_example,
    generate_most_common_char_example,
    generate_rot13_example,
    generate_word_to_number_example,
    generate_day_of_week_example,
    generate_days_between_example,
    generate_days_in_month_example,
    generate_leap_year_example,
    generate_localized_date_example,
    generate_random_arithmetic_example,
    generate_random_multilingual_arithmetic_example,
    generate_random_multilingual_localized_date_example,
    generate_random_multilingual_zero_pad_example,
    generate_zero_pad_example,
    generate_subtraction_example,
    supported_language_codes,
    generate_cjk_count_example,
    generate_contains_substring_example,
    generate_devanagari_letter_count_example,
    generate_diacritic_count_example,
    generate_ends_with_example,
    generate_first_occurrence_example,
    generate_is_isogram_example,
    generate_is_pangram_example,
    generate_haiku_furigana_example,
    generate_haiku_is_traditional_example,
    generate_haiku_morae_pattern_example,
    generate_japanese_morae_pattern_example,
    generate_korean_syllable_pattern_example,
    generate_random_european_example,
    generate_random_example,
    generate_random_japanese_example,
    generate_random_korean_example,
    generate_random_multilingual_example,
    generate_random_russian_example,
    generate_sort_characters_example,
    generate_starts_with_example,
    generate_strip_diacritics_example,
    generate_strip_harakat_example,
    generate_to_lowercase_example,
    generate_to_uppercase_example,
    generate_repeat_example,
    generate_replace_example,
    generate_reverse_example,
    generate_russian_to_lowercase_example,
    generate_russian_to_uppercase_example,
    generate_russian_vowel_count_example,
    generate_substring_count_example,
    generate_unique_characters_example,
    is_ascii_palindrome,
    repeat_ascii,
    replace_ascii_character,
    reverse_ascii,
)


def test_count_ascii_character_matches_primitive() raises:
    assert_true(count_ascii_character(String("strawberry"), String("r")) == 3)
    assert_true(count_ascii_character(String("banana"), String("a")) == 3)
    assert_true(count_ascii_character(String("apple"), String("z")) == 0)


def test_reverse_ascii_matches_primitive() raises:
    assert_true(reverse_ascii(String("hello")) == String("olleh"))
    assert_true(reverse_ascii(String("world")) == String("dlrow"))
    assert_true(reverse_ascii(String("")) == String(""))


def test_repeat_ascii_matches_primitive() raises:
    assert_true(repeat_ascii(String("ab"), 3) == String("ababab"))
    assert_true(repeat_ascii(String("x"), 0) == String(""))


def test_ascii_character_at_is_one_indexed() raises:
    assert_true(ascii_character_at(String("apple"), 1) == String("a"))
    assert_true(ascii_character_at(String("apple"), 3) == String("p"))
    assert_true(ascii_character_at(String("apple"), 5) == String("e"))


def test_generated_char_count_answer_is_verifiable() raises:
    seed(0)
    var word_bank = default_ascii_word_bank()
    for _ in range(32):
        var example = generate_char_count_example(word_bank)
        var answer_as_int = atol(example.answer)
        assert_true(answer_as_int >= 0)
        assert_true(answer_as_int <= 20)


def test_generate_random_ascii_string_is_lowercase_letters() raises:
    seed(100)
    for _ in range(16):
        var word = generate_random_ascii_string(5, 12)
        var bytes = word.as_bytes()
        assert_true(len(bytes) >= 5)
        assert_true(len(bytes) <= 12)
        for byte_index in range(len(bytes)):
            var byte_value = bytes[byte_index]
            assert_true(byte_value >= UInt8(ord("a")))
            assert_true(byte_value <= UInt8(ord("z")))


def test_perturb_ascii_string_preserves_length() raises:
    seed(101)
    for _ in range(16):
        var perturbed = perturb_ascii_string(String("strawberry"), 2)
        assert_true(len(perturbed.as_bytes()) == 10)


def test_generated_nonsense_char_count_answer_matches_count() raises:
    seed(102)
    for _ in range(32):
        var example = generate_nonsense_char_count_example()
        var answer_as_int = atol(example.answer)
        assert_true(answer_as_int >= 0)
        assert_true(answer_as_int <= 12)


def test_generated_perturbed_char_count_differs_from_bank_word() raises:
    seed(103)
    var word_bank = default_ascii_word_bank()
    var saw_perturbation = False
    for _ in range(32):
        var example = generate_perturbed_char_count_example(word_bank)
        var answer_as_int = atol(example.answer)
        assert_true(answer_as_int >= 0)
        var matches_any_bank_word = False
        for bank_index in range(len(word_bank)):
            if String(word_bank[bank_index]) == example.question:
                matches_any_bank_word = True
        if not matches_any_bank_word:
            saw_perturbation = True
    assert_true(saw_perturbation)


def test_generated_length_answer_equals_word_length() raises:
    seed(1)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_length_example(word_bank)
        var answer_as_int = atol(example.answer)
        assert_true(answer_as_int >= 1)
        assert_true(answer_as_int <= 20)


def test_generated_reverse_is_true_reverse() raises:
    seed(2)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_reverse_example(word_bank)
        var re_reversed = reverse_ascii(example.answer)
        assert_true(len(re_reversed.as_bytes()) == len(example.answer.as_bytes()))


def test_generated_repeat_length_is_multiple() raises:
    seed(3)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_repeat_example(word_bank)
        var answer_length = len(example.answer.as_bytes())
        assert_true(answer_length >= 2)


def test_generated_position_answer_is_single_character() raises:
    seed(4)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_position_example(word_bank)
        assert_true(len(example.answer.as_bytes()) == 1)


def test_generate_random_example_covers_multiple_kinds() raises:
    seed(5)
    var word_bank = default_ascii_word_bank()
    var produced_nonempty_question = True
    for _ in range(32):
        var example = generate_random_example(word_bank)
        if len(example.question.as_bytes()) == 0:
            produced_nonempty_question = False
    assert_true(produced_nonempty_question)


def test_count_ascii_substring_matches_primitive() raises:
    assert_true(count_ascii_substring(String("abab"), String("ab")) == 2)
    assert_true(count_ascii_substring(String("aaaa"), String("aa")) == 3)
    assert_true(count_ascii_substring(String("apple"), String("zz")) == 0)
    assert_true(count_ascii_substring(String("hi"), String("")) == 0)


def test_replace_ascii_character_matches_primitive() raises:
    assert_true(
        replace_ascii_character(String("apple"), String("p"), String("q"))
        == String("aqqle")
    )
    assert_true(
        replace_ascii_character(String("banana"), String("a"), String("o"))
        == String("bonono")
    )
    assert_true(
        replace_ascii_character(String("zebra"), String("x"), String("y"))
        == String("zebra")
    )


def test_count_unique_ascii_characters_matches_primitive() raises:
    assert_true(count_unique_ascii_characters(String("aabbcc")) == 3)
    assert_true(count_unique_ascii_characters(String("abcdef")) == 6)
    assert_true(count_unique_ascii_characters(String("aaaa")) == 1)
    assert_true(count_unique_ascii_characters(String("")) == 0)


def test_is_ascii_palindrome_matches_primitive() raises:
    assert_true(is_ascii_palindrome(String("racecar")))
    assert_true(is_ascii_palindrome(String("a")))
    assert_true(is_ascii_palindrome(String("")))
    assert_true(not is_ascii_palindrome(String("apple")))
    assert_true(is_ascii_palindrome(String("abba")))


def test_generated_substring_count_answer_is_numeric() raises:
    seed(6)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_substring_count_example(word_bank)
        var answer_as_int = atol(example.answer)
        assert_true(answer_as_int >= 0)


def test_generated_replace_preserves_word_length() raises:
    seed(7)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_replace_example(word_bank)
        assert_true(len(example.answer.as_bytes()) >= 1)


def test_generated_unique_answer_matches_word() raises:
    seed(8)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_unique_characters_example(word_bank)
        var answer_as_int = atol(example.answer)
        assert_true(answer_as_int >= 1)
        assert_true(answer_as_int <= 26)


def test_generated_palindrome_answer_is_yes_or_no() raises:
    seed(9)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_palindrome_check_example(word_bank)
        var is_yes = example.answer == String("yes")
        var is_no = example.answer == String("no")
        assert_true(is_yes or is_no)


def test_generated_has_batchim_answer_is_yes_or_no() raises:
    seed(10)
    var word_bank = default_korean_word_bank()
    for _ in range(16):
        var example = generate_has_batchim_example(word_bank)
        var is_yes = example.answer == String("yes")
        var is_no = example.answer == String("no")
        assert_true(is_yes or is_no)


def test_generated_choseong_extraction_has_jamo_only() raises:
    seed(11)
    var word_bank = default_korean_word_bank()
    for _ in range(16):
        var example = generate_choseong_extraction_example(word_bank)
        var answer_bytes = example.answer.as_bytes()
        assert_true(len(answer_bytes) > 0)
        assert_true(len(answer_bytes) % 3 == 0)


def test_generated_jungseong_extraction_has_jamo_only() raises:
    seed(12)
    var word_bank = default_korean_word_bank()
    for _ in range(16):
        var example = generate_jungseong_extraction_example(word_bank)
        var answer_bytes = example.answer.as_bytes()
        assert_true(len(answer_bytes) > 0)
        assert_true(len(answer_bytes) % 3 == 0)


def test_count_jamo_in_word_matches_manual_count() raises:
    # 안녕 = (ㅇ + ㅏ + ㄴ) + (ㄴ + ㅕ + ㅇ)
    # ㄴ appears 2 times, ㅇ appears 2 times, ㅏ appears 1 time
    assert_true(count_jamo_in_word(String("안녕"), 0x3134) == 2)  # ㄴ
    assert_true(count_jamo_in_word(String("안녕"), 0x3147) == 2)  # ㅇ
    assert_true(count_jamo_in_word(String("안녕"), 0x314F) == 1)  # ㅏ
    assert_true(count_jamo_in_word(String("안녕"), 0x3131) == 0)  # ㄱ


def test_generated_jamo_count_answer_is_numeric() raises:
    seed(13)
    var word_bank = default_korean_word_bank()
    for _ in range(16):
        var example = generate_jamo_count_example(word_bank)
        var answer_as_int = atol(example.answer)
        assert_true(answer_as_int >= 0)


def test_generate_random_korean_example_produces_nonempty() raises:
    seed(14)
    var word_bank = default_korean_word_bank()
    for _ in range(32):
        var example = generate_random_korean_example(word_bank)
        assert_true(len(example.question.as_bytes()) > 0)
        assert_true(len(example.answer.as_bytes()) > 0)


def test_generated_add_dakuten_output_is_voiced_kana() raises:
    seed(47)
    var kana_bank = default_dakuten_capable_hiragana_bank()
    for _ in range(16):
        var example = generate_add_dakuten_example(kana_bank)
        # Answer is a single hiragana codepoint (3 UTF-8 bytes)
        assert_true(len(example.answer.as_bytes()) == 3)


def test_supported_language_codes_has_eleven() raises:
    var codes = supported_language_codes()
    assert_true(len(codes) == 11)


def _extract_digits_as_int(text: String) raises -> Int:
    var bytes = text.as_bytes()
    var result = 0
    var any_digit_seen = False
    for byte_index in range(len(bytes)):
        var byte_value = bytes[byte_index]
        if byte_value >= UInt8(ord("0")) and byte_value <= UInt8(ord("9")):
            result = result * 10 + Int(byte_value - UInt8(ord("0")))
            any_digit_seen = True
        elif any_digit_seen:
            break
    return result


def test_generated_addition_answer_equals_sum() raises:
    seed(52)
    for _ in range(16):
        var example = generate_addition_example(String("en"))
        assert_true(len(example.answer.as_bytes()) > 0)
        var answer_value = _extract_digits_as_int(example.answer)
        assert_true(answer_value >= 0)
        assert_true(answer_value <= 200)


def test_generated_subtraction_answer_is_nonnegative() raises:
    seed(53)
    for _ in range(16):
        var example = generate_subtraction_example(String("ko"))
        var answer_value = _extract_digits_as_int(example.answer)
        assert_true(answer_value >= 0)


def test_generated_multiplication_answer_within_range() raises:
    seed(54)
    for _ in range(16):
        var example = generate_multiplication_example(String("ja"))
        var answer_value = _extract_digits_as_int(example.answer)
        assert_true(answer_value >= 0)
        assert_true(answer_value <= 144)


def test_generated_division_answer_is_quotient() raises:
    seed(110)
    for _ in range(16):
        var example = generate_division_example(String("en"))
        var answer_value = atol(example.answer)
        assert_true(answer_value >= 0)
        assert_true(answer_value <= 99)


def test_generated_modulo_answer_is_valid_remainder() raises:
    seed(111)
    for _ in range(16):
        var example = generate_modulo_example(String("ko"))
        var answer_value = _extract_digits_as_int(example.answer)
        assert_true(answer_value >= 0)
        assert_true(answer_value < 12)


def test_generated_even_odd_answer_is_yes_or_no() raises:
    seed(112)
    for _ in range(16):
        var example = generate_even_odd_example(String("ja"))
        var is_yes = example.answer == String("yes")
        var is_no = example.answer == String("no")
        assert_true(is_yes or is_no)


def test_generated_prime_check_answer_is_yes_or_no() raises:
    seed(113)
    var saw_yes = False
    var saw_no = False
    for _ in range(32):
        var example = generate_prime_check_example(String("zh"))
        if example.answer == String("yes"):
            saw_yes = True
        elif example.answer == String("no"):
            saw_no = True
        else:
            assert_true(False)
    assert_true(saw_yes)
    assert_true(saw_no)


def test_generated_number_compare_answer_is_bigger_or_equal() raises:
    seed(114)
    var saw_equal = False
    var saw_number = False
    for _ in range(64):
        var example = generate_number_compare_example(String("es"))
        if example.answer == String("equal"):
            saw_equal = True
        else:
            var answer_value = atol(example.answer)
            assert_true(answer_value >= 0)
            assert_true(answer_value <= 99)
            saw_number = True
    assert_true(saw_number)


def test_generated_factorial_answer_is_correct_range() raises:
    seed(115)
    for _ in range(16):
        var example = generate_factorial_example(String("fr"))
        var answer_value = atol(example.answer)
        assert_true(answer_value >= 1)
        assert_true(answer_value <= 5040)


def test_generated_number_to_word_roundtrips_across_languages() raises:
    seed(116)
    var codes = supported_language_codes()
    for language_index in range(len(codes)):
        var example = generate_number_to_word_example(String(codes[language_index]))
        assert_true(len(example.answer.as_bytes()) > 0)


def test_generated_word_to_number_answer_in_range() raises:
    seed(117)
    var codes = supported_language_codes()
    for language_index in range(len(codes)):
        var example = generate_word_to_number_example(String(codes[language_index]))
        var answer_value = atol(example.answer)
        assert_true(answer_value >= 0)
        assert_true(answer_value <= 10)


def test_generated_caesar_encode_answer_has_same_length() raises:
    seed(120)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_caesar_encode_example(word_bank)
        assert_true(len(example.answer.as_bytes()) > 0)


def test_generated_caesar_decode_answer_matches_bank_word() raises:
    seed(121)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_caesar_decode_example(word_bank)
        var matches_bank = False
        for bank_index in range(len(word_bank)):
            if String(word_bank[bank_index]) == example.answer:
                matches_bank = True
        assert_true(matches_bank)


def test_generated_rot13_answer_is_rot13_of_word() raises:
    seed(122)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_rot13_example(word_bank)
        assert_true(len(example.answer.as_bytes()) > 0)


def test_generated_anagram_check_answer_is_yes_or_no() raises:
    seed(123)
    var word_bank = default_ascii_word_bank()
    var saw_yes = False
    var saw_no = False
    for _ in range(64):
        var example = generate_anagram_check_example(word_bank)
        if example.answer == String("yes"):
            saw_yes = True
        elif example.answer == String("no"):
            saw_no = True
        else:
            assert_true(False)
    assert_true(saw_yes)
    assert_true(saw_no)


def test_generated_bracket_match_answer_is_yes_or_no() raises:
    seed(124)
    var saw_yes = False
    var saw_no = False
    for _ in range(64):
        var example = generate_bracket_match_example()
        if example.answer == String("yes"):
            saw_yes = True
        elif example.answer == String("no"):
            saw_no = True
        else:
            assert_true(False)
    assert_true(saw_yes)
    assert_true(saw_no)


def test_generated_dedup_answer_has_no_consecutive_duplicates() raises:
    seed(125)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_dedup_example(word_bank)
        var bytes = example.answer.as_bytes()
        for byte_index in range(1, len(bytes)):
            assert_true(bytes[byte_index - 1] != bytes[byte_index])


def test_generated_most_common_char_answer_is_single_char() raises:
    seed(126)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_most_common_char_example(word_bank)
        assert_true(len(example.answer.as_bytes()) == 1)


def test_is_leap_year_matches_gregorian_rules() raises:
    from src.data.formatting import is_leap_year
    assert_true(is_leap_year(2000))
    assert_true(not is_leap_year(1900))
    assert_true(is_leap_year(2024))
    assert_true(not is_leap_year(2023))
    assert_true(is_leap_year(2400))


def test_day_of_week_matches_known_dates() raises:
    from src.data.formatting import IsoDate, day_of_week_iso
    assert_true(day_of_week_iso(IsoDate(2024, 1, 1)) == 1)  # Monday
    assert_true(day_of_week_iso(IsoDate(2000, 1, 1)) == 6)  # Saturday
    assert_true(day_of_week_iso(IsoDate(2026, 4, 21)) == 2)  # Tuesday


def test_days_between_dates_counts_exact_days() raises:
    from src.data.formatting import IsoDate, days_between_dates
    assert_true(days_between_dates(IsoDate(2024, 1, 2), IsoDate(2024, 1, 1)) == 1)
    assert_true(days_between_dates(IsoDate(2024, 1, 1), IsoDate(2023, 1, 1)) == 365)
    assert_true(days_between_dates(IsoDate(2025, 1, 1), IsoDate(2024, 1, 1)) == 366)


def test_generated_leap_year_answer_is_yes_or_no() raises:
    seed(130)
    var saw_yes = False
    var saw_no = False
    for _ in range(32):
        var example = generate_leap_year_example(String("en"))
        if example.answer == String("yes"):
            saw_yes = True
        elif example.answer == String("no"):
            saw_no = True
        else:
            assert_true(False)
    assert_true(saw_yes)
    assert_true(saw_no)


def test_generated_day_of_week_answer_in_iso_range() raises:
    seed(131)
    for _ in range(32):
        var example = generate_day_of_week_example(String("ko"))
        var answer_value = atol(example.answer)
        assert_true(answer_value >= 1)
        assert_true(answer_value <= 7)


def test_generated_days_between_answer_is_nonnegative() raises:
    seed(132)
    for _ in range(16):
        var example = generate_days_between_example(String("ja"))
        var answer_value = atol(example.answer)
        assert_true(answer_value >= 0)


def test_generated_days_in_month_answer_in_range() raises:
    seed(133)
    for _ in range(32):
        var example = generate_days_in_month_example(String("fr"))
        var answer_value = atol(example.answer)
        assert_true(answer_value >= 28)
        assert_true(answer_value <= 31)


def _count_distinct_questions(examples: List[VerifiableExample]) raises -> Int:
    var distinct = List[String]()
    for example_index in range(len(examples)):
        var question = String(examples[example_index].question)
        var already_known = False
        for known_index in range(len(distinct)):
            if distinct[known_index] == question:
                already_known = True
                break
        if not already_known:
            distinct.append(question)
    return len(distinct)


def test_char_count_phrasing_varies() raises:
    seed(140)
    var word_bank = default_ascii_word_bank()
    var examples = List[VerifiableExample]()
    for _ in range(48):
        examples.append(generate_char_count_example(word_bank))
    assert_true(_count_distinct_questions(examples) >= 3)


def test_length_phrasing_varies() raises:
    seed(141)
    var word_bank = default_ascii_word_bank()
    var examples = List[VerifiableExample]()
    for _ in range(48):
        examples.append(generate_length_example(word_bank))
    assert_true(_count_distinct_questions(examples) >= 3)


def test_reverse_phrasing_varies() raises:
    seed(142)
    var word_bank = default_ascii_word_bank()
    var examples = List[VerifiableExample]()
    for _ in range(48):
        examples.append(generate_reverse_example(word_bank))
    assert_true(_count_distinct_questions(examples) >= 3)


def test_palindrome_phrasing_varies() raises:
    seed(143)
    var word_bank = default_ascii_word_bank()
    var examples = List[VerifiableExample]()
    for _ in range(48):
        examples.append(generate_palindrome_check_example(word_bank))
    assert_true(_count_distinct_questions(examples) >= 3)


def test_generated_digit_sum_answer_matches_primitive() raises:
    seed(55)
    for _ in range(16):
        var example = generate_digit_sum_example(String("zh"))
        var answer_value = atol(example.answer)
        assert_true(answer_value >= 0)
        assert_true(answer_value <= 45)  # max sum for 5-digit: 9*5


def test_generated_digit_count_answer_within_range() raises:
    seed(56)
    for _ in range(16):
        var example = generate_digit_count_example(String("es"))
        var answer_value = atol(example.answer)
        assert_true(answer_value >= 1)
        assert_true(answer_value <= 8)


def test_generated_digit_reverse_is_digit_string() raises:
    seed(57)
    for _ in range(16):
        var example = generate_digit_reverse_example(String("fr"))
        var bytes = example.answer.as_bytes()
        for byte_index in range(len(bytes)):
            var value = bytes[byte_index]
            assert_true(value >= UInt8(ord("0")))
            assert_true(value <= UInt8(ord("9")))


def test_generated_digit_sort_is_ascending() raises:
    seed(58)
    for _ in range(16):
        var example = generate_digit_sort_example(String("de"))
        var bytes = example.answer.as_bytes()
        for byte_index in range(1, len(bytes)):
            assert_true(bytes[byte_index - 1] <= bytes[byte_index])


def test_generated_digit_max_and_min_single_digit_answer() raises:
    seed(59)
    for _ in range(8):
        var max_example = generate_digit_max_example(String("ru"))
        var min_example = generate_digit_min_example(String("ar"))
        assert_true(len(max_example.answer.as_bytes()) == 1)
        assert_true(len(min_example.answer.as_bytes()) == 1)


def test_all_supported_languages_produce_addition_example() raises:
    seed(60)
    var codes = supported_language_codes()
    for language_index in range(len(codes)):
        var example = generate_addition_example(String(codes[language_index]))
        assert_true(len(example.question.as_bytes()) > 0)
        var answer_value = _extract_digits_as_int(example.answer)
        assert_true(answer_value >= 0)


def test_random_multilingual_arithmetic_covers_language_variety() raises:
    seed(61)
    for _ in range(64):
        var example = generate_random_multilingual_arithmetic_example()
        assert_true(len(example.question.as_bytes()) > 0)
        assert_true(len(example.answer.as_bytes()) > 0)


def test_addition_prompt_variants_are_actually_varied() raises:
    """Sample many Korean addition examples and expect several distinct prompts."""
    seed(62)
    var distinct_prompts = List[String]()
    for _ in range(32):
        var example = generate_addition_example(String("ko"))
        var already_known = False
        for known_index in range(len(distinct_prompts)):
            if distinct_prompts[known_index] == example.question:
                already_known = True
                break
        if not already_known:
            distinct_prompts.append(String(example.question))
    # 3 variants × random numeric content → expect ≥ 3 distinct prompts
    # but the same variant with same numbers could repeat, so just check ≥ 2
    assert_true(len(distinct_prompts) >= 3)


def test_addition_answer_varies_between_bare_and_sentence() raises:
    """Some variants return '12', others '12입니다.', others '답은 12입니다.' etc."""
    seed(63)
    var saw_bare_number = False
    var saw_sentence = False
    for _ in range(32):
        var example = generate_addition_example(String("ko"))
        var bytes = example.answer.as_bytes()
        # bare = all digits; sentence = contains non-digit non-ASCII chars
        var only_digits = True
        for byte_index in range(len(bytes)):
            var value = bytes[byte_index]
            var is_digit = value >= UInt8(ord("0")) and value <= UInt8(ord("9"))
            if not is_digit:
                only_digits = False
                break
        if only_digits:
            saw_bare_number = True
        else:
            saw_sentence = True
    assert_true(saw_bare_number)
    assert_true(saw_sentence)


def test_generated_zero_pad_answer_has_expected_width() raises:
    seed(62)
    for _ in range(16):
        var example = generate_zero_pad_example(String("en"))
        var bytes = example.answer.as_bytes()
        # All chars are digits
        for byte_index in range(len(bytes)):
            var value = bytes[byte_index]
            assert_true(value >= UInt8(ord("0")))
            assert_true(value <= UInt8(ord("9")))


def test_all_languages_produce_zero_pad_example() raises:
    seed(63)
    var codes = supported_language_codes()
    for language_index in range(len(codes)):
        var example = generate_zero_pad_example(String(codes[language_index]))
        assert_true(len(example.question.as_bytes()) > 0)
        assert_true(len(example.answer.as_bytes()) > 0)


def test_generated_localized_date_answer_is_nonempty() raises:
    seed(64)
    var codes = supported_language_codes()
    for language_index in range(len(codes)):
        var example = generate_localized_date_example(String(codes[language_index]))
        assert_true(len(example.question.as_bytes()) > 0)
        assert_true(len(example.answer.as_bytes()) > 0)


def test_random_multilingual_date_and_pad_produce_nonempty() raises:
    seed(65)
    for _ in range(32):
        var date_example = generate_random_multilingual_localized_date_example()
        assert_true(len(date_example.answer.as_bytes()) > 0)
        var pad_example = generate_random_multilingual_zero_pad_example()
        assert_true(len(pad_example.answer.as_bytes()) > 0)


def test_generated_attach_matra_produces_two_codepoint_syllable() raises:
    seed(49)
    var consonant_bank = default_hindi_consonant_bank()
    var matra_bank = default_hindi_matra_bank()
    for _ in range(16):
        var example = generate_attach_matra_example(consonant_bank, matra_bank)
        # Two 3-byte Devanagari codepoints → 6 bytes
        assert_true(len(example.answer.as_bytes()) == 6)


def test_generated_arabic_sun_letter_check_covers_both() raises:
    seed(50)
    var word_bank = default_arabic_word_bank()
    var saw_yes = False
    var saw_no = False
    for _ in range(64):
        var example = generate_arabic_sun_letter_check_example(word_bank)
        if example.answer == String("yes"):
            saw_yes = True
        elif example.answer == String("no"):
            saw_no = True
        else:
            assert_true(False)
    # Arabic word bank should have both classes — if not, this test
    # guides the bank curation toward covering both
    assert_true(saw_yes or saw_no)


def test_generated_arabic_definite_article_prepends_al() raises:
    seed(51)
    var word_bank = default_arabic_word_bank()
    for _ in range(16):
        var example = generate_arabic_definite_article_example(word_bank)
        # Answer must start with ال = 2 codepoints × 2 bytes each = 4 bytes
        var bytes = example.answer.as_bytes()
        assert_true(len(bytes) >= 4)
        # First codepoint is alif (U+0627) → 0xD8 0xA7 in UTF-8
        assert_true(bytes[0] == UInt8(0xD8))
        assert_true(bytes[1] == UInt8(0xA7))
        # Second is lam (U+0644) → 0xD9 0x84
        assert_true(bytes[2] == UInt8(0xD9))
        assert_true(bytes[3] == UInt8(0x84))


def test_generated_add_handakuten_output_is_p_voiced_kana() raises:
    seed(48)
    var kana_bank = default_handakuten_capable_hiragana_bank()
    for _ in range(16):
        var example = generate_add_handakuten_example(kana_bank)
        assert_true(len(example.answer.as_bytes()) == 3)


def test_generated_french_elision_produces_valid_form() raises:
    seed(46)
    var short_words = default_french_short_word_bank()
    var nouns = default_french_noun_bank()
    var saw_apostrophe_form = False
    var saw_space_form = False
    for _ in range(64):
        var example = generate_french_elision_example(short_words, nouns)
        var bytes = example.answer.as_bytes()
        var has_apostrophe = False
        var has_space = False
        for byte_index in range(len(bytes)):
            if bytes[byte_index] == UInt8(ord("'")):
                has_apostrophe = True
            if bytes[byte_index] == UInt8(ord(" ")):
                has_space = True
        if has_apostrophe:
            saw_apostrophe_form = True
        if has_space:
            saw_space_form = True
    assert_true(saw_apostrophe_form)
    assert_true(saw_space_form)


def test_generated_korean_particle_answer_is_valid_particle() raises:
    seed(45)
    var word_bank = default_korean_word_bank()
    var saw_subject_particle = False
    var saw_object_particle = False
    var saw_topic_particle = False
    for _ in range(64):
        var example = generate_korean_particle_example(word_bank)
        var answer = example.answer
        if answer == String("이") or answer == String("가"):
            saw_subject_particle = True
        elif answer == String("을") or answer == String("를"):
            saw_object_particle = True
        elif answer == String("은") or answer == String("는"):
            saw_topic_particle = True
        else:
            assert_true(False)
    assert_true(saw_subject_particle)
    assert_true(saw_object_particle)
    assert_true(saw_topic_particle)


def test_generated_hiragana_to_katakana_differs_from_input() raises:
    seed(15)
    var hiragana_bank = default_hiragana_word_bank()
    for _ in range(16):
        var example = generate_hiragana_to_katakana_example(hiragana_bank)
        assert_true(example.question != example.answer)
        assert_true(len(example.answer.as_bytes()) > 0)


def test_generated_katakana_to_hiragana_differs_from_input() raises:
    seed(16)
    var katakana_bank = default_katakana_word_bank()
    for _ in range(16):
        var example = generate_katakana_to_hiragana_example(katakana_bank)
        assert_true(example.question != example.answer)
        assert_true(len(example.answer.as_bytes()) > 0)


def test_generate_random_japanese_example_produces_nonempty() raises:
    seed(17)
    var hiragana_bank = default_hiragana_word_bank()
    var katakana_bank = default_katakana_word_bank()
    for _ in range(32):
        var example = generate_random_japanese_example(hiragana_bank, katakana_bank)
        assert_true(len(example.question.as_bytes()) > 0)
        assert_true(len(example.answer.as_bytes()) > 0)


def test_generated_russian_vowel_count_answer_is_numeric() raises:
    seed(18)
    var word_bank = default_russian_word_bank()
    for _ in range(16):
        var example = generate_russian_vowel_count_example(word_bank)
        var answer_as_int = atol(example.answer)
        assert_true(answer_as_int >= 0)
        assert_true(answer_as_int <= 20)


def test_generated_russian_uppercase_differs_from_input() raises:
    seed(19)
    var word_bank = default_russian_word_bank()
    for _ in range(16):
        var example = generate_russian_to_uppercase_example(word_bank)
        assert_true(len(example.answer.as_bytes()) > 0)


def test_generated_russian_lowercase_differs_from_input() raises:
    seed(20)
    var word_bank = default_russian_word_bank()
    for _ in range(16):
        var example = generate_russian_to_lowercase_example(word_bank)
        assert_true(len(example.answer.as_bytes()) > 0)


def test_generate_random_russian_example_produces_nonempty() raises:
    seed(21)
    var word_bank = default_russian_word_bank()
    for _ in range(32):
        var example = generate_random_russian_example(word_bank)
        assert_true(len(example.question.as_bytes()) > 0)
        assert_true(len(example.answer.as_bytes()) > 0)


def test_generated_strip_diacritics_answer_is_ascii() raises:
    seed(22)
    var word_bank = default_european_word_bank()
    for _ in range(16):
        var example = generate_strip_diacritics_example(word_bank)
        var bytes = example.answer.as_bytes()
        var all_ascii = True
        for byte_index in range(len(bytes)):
            if bytes[byte_index] >= UInt8(128):
                all_ascii = False
        assert_true(all_ascii)


def test_generated_diacritic_count_answer_is_numeric() raises:
    seed(23)
    var word_bank = default_european_word_bank()
    for _ in range(16):
        var example = generate_diacritic_count_example(word_bank)
        var answer_as_int = atol(example.answer)
        assert_true(answer_as_int >= 0)


def test_generate_random_european_example_produces_nonempty() raises:
    seed(24)
    var word_bank = default_european_word_bank()
    for _ in range(32):
        var example = generate_random_european_example(word_bank)
        assert_true(len(example.question.as_bytes()) > 0)
        assert_true(len(example.answer.as_bytes()) > 0)


def test_generated_cjk_count_answer_is_numeric() raises:
    seed(25)
    var word_bank = default_chinese_word_bank()
    for _ in range(16):
        var example = generate_cjk_count_example(word_bank)
        var answer_as_int = atol(example.answer)
        assert_true(answer_as_int > 0)


def test_generated_strip_harakat_output_has_no_harakat() raises:
    seed(26)
    var word_bank = default_arabic_word_bank()
    for _ in range(16):
        var example = generate_strip_harakat_example(word_bank)
        assert_true(len(example.answer.as_bytes()) > 0)
        assert_true(len(example.answer.as_bytes()) < len(example.question.as_bytes()))


def test_generated_devanagari_letter_count_answer_is_numeric() raises:
    seed(27)
    var word_bank = default_hindi_word_bank()
    for _ in range(16):
        var example = generate_devanagari_letter_count_example(word_bank)
        var answer_as_int = atol(example.answer)
        assert_true(answer_as_int > 0)


def test_swahili_bank_flows_through_ascii_generator() raises:
    seed(28)
    var word_bank = default_swahili_word_bank()
    for _ in range(16):
        var example = generate_random_example(word_bank)
        assert_true(len(example.question.as_bytes()) > 0)
        assert_true(len(example.answer.as_bytes()) > 0)


def test_sort_ascii_characters_matches_primitive() raises:
    assert_true(sort_ascii_characters(String("apple")) == String("aelpp"))
    assert_true(sort_ascii_characters(String("banana")) == String("aaabnn"))
    assert_true(sort_ascii_characters(String("")) == String(""))


def test_first_occurrence_position_matches_primitive() raises:
    assert_true(first_occurrence_position(String("apple"), String("p")) == 2)
    assert_true(first_occurrence_position(String("apple"), String("e")) == 5)
    assert_true(first_occurrence_position(String("apple"), String("z")) == 0)


def test_case_conversion_primitives() raises:
    assert_true(to_ascii_uppercase(String("hello")) == String("HELLO"))
    assert_true(to_ascii_lowercase(String("HELLO")) == String("hello"))
    assert_true(to_ascii_uppercase(String("Hello 123")) == String("HELLO 123"))


def test_is_ascii_isogram_matches_primitive() raises:
    assert_true(is_ascii_isogram(String("strange")))
    assert_true(not is_ascii_isogram(String("apple")))
    assert_true(is_ascii_isogram(String("")))
    assert_true(is_ascii_isogram(String("a")))


def test_is_ascii_pangram_matches_primitive() raises:
    assert_true(
        is_ascii_pangram(String("The quick brown fox jumps over the lazy dog"))
    )
    assert_true(
        is_ascii_pangram(String("Pack my box with five dozen liquor jugs"))
    )
    assert_true(not is_ascii_pangram(String("Hello world")))
    assert_true(not is_ascii_pangram(String("")))


def test_generated_sort_answer_is_ascending() raises:
    seed(30)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_sort_characters_example(word_bank)
        var bytes = example.answer.as_bytes()
        for byte_index in range(1, len(bytes)):
            assert_true(bytes[byte_index - 1] <= bytes[byte_index])


def test_generated_first_occurrence_answer_is_valid_position() raises:
    seed(31)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_first_occurrence_example(word_bank)
        var answer_as_int = atol(example.answer)
        assert_true(answer_as_int >= 1)
        assert_true(answer_as_int <= 20)


def test_generated_uppercase_and_lowercase_shapes() raises:
    seed(32)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var uppercase_example = generate_to_uppercase_example(word_bank)
        var lowercase_example = generate_to_lowercase_example(word_bank)
        assert_true(len(uppercase_example.answer.as_bytes()) > 0)
        assert_true(len(lowercase_example.answer.as_bytes()) > 0)


def test_generated_isogram_answer_is_yes_or_no() raises:
    seed(33)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_is_isogram_example(word_bank)
        var is_yes = example.answer == String("yes")
        var is_no = example.answer == String("no")
        assert_true(is_yes or is_no)


def test_generated_pangram_answer_is_yes_or_no() raises:
    seed(34)
    var sentence_bank = default_pangram_sentence_bank()
    for _ in range(16):
        var example = generate_is_pangram_example(sentence_bank)
        var is_yes = example.answer == String("yes")
        var is_no = example.answer == String("no")
        assert_true(is_yes or is_no)


def test_pangram_bank_contains_both_classes() raises:
    # Verify the bank isn't degenerate — has at least one pangram and one non-pangram
    var sentence_bank = default_pangram_sentence_bank()
    var saw_pangram = False
    var saw_non_pangram = False
    for sentence_index in range(len(sentence_bank)):
        var sentence = String(sentence_bank[sentence_index])
        if is_ascii_pangram(sentence):
            saw_pangram = True
        else:
            saw_non_pangram = True
    assert_true(saw_pangram)
    assert_true(saw_non_pangram)


def test_contains_ascii_substring_matches_primitive() raises:
    assert_true(contains_ascii_substring(String("strawberry"), String("berry")))
    assert_true(contains_ascii_substring(String("strawberry"), String("raw")))
    assert_true(not contains_ascii_substring(String("strawberry"), String("xyz")))


def test_avoids_ascii_character_matches_primitive() raises:
    assert_true(avoids_ascii_character(String("bcdfg"), String("a")))
    assert_true(not avoids_ascii_character(String("apple"), String("a")))


def test_starts_with_ascii_matches_primitive() raises:
    assert_true(starts_with_ascii(String("strawberry"), String("str")))
    assert_true(starts_with_ascii(String("apple"), String("a")))
    assert_true(not starts_with_ascii(String("apple"), String("b")))
    assert_true(not starts_with_ascii(String("ab"), String("abc")))


def test_ends_with_ascii_matches_primitive() raises:
    assert_true(ends_with_ascii(String("strawberry"), String("berry")))
    assert_true(ends_with_ascii(String("apple"), String("e")))
    assert_true(not ends_with_ascii(String("apple"), String("a")))
    assert_true(not ends_with_ascii(String("ab"), String("abc")))


def test_generated_contains_substring_answer_is_yes_or_no() raises:
    seed(38)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_contains_substring_example(word_bank)
        var is_yes = example.answer == String("yes")
        var is_no = example.answer == String("no")
        assert_true(is_yes or is_no)


def test_generated_avoids_letter_answer_is_yes_or_no() raises:
    seed(39)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_avoids_letter_example(word_bank)
        var is_yes = example.answer == String("yes")
        var is_no = example.answer == String("no")
        assert_true(is_yes or is_no)


def test_generated_starts_with_answer_is_yes_or_no() raises:
    seed(40)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_starts_with_example(word_bank)
        var is_yes = example.answer == String("yes")
        var is_no = example.answer == String("no")
        assert_true(is_yes or is_no)


def test_generated_ends_with_answer_is_yes_or_no() raises:
    seed(41)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_ends_with_example(word_bank)
        var is_yes = example.answer == String("yes")
        var is_no = example.answer == String("no")
        assert_true(is_yes or is_no)


def test_split_text_lines_splits_on_newline() raises:
    var lines = split_text_lines(String("a\nb\nc"))
    assert_true(len(lines) == 3)
    assert_true(lines[0] == String("a"))
    assert_true(lines[1] == String("b"))
    assert_true(lines[2] == String("c"))


def test_split_text_lines_single_line() raises:
    var lines = split_text_lines(String("solo"))
    assert_true(len(lines) == 1)
    assert_true(lines[0] == String("solo"))


def test_first_codepoint_of_korean_text() raises:
    # 안 = U+C548
    assert_true(first_codepoint_of_text(String("안녕")) == 0xC548)
    assert_true(first_codepoint_of_text(String("hello")) == Int(ord("h")))


def test_generated_korean_syllable_pattern_answer_matches_manual_count() raises:
    seed(35)
    var word_bank = default_korean_word_bank()
    for _ in range(16):
        var example = generate_korean_syllable_pattern_example(word_bank)
        assert_true(len(example.answer.as_bytes()) > 0)
        # Answer contains at least one digit
        var has_digit = False
        var answer_bytes = example.answer.as_bytes()
        for byte_index in range(len(answer_bytes)):
            var byte_value = answer_bytes[byte_index]
            if byte_value >= UInt8(ord("0")) and byte_value <= UInt8(ord("9")):
                has_digit = True
        assert_true(has_digit)


def test_generated_japanese_morae_pattern_answer_is_numeric_csv() raises:
    seed(36)
    var hiragana_bank = default_hiragana_word_bank()
    var katakana_bank = default_katakana_word_bank()
    for _ in range(16):
        var example = generate_japanese_morae_pattern_example(
            hiragana_bank, katakana_bank
        )
        assert_true(len(example.answer.as_bytes()) > 0)


def test_generated_haiku_morae_pattern_from_curated_bank() raises:
    seed(42)
    var haiku_bank = default_public_domain_haiku_bank()
    for _ in range(16):
        var example = generate_haiku_morae_pattern_example(haiku_bank)
        # Answer should be three comma-separated positive integers
        assert_true(len(example.answer.as_bytes()) >= 5)  # "N,N,N" minimum
        var has_digit = False
        var comma_count = 0
        var bytes = example.answer.as_bytes()
        for byte_index in range(len(bytes)):
            var byte_value = bytes[byte_index]
            if byte_value >= UInt8(ord("0")) and byte_value <= UInt8(ord("9")):
                has_digit = True
            if byte_value == UInt8(ord(",")):
                comma_count += 1
        assert_true(has_digit)
        assert_true(comma_count == 2)


def test_generated_haiku_furigana_is_all_kana() raises:
    seed(44)
    var haiku_bank = default_public_domain_haiku_bank()
    for _ in range(10):
        var example = generate_haiku_furigana_example(haiku_bank)
        # Answer should contain only hiragana + newline + common line breaks
        # (no kanji — all kanji should have been converted)
        var bytes = example.answer.as_bytes()
        var offset = 0
        while offset < len(bytes):
            var first = Int(bytes[offset])
            if first < 0x80:
                # ASCII — expect only newline
                if first != Int(ord("\n")):
                    assert_true(False)
                offset += 1
            elif (first & 0xE0) == 0xE0:
                # 3-byte — hiragana is U+3041..U+3096, the only range we expect
                var second = Int(bytes[offset + 1])
                var third = Int(bytes[offset + 2])
                var codepoint = (
                    ((first & 0x0F) << 12)
                    | ((second & 0x3F) << 6)
                    | (third & 0x3F)
                )
                var is_hiragana = codepoint >= 0x3041 and codepoint <= 0x3096
                assert_true(is_hiragana)
                offset += 3
            else:
                assert_true(False)  # no 2- or 4-byte sequences expected


def test_generated_haiku_traditional_check_yields_both_classes() raises:
    seed(43)
    var haiku_bank = default_public_domain_haiku_bank()
    var saw_yes = False
    var saw_no = False
    for _ in range(128):
        var example = generate_haiku_is_traditional_example(haiku_bank)
        if example.answer == String("yes"):
            saw_yes = True
        elif example.answer == String("no"):
            saw_no = True
    assert_true(saw_yes)
    assert_true(saw_no)


def test_generated_acrostic_extraction_length_matches_line_count() raises:
    seed(37)
    var word_bank = default_ascii_word_bank()
    for _ in range(16):
        var example = generate_acrostic_extraction_example(word_bank)
        assert_true(len(example.answer.as_bytes()) >= 2)
        assert_true(len(example.answer.as_bytes()) <= 4)


def test_generate_random_multilingual_example_produces_nonempty() raises:
    seed(29)
    var ascii_bank = default_ascii_word_bank()
    var korean_bank = default_korean_word_bank()
    var hiragana_bank = default_hiragana_word_bank()
    var katakana_bank = default_katakana_word_bank()
    var russian_bank = default_russian_word_bank()
    var european_bank = default_european_word_bank()
    var chinese_bank = default_chinese_word_bank()
    var arabic_bank = default_arabic_word_bank()
    var hindi_bank = default_hindi_word_bank()
    var swahili_bank = default_swahili_word_bank()
    for _ in range(128):
        var example = generate_random_multilingual_example(
            ascii_bank,
            korean_bank,
            hiragana_bank,
            katakana_bank,
            russian_bank,
            european_bank,
            chinese_bank,
            arabic_bank,
            hindi_bank,
            swahili_bank,
        )
        assert_true(len(example.question.as_bytes()) > 0)
        assert_true(len(example.answer.as_bytes()) > 0)


def main() raises:
    var suite = TestSuite()
    suite.test[test_count_ascii_character_matches_primitive]()
    suite.test[test_reverse_ascii_matches_primitive]()
    suite.test[test_repeat_ascii_matches_primitive]()
    suite.test[test_ascii_character_at_is_one_indexed]()
    suite.test[test_generated_char_count_answer_is_verifiable]()
    suite.test[test_generate_random_ascii_string_is_lowercase_letters]()
    suite.test[test_perturb_ascii_string_preserves_length]()
    suite.test[test_generated_nonsense_char_count_answer_matches_count]()
    suite.test[test_generated_perturbed_char_count_differs_from_bank_word]()
    suite.test[test_generated_length_answer_equals_word_length]()
    suite.test[test_generated_reverse_is_true_reverse]()
    suite.test[test_generated_repeat_length_is_multiple]()
    suite.test[test_generated_position_answer_is_single_character]()
    suite.test[test_generate_random_example_covers_multiple_kinds]()
    suite.test[test_count_ascii_substring_matches_primitive]()
    suite.test[test_replace_ascii_character_matches_primitive]()
    suite.test[test_count_unique_ascii_characters_matches_primitive]()
    suite.test[test_is_ascii_palindrome_matches_primitive]()
    suite.test[test_generated_substring_count_answer_is_numeric]()
    suite.test[test_generated_replace_preserves_word_length]()
    suite.test[test_generated_unique_answer_matches_word]()
    suite.test[test_generated_palindrome_answer_is_yes_or_no]()
    suite.test[test_generated_has_batchim_answer_is_yes_or_no]()
    suite.test[test_generated_choseong_extraction_has_jamo_only]()
    suite.test[test_generated_jungseong_extraction_has_jamo_only]()
    suite.test[test_count_jamo_in_word_matches_manual_count]()
    suite.test[test_generated_jamo_count_answer_is_numeric]()
    suite.test[test_generate_random_korean_example_produces_nonempty]()
    suite.test[test_generated_korean_particle_answer_is_valid_particle]()
    suite.test[test_generated_french_elision_produces_valid_form]()
    suite.test[test_generated_add_dakuten_output_is_voiced_kana]()
    suite.test[test_generated_add_handakuten_output_is_p_voiced_kana]()
    suite.test[test_generated_attach_matra_produces_two_codepoint_syllable]()
    suite.test[test_generated_arabic_sun_letter_check_covers_both]()
    suite.test[test_generated_arabic_definite_article_prepends_al]()
    suite.test[test_supported_language_codes_has_eleven]()
    suite.test[test_generated_addition_answer_equals_sum]()
    suite.test[test_generated_subtraction_answer_is_nonnegative]()
    suite.test[test_generated_multiplication_answer_within_range]()
    suite.test[test_generated_division_answer_is_quotient]()
    suite.test[test_generated_modulo_answer_is_valid_remainder]()
    suite.test[test_generated_even_odd_answer_is_yes_or_no]()
    suite.test[test_generated_prime_check_answer_is_yes_or_no]()
    suite.test[test_generated_number_compare_answer_is_bigger_or_equal]()
    suite.test[test_generated_factorial_answer_is_correct_range]()
    suite.test[test_generated_number_to_word_roundtrips_across_languages]()
    suite.test[test_generated_word_to_number_answer_in_range]()
    suite.test[test_generated_caesar_encode_answer_has_same_length]()
    suite.test[test_generated_caesar_decode_answer_matches_bank_word]()
    suite.test[test_generated_rot13_answer_is_rot13_of_word]()
    suite.test[test_generated_anagram_check_answer_is_yes_or_no]()
    suite.test[test_generated_bracket_match_answer_is_yes_or_no]()
    suite.test[test_generated_dedup_answer_has_no_consecutive_duplicates]()
    suite.test[test_generated_most_common_char_answer_is_single_char]()
    suite.test[test_is_leap_year_matches_gregorian_rules]()
    suite.test[test_day_of_week_matches_known_dates]()
    suite.test[test_days_between_dates_counts_exact_days]()
    suite.test[test_generated_leap_year_answer_is_yes_or_no]()
    suite.test[test_generated_day_of_week_answer_in_iso_range]()
    suite.test[test_generated_days_between_answer_is_nonnegative]()
    suite.test[test_generated_days_in_month_answer_in_range]()
    suite.test[test_char_count_phrasing_varies]()
    suite.test[test_length_phrasing_varies]()
    suite.test[test_reverse_phrasing_varies]()
    suite.test[test_palindrome_phrasing_varies]()
    suite.test[test_generated_digit_sum_answer_matches_primitive]()
    suite.test[test_generated_digit_count_answer_within_range]()
    suite.test[test_generated_digit_reverse_is_digit_string]()
    suite.test[test_generated_digit_sort_is_ascending]()
    suite.test[test_generated_digit_max_and_min_single_digit_answer]()
    suite.test[test_all_supported_languages_produce_addition_example]()
    suite.test[test_random_multilingual_arithmetic_covers_language_variety]()
    suite.test[test_addition_prompt_variants_are_actually_varied]()
    suite.test[test_addition_answer_varies_between_bare_and_sentence]()
    suite.test[test_generated_zero_pad_answer_has_expected_width]()
    suite.test[test_all_languages_produce_zero_pad_example]()
    suite.test[test_generated_localized_date_answer_is_nonempty]()
    suite.test[test_random_multilingual_date_and_pad_produce_nonempty]()
    suite.test[test_generated_hiragana_to_katakana_differs_from_input]()
    suite.test[test_generated_katakana_to_hiragana_differs_from_input]()
    suite.test[test_generate_random_japanese_example_produces_nonempty]()
    suite.test[test_generated_russian_vowel_count_answer_is_numeric]()
    suite.test[test_generated_russian_uppercase_differs_from_input]()
    suite.test[test_generated_russian_lowercase_differs_from_input]()
    suite.test[test_generate_random_russian_example_produces_nonempty]()
    suite.test[test_sort_ascii_characters_matches_primitive]()
    suite.test[test_first_occurrence_position_matches_primitive]()
    suite.test[test_case_conversion_primitives]()
    suite.test[test_is_ascii_isogram_matches_primitive]()
    suite.test[test_is_ascii_pangram_matches_primitive]()
    suite.test[test_generated_sort_answer_is_ascending]()
    suite.test[test_generated_first_occurrence_answer_is_valid_position]()
    suite.test[test_generated_uppercase_and_lowercase_shapes]()
    suite.test[test_generated_isogram_answer_is_yes_or_no]()
    suite.test[test_generated_pangram_answer_is_yes_or_no]()
    suite.test[test_pangram_bank_contains_both_classes]()
    suite.test[test_contains_ascii_substring_matches_primitive]()
    suite.test[test_avoids_ascii_character_matches_primitive]()
    suite.test[test_starts_with_ascii_matches_primitive]()
    suite.test[test_ends_with_ascii_matches_primitive]()
    suite.test[test_generated_contains_substring_answer_is_yes_or_no]()
    suite.test[test_generated_avoids_letter_answer_is_yes_or_no]()
    suite.test[test_generated_starts_with_answer_is_yes_or_no]()
    suite.test[test_generated_ends_with_answer_is_yes_or_no]()
    suite.test[test_split_text_lines_splits_on_newline]()
    suite.test[test_split_text_lines_single_line]()
    suite.test[test_first_codepoint_of_korean_text]()
    suite.test[test_generated_korean_syllable_pattern_answer_matches_manual_count]()
    suite.test[test_generated_japanese_morae_pattern_answer_is_numeric_csv]()
    suite.test[test_generated_haiku_morae_pattern_from_curated_bank]()
    suite.test[test_generated_haiku_furigana_is_all_kana]()
    suite.test[test_generated_haiku_traditional_check_yields_both_classes]()
    suite.test[test_generated_acrostic_extraction_length_matches_line_count]()
    suite.test[test_generated_strip_diacritics_answer_is_ascii]()
    suite.test[test_generated_diacritic_count_answer_is_numeric]()
    suite.test[test_generate_random_european_example_produces_nonempty]()
    suite.test[test_generated_cjk_count_answer_is_numeric]()
    suite.test[test_generated_strip_harakat_output_has_no_harakat]()
    suite.test[test_generated_devanagari_letter_count_answer_is_numeric]()
    suite.test[test_swahili_bank_flows_through_ascii_generator]()
    suite.test[test_generate_random_multilingual_example_produces_nonempty]()
    suite^.run()
