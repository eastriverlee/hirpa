"""Mojo TestSuite for Arabic script primitives (M4b)."""

from std.testing import TestSuite, assert_true

from src.data.arabic import (
    count_arabic_harakat,
    count_arabic_letters,
    is_arabic_harakat,
    is_arabic_letter,
    is_arabic_moon_letter,
    is_arabic_sun_letter,
    prepend_definite_article,
    starts_with_arabic_sun_letter,
    strip_arabic_harakat,
)


def test_arabic_letter_range_detection() raises:
    assert_true(is_arabic_letter(0x0621))      # ء hamza
    assert_true(is_arabic_letter(0x0628))      # ب ba
    assert_true(is_arabic_letter(0x064A))      # ي ya — last
    assert_true(not is_arabic_letter(0x064B))  # fatha — harakat
    assert_true(not is_arabic_letter(0x0041))  # A


def test_arabic_harakat_range_detection() raises:
    assert_true(is_arabic_harakat(0x064B))     # ً fathatan
    assert_true(is_arabic_harakat(0x064E))     # َ fatha
    assert_true(is_arabic_harakat(0x0650))     # ِ kasra
    assert_true(is_arabic_harakat(0x0652))     # ْ sukun — last
    assert_true(not is_arabic_harakat(0x0628)) # ب — letter
    assert_true(not is_arabic_harakat(0x0041)) # A


def test_count_arabic_letters_in_word() raises:
    # مرحبا (marhaba) = م ر ح ب ا → 5 letters
    assert_true(count_arabic_letters(String("مرحبا")) == 5)
    # كتاب (kitab) = ك ت ا ب → 4 letters
    assert_true(count_arabic_letters(String("كتاب")) == 4)


def test_count_arabic_letters_ignores_harakat() raises:
    # مَرْحَبًا — same 5 letters with 4 harakat marks
    assert_true(count_arabic_letters(String("مَرْحَبًا")) == 5)


def test_count_arabic_harakat_in_word() raises:
    # مَرْحَبًا — fatha, sukun, fatha, fathatan = 4 harakat
    assert_true(count_arabic_harakat(String("مَرْحَبًا")) == 4)
    # Bare word has 0 harakat
    assert_true(count_arabic_harakat(String("مرحبا")) == 0)


def test_strip_harakat_removes_only_diacritics() raises:
    assert_true(strip_arabic_harakat(String("مَرْحَبًا")) == String("مرحبا"))
    assert_true(strip_arabic_harakat(String("كِتَابٌ")) == String("كتاب"))


def test_strip_harakat_on_bare_word_is_identity() raises:
    assert_true(strip_arabic_harakat(String("مرحبا")) == String("مرحبا"))


def test_non_arabic_chars_stay_unchanged_through_strip() raises:
    assert_true(strip_arabic_harakat(String("Hello مَرْحَبًا!")) == String("Hello مرحبا!"))


def test_sun_letter_identification() raises:
    # Sun letters: ت ث د ذ ر ز س ش ص ض ط ظ ل ن
    assert_true(is_arabic_sun_letter(0x062A))   # ت
    assert_true(is_arabic_sun_letter(0x0633))   # س
    assert_true(is_arabic_sun_letter(0x0634))   # ش
    assert_true(is_arabic_sun_letter(0x0646))   # ن
    assert_true(is_arabic_sun_letter(0x0644))   # ل
    assert_true(not is_arabic_sun_letter(0x0628))  # ب — moon
    assert_true(not is_arabic_sun_letter(0x0643))  # ك — moon


def test_moon_letter_is_complement_within_arabic_letters() raises:
    assert_true(is_arabic_moon_letter(0x0628))   # ب
    assert_true(is_arabic_moon_letter(0x0643))   # ك
    assert_true(is_arabic_moon_letter(0x0645))   # م
    assert_true(is_arabic_moon_letter(0x0647))   # ه
    assert_true(not is_arabic_moon_letter(0x0633))   # س — sun, not moon
    assert_true(not is_arabic_moon_letter(0x0041))   # A — not Arabic


def test_starts_with_sun_letter_detection() raises:
    assert_true(starts_with_arabic_sun_letter(String("شمس")))      # starts with ش
    assert_true(starts_with_arabic_sun_letter(String("تاريخ")))    # starts with ت
    assert_true(not starts_with_arabic_sun_letter(String("قمر")))  # starts with ق — moon
    assert_true(not starts_with_arabic_sun_letter(String("كتاب"))) # starts with ك — moon


def test_prepend_definite_article() raises:
    # ال + كتاب = الكتاب
    assert_true(prepend_definite_article(String("كتاب")) == String("الكتاب"))
    # ال + شمس = الشمس (written unchanged, pronunciation assimilates)
    assert_true(prepend_definite_article(String("شمس")) == String("الشمس"))


def main() raises:
    var suite = TestSuite()
    suite.test[test_arabic_letter_range_detection]()
    suite.test[test_arabic_harakat_range_detection]()
    suite.test[test_count_arabic_letters_in_word]()
    suite.test[test_count_arabic_letters_ignores_harakat]()
    suite.test[test_count_arabic_harakat_in_word]()
    suite.test[test_strip_harakat_removes_only_diacritics]()
    suite.test[test_strip_harakat_on_bare_word_is_identity]()
    suite.test[test_non_arabic_chars_stay_unchanged_through_strip]()
    suite.test[test_sun_letter_identification]()
    suite.test[test_moon_letter_is_complement_within_arabic_letters]()
    suite.test[test_starts_with_sun_letter_detection]()
    suite.test[test_prepend_definite_article]()
    suite^.run()
