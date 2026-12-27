"""Arabic script primitives for char-level tasks.

Arabic writing uses consonants (U+0621..U+064A) with optional vowel
diacritics called **harakat** (U+064B..U+0652) — fatha, damma, kasra,
sukun, shadda, tanwin. Harakat are usually omitted in everyday text
and added for pedagogy, poetry, or Quranic quotation.

The primary char-level operation is **harakat stripping** — reducing
a diacritic-marked word to bare letters. That's a Category A.4-style
task from `ideas/data-verifiable-tasks.md` and is where char-level
models beat BPE-style tokenizers handily (BPE tokenizes around the
diacritics differently than the base letters).

Arabic is an RTL script. Codepoints are stored in logical order
(reading order for native readers); this module treats the stream as
linear UTF-8 and lets the render layer handle bidirectionality.
"""

from src.data.tokenizer import _decode_utf8_codepoint


comptime ArabicLetterStart = 0x0621
comptime ArabicLetterEnd = 0x064A
comptime ArabicHarakatStart = 0x064B
comptime ArabicHarakatEnd = 0x0652


def is_arabic_letter(codepoint: Int) -> Bool:
    return (
        codepoint >= ArabicLetterStart and codepoint <= ArabicLetterEnd
    )


def is_arabic_harakat(codepoint: Int) -> Bool:
    return (
        codepoint >= ArabicHarakatStart and codepoint <= ArabicHarakatEnd
    )


def count_arabic_letters(text: String) raises -> Int:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    var count = 0
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        if is_arabic_letter(decoded.codepoint):
            count += 1
        offset += decoded.byte_length
    return count


def count_arabic_harakat(text: String) raises -> Int:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    var count = 0
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        if is_arabic_harakat(decoded.codepoint):
            count += 1
        offset += decoded.byte_length
    return count


def strip_arabic_harakat(text: String) raises -> String:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    var result = String("")
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        if not is_arabic_harakat(decoded.codepoint):
            result += chr(decoded.codepoint)
        offset += decoded.byte_length
    return result^


# Sun letters (حروف شمسية): ت ث د ذ ر ز س ش ص ض ط ظ ل ن (14 letters).
# When the definite article الـ precedes a word starting with a sun
# letter, the ل assimilates in pronunciation (al-shams → ash-shams).
# Written form keeps ال unchanged — the char-level task is the
# classification, not the assimilated transliteration.
# Moon letters (حروف قمرية) are the remaining Arabic letters; after
# الـ they stay distinctly pronounced (al-qamar, al-kitaab).


def is_arabic_sun_letter(codepoint: Int) -> Bool:
    if codepoint == 0x062A:   # ت
        return True
    if codepoint == 0x062B:   # ث
        return True
    if codepoint == 0x062F:   # د
        return True
    if codepoint == 0x0630:   # ذ
        return True
    if codepoint == 0x0631:   # ر
        return True
    if codepoint == 0x0632:   # ز
        return True
    if codepoint == 0x0633:   # س
        return True
    if codepoint == 0x0634:   # ش
        return True
    if codepoint == 0x0635:   # ص
        return True
    if codepoint == 0x0636:   # ض
        return True
    if codepoint == 0x0637:   # ط
        return True
    if codepoint == 0x0638:   # ظ
        return True
    if codepoint == 0x0644:   # ل
        return True
    if codepoint == 0x0646:   # ن
        return True
    return False


def is_arabic_moon_letter(codepoint: Int) -> Bool:
    if not is_arabic_letter(codepoint):
        return False
    return not is_arabic_sun_letter(codepoint)


def starts_with_arabic_sun_letter(word: String) raises -> Bool:
    var bytes = word.as_bytes()
    if len(bytes) == 0:
        return False
    var decoded = _decode_utf8_codepoint(word, 0)
    return is_arabic_sun_letter(decoded.codepoint)


comptime ArabicAlif = 0x0627
comptime ArabicLam = 0x0644


def prepend_definite_article(word: String) -> String:
    return String(chr(ArabicAlif)) + String(chr(ArabicLam)) + word
