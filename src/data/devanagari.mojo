"""Devanagari script primitives for Hindi char-level tasks.

Hindi uses the Devanagari abugida at U+0900..U+097F. The key
subdivisions for char-level tasks:
- **Independent vowels** (U+0905..U+0914): अ आ इ ई उ ऊ ऋ ऌ ऍ ऎ ए ऐ ऑ ऒ ओ औ
  — used when a vowel starts a syllable.
- **Consonants** (U+0915..U+0939): क..ह — each carries an inherent
  "a" vowel unless followed by a matra or virama.
- **Matras / dependent vowel signs** (U+093E..U+094C): ा ि ी ु ू ृ ॅ ॆ े ै ॉ ॊ ो ौ
  — attach to consonants to change the inherent vowel.
- **Virama / halant** (U+094D): ् — silences the inherent vowel
  (used in consonant clusters).
- **Nukta** (U+093C): ़ — combines with certain consonants to give
  Persian/Arabic-origin sounds (क़ ख़ ग़ ज़ ड़ ढ़ फ़ य़).

Scope of this initial cut: detect letters vs matras, count them,
strip matras to bare consonants. Ligature decomposition / NFC
normalization / consonant-cluster handling is deferred.
"""

from src.data.tokenizer import _decode_utf8_codepoint


comptime DevanagariBlockStart = 0x0900
comptime DevanagariBlockEnd = 0x097F
comptime DevanagariVowelStart = 0x0905
comptime DevanagariVowelEnd = 0x0914
comptime DevanagariConsonantStart = 0x0915
comptime DevanagariConsonantEnd = 0x0939
comptime DevanagariMatraStart = 0x093E
comptime DevanagariMatraEnd = 0x094C
comptime DevanagariVirama = 0x094D
comptime DevanagariNukta = 0x093C


def is_devanagari_independent_vowel(codepoint: Int) -> Bool:
    return (
        codepoint >= DevanagariVowelStart and codepoint <= DevanagariVowelEnd
    )


def is_devanagari_consonant(codepoint: Int) -> Bool:
    return (
        codepoint >= DevanagariConsonantStart
        and codepoint <= DevanagariConsonantEnd
    )


def is_devanagari_letter(codepoint: Int) -> Bool:
    return (
        is_devanagari_independent_vowel(codepoint)
        or is_devanagari_consonant(codepoint)
    )


def is_devanagari_matra(codepoint: Int) -> Bool:
    return (
        codepoint >= DevanagariMatraStart and codepoint <= DevanagariMatraEnd
    )


def count_devanagari_letters(text: String) raises -> Int:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    var count = 0
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        if is_devanagari_letter(decoded.codepoint):
            count += 1
        offset += decoded.byte_length
    return count


def count_devanagari_matras(text: String) raises -> Int:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    var count = 0
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        if is_devanagari_matra(decoded.codepoint):
            count += 1
        offset += decoded.byte_length
    return count


def strip_devanagari_matras(text: String) raises -> String:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    var result = String("")
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        if not is_devanagari_matra(decoded.codepoint):
            result += chr(decoded.codepoint)
        offset += decoded.byte_length
    return result^


def attach_matra_to_consonant(
    consonant_codepoint: Int,
    matra_codepoint: Int,
) raises -> String:
    if not is_devanagari_consonant(consonant_codepoint):
        raise Error("attach_matra_to_consonant: first argument is not a Devanagari consonant")
    if not is_devanagari_matra(matra_codepoint):
        raise Error("attach_matra_to_consonant: second argument is not a Devanagari matra")
    return String(chr(consonant_codepoint)) + String(chr(matra_codepoint))


def extract_base_consonant(syllable: String) raises -> Int:
    var bytes = syllable.as_bytes()
    if len(bytes) == 0:
        raise Error("extract_base_consonant: empty input")
    var decoded = _decode_utf8_codepoint(syllable, 0)
    if not is_devanagari_consonant(decoded.codepoint):
        raise Error("extract_base_consonant: first codepoint is not a consonant")
    return decoded.codepoint
