"""Cyrillic (Russian) primitives for char-level tasks.

Russian uses Cyrillic script with 33 letters:
- Uppercase А..Я at U+0410..U+042F (contiguous)
- Lowercase а..я at U+0430..U+044F (contiguous)
- The letter Ё/ё sits *outside* the contiguous block at U+0401 / U+0451
  (for historical Unicode-ordering reasons) and must be handled as a
  special case in range checks and case conversion.

Case conversion offset between matching upper and lowercase letters is
`+0x20` (identical to ASCII), except for Ё→ё where the offset is `+0x50`.

Vowels in Russian: а, е, ё, и, о, у, ы, э, ю, я (and their uppercase).
Everything else is a consonant or the soft/hard sign (ь, ъ).

Scope of this initial cut: range check, case conversion, vowel detection,
and the corresponding whole-text converters. Sufficient for Category A.6
European-script tasks (case manipulation, vowel count). Additional
language-specific transforms — soft/hard sign rules, iotation
(е ↔ йэ) — are not implemented.
"""

from src.data.tokenizer import _decode_utf8_codepoint


comptime CyrillicUppercaseStart = 0x0410
comptime CyrillicUppercaseEnd = 0x042F
comptime CyrillicLowercaseStart = 0x0430
comptime CyrillicLowercaseEnd = 0x044F
comptime CyrillicYoUppercase = 0x0401
comptime CyrillicYoLowercase = 0x0451
comptime CyrillicCaseOffset = 0x20


def is_cyrillic_uppercase(codepoint: Int) -> Bool:
    if codepoint >= CyrillicUppercaseStart and codepoint <= CyrillicUppercaseEnd:
        return True
    return codepoint == CyrillicYoUppercase


def is_cyrillic_lowercase(codepoint: Int) -> Bool:
    if codepoint >= CyrillicLowercaseStart and codepoint <= CyrillicLowercaseEnd:
        return True
    return codepoint == CyrillicYoLowercase


def is_cyrillic_letter(codepoint: Int) -> Bool:
    return is_cyrillic_uppercase(codepoint) or is_cyrillic_lowercase(codepoint)


def cyrillic_to_lowercase_codepoint(codepoint: Int) raises -> Int:
    if codepoint == CyrillicYoUppercase:
        return CyrillicYoLowercase
    if codepoint >= CyrillicUppercaseStart and codepoint <= CyrillicUppercaseEnd:
        return codepoint + CyrillicCaseOffset
    raise Error("cyrillic_to_lowercase_codepoint: codepoint is not Cyrillic uppercase")


def cyrillic_to_uppercase_codepoint(codepoint: Int) raises -> Int:
    if codepoint == CyrillicYoLowercase:
        return CyrillicYoUppercase
    if codepoint >= CyrillicLowercaseStart and codepoint <= CyrillicLowercaseEnd:
        return codepoint - CyrillicCaseOffset
    raise Error("cyrillic_to_uppercase_codepoint: codepoint is not Cyrillic lowercase")


def is_russian_vowel(codepoint: Int) -> Bool:
    var lowered = codepoint
    if codepoint >= CyrillicUppercaseStart and codepoint <= CyrillicUppercaseEnd:
        lowered = codepoint + CyrillicCaseOffset
    if codepoint == CyrillicYoUppercase:
        lowered = CyrillicYoLowercase
    if lowered == 0x0430:  # а
        return True
    if lowered == 0x0435:  # е
        return True
    if lowered == CyrillicYoLowercase:  # ё
        return True
    if lowered == 0x0438:  # и
        return True
    if lowered == 0x043E:  # о
        return True
    if lowered == 0x0443:  # у
        return True
    if lowered == 0x044B:  # ы
        return True
    if lowered == 0x044D:  # э
        return True
    if lowered == 0x044E:  # ю
        return True
    if lowered == 0x044F:  # я
        return True
    return False


def count_russian_vowels(text: String) raises -> Int:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    var count = 0
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        if is_russian_vowel(decoded.codepoint):
            count += 1
        offset += decoded.byte_length
    return count


def convert_cyrillic_to_lowercase(text: String) raises -> String:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    var result = String("")
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        if is_cyrillic_uppercase(decoded.codepoint):
            result += chr(cyrillic_to_lowercase_codepoint(decoded.codepoint))
        else:
            result += chr(decoded.codepoint)
        offset += decoded.byte_length
    return result^


def convert_cyrillic_to_uppercase(text: String) raises -> String:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    var result = String("")
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        if is_cyrillic_lowercase(decoded.codepoint):
            result += chr(cyrillic_to_uppercase_codepoint(decoded.codepoint))
        else:
            result += chr(decoded.codepoint)
        offset += decoded.byte_length
    return result^
