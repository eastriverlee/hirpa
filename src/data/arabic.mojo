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


fn is_arabic_letter(codepoint: Int) -> Bool:
    return (
        codepoint >= ArabicLetterStart and codepoint <= ArabicLetterEnd
    )


fn is_arabic_harakat(codepoint: Int) -> Bool:
    return (
        codepoint >= ArabicHarakatStart and codepoint <= ArabicHarakatEnd
    )


fn count_arabic_letters(text: String) raises -> Int:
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


fn count_arabic_harakat(text: String) raises -> Int:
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


fn strip_arabic_harakat(text: String) raises -> String:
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
