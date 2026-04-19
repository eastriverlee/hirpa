"""Japanese kana primitives for char-level tasks.

Modern Japanese uses three scripts interleaved:
- **Hiragana** (ひらがな): U+3041..U+3096 for the regular syllabary.
- **Katakana** (カタカナ): U+30A1..U+30F6 for the regular syllabary.
- **Kanji** (漢字): CJK Unified Ideographs U+4E00..U+9FFF (shared with
  Chinese; no kana conversion applies).

Hiragana and Katakana are organized as a **character-level mirror** in
Unicode: for syllables in both scripts, the codepoint offset is exactly
`0x60` (96). So ひ (U+3072) becomes ヒ (U+30D2) by adding 96, and
vice versa by subtracting. This makes script conversion a closed-form
operation with no lookup tables needed for the main syllable range.

Characters outside the convertible ranges — long-vowel mark ー (U+30FC),
combining marks, and iteration marks — are left unchanged. This matches
how Japanese typography actually works: ー is used in both scripts.

Scope: the primitives here are sufficient for Category A.3 hiragana/
katakana interconversion tasks from `ideas/data-verifiable-tasks.md`.
Dakuten/handakuten manipulation (か ↔ が, は ↔ ぱ) involves combining
marks vs precomposed codepoints and is deferred to a later M4b
iteration once the basic pipeline proves useful.
"""

from src.data.tokenizer import _decode_utf8_codepoint


comptime HiraganaStart = 0x3041
comptime HiraganaEnd = 0x3096
comptime KatakanaStart = 0x30A1
comptime KatakanaEnd = 0x30F6
comptime HiraganaKatakanaOffset = 0x60


fn is_hiragana(codepoint: Int) -> Bool:
    return codepoint >= HiraganaStart and codepoint <= HiraganaEnd


fn is_katakana(codepoint: Int) -> Bool:
    return codepoint >= KatakanaStart and codepoint <= KatakanaEnd


fn hiragana_to_katakana_codepoint(codepoint: Int) raises -> Int:
    if not is_hiragana(codepoint):
        raise Error("hiragana_to_katakana_codepoint: codepoint is not hiragana")
    return codepoint + HiraganaKatakanaOffset


fn katakana_to_hiragana_codepoint(codepoint: Int) raises -> Int:
    if not is_katakana(codepoint):
        raise Error("katakana_to_hiragana_codepoint: codepoint is not katakana")
    return codepoint - HiraganaKatakanaOffset


fn convert_hiragana_to_katakana(text: String) raises -> String:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    var result = String("")
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        if is_hiragana(decoded.codepoint):
            result += chr(decoded.codepoint + HiraganaKatakanaOffset)
        else:
            result += chr(decoded.codepoint)
        offset += decoded.byte_length
    return result^


fn convert_katakana_to_hiragana(text: String) raises -> String:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    var result = String("")
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        if is_katakana(decoded.codepoint):
            result += chr(decoded.codepoint - HiraganaKatakanaOffset)
        else:
            result += chr(decoded.codepoint)
        offset += decoded.byte_length
    return result^
