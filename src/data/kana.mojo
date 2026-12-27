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

# Small ya/yu/yo combine with the preceding mora (kya, shu, myo, …) and
# don't add a mora of their own. Listed as individual codepoints for
# mora counting in haiku/tanka structure tasks.
comptime HiraganaSmallYa = 0x3083
comptime HiraganaSmallYu = 0x3085
comptime HiraganaSmallYo = 0x3087
comptime KatakanaSmallYa = 0x30E3
comptime KatakanaSmallYu = 0x30E5
comptime KatakanaSmallYo = 0x30E7


def is_hiragana(codepoint: Int) -> Bool:
    return codepoint >= HiraganaStart and codepoint <= HiraganaEnd


def is_katakana(codepoint: Int) -> Bool:
    return codepoint >= KatakanaStart and codepoint <= KatakanaEnd


def hiragana_to_katakana_codepoint(codepoint: Int) raises -> Int:
    if not is_hiragana(codepoint):
        raise Error("hiragana_to_katakana_codepoint: codepoint is not hiragana")
    return codepoint + HiraganaKatakanaOffset


def katakana_to_hiragana_codepoint(codepoint: Int) raises -> Int:
    if not is_katakana(codepoint):
        raise Error("katakana_to_hiragana_codepoint: codepoint is not katakana")
    return codepoint - HiraganaKatakanaOffset


def _is_small_ya_yu_yo(codepoint: Int) -> Bool:
    return (
        codepoint == HiraganaSmallYa
        or codepoint == HiraganaSmallYu
        or codepoint == HiraganaSmallYo
        or codepoint == KatakanaSmallYa
        or codepoint == KatakanaSmallYu
        or codepoint == KatakanaSmallYo
    )


def count_japanese_morae(text: String) raises -> Int:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    var count = 0
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        var codepoint = decoded.codepoint
        if is_hiragana(codepoint) or is_katakana(codepoint):
            if not _is_small_ya_yu_yo(codepoint):
                count += 1
        offset += decoded.byte_length
    return count


def convert_hiragana_to_katakana(text: String) raises -> String:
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


def convert_katakana_to_hiragana(text: String) raises -> String:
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


# Dakuten (濁点) voices an unvoiced consonant — か → が.
# Handakuten (半濁点) converts h- to p- — は → ぱ (H-row only).
#
# Layout in Unicode:
# - K/S/T-row base chars are at even offsets within their row; voiced
#   variant is the next codepoint (base + 1). つ is the one exception:
#   base is 0x3064 (つ), voiced is 0x3065 (づ); 0x3063 (っ, small tsu)
#   is wedged in just before. The (+1) rule still holds for つ→づ.
# - H-row bases take TWO slots above them: base + 1 = voiced (dakuten),
#   base + 2 = p-series (handakuten). So は (0x306F) → ば (0x3070) → ぱ (0x3071).
# - Katakana follows the same structure shifted by `HiraganaKatakanaOffset`.


def _is_hiragana_dakuten_base(codepoint: Int) -> Bool:
    # K-row: か き く け こ
    if codepoint == 0x304B or codepoint == 0x304D or codepoint == 0x304F:
        return True
    if codepoint == 0x3051 or codepoint == 0x3053:
        return True
    # S-row: さ し す せ そ
    if codepoint == 0x3055 or codepoint == 0x3057 or codepoint == 0x3059:
        return True
    if codepoint == 0x305B or codepoint == 0x305D:
        return True
    # T-row: た ち つ て と
    if codepoint == 0x305F or codepoint == 0x3061 or codepoint == 0x3064:
        return True
    if codepoint == 0x3066 or codepoint == 0x3068:
        return True
    # H-row: は ひ ふ へ ほ (also handakuten capable)
    if codepoint == 0x306F or codepoint == 0x3072 or codepoint == 0x3075:
        return True
    if codepoint == 0x3078 or codepoint == 0x307B:
        return True
    return False


def _is_hiragana_handakuten_base(codepoint: Int) -> Bool:
    # Only H-row bases
    if codepoint == 0x306F or codepoint == 0x3072 or codepoint == 0x3075:
        return True
    if codepoint == 0x3078 or codepoint == 0x307B:
        return True
    return False


def can_take_dakuten(codepoint: Int) -> Bool:
    if _is_hiragana_dakuten_base(codepoint):
        return True
    # Katakana mirror: shift offset
    var hiragana_equivalent = codepoint - HiraganaKatakanaOffset
    return _is_hiragana_dakuten_base(hiragana_equivalent)


def can_take_handakuten(codepoint: Int) -> Bool:
    if _is_hiragana_handakuten_base(codepoint):
        return True
    var hiragana_equivalent = codepoint - HiraganaKatakanaOffset
    return _is_hiragana_handakuten_base(hiragana_equivalent)


def add_dakuten_codepoint(codepoint: Int) raises -> Int:
    if not can_take_dakuten(codepoint):
        raise Error("add_dakuten_codepoint: kana cannot take dakuten")
    return codepoint + 1


def add_handakuten_codepoint(codepoint: Int) raises -> Int:
    if not can_take_handakuten(codepoint):
        raise Error("add_handakuten_codepoint: kana cannot take handakuten")
    return codepoint + 2


def _is_hiragana_dakuten_voiced(codepoint: Int) -> Bool:
    if codepoint >= 0x304C and codepoint <= 0x3054 and (codepoint - 0x304C) % 2 == 0:
        return True
    if codepoint >= 0x3056 and codepoint <= 0x305E and (codepoint - 0x3056) % 2 == 0:
        return True
    # T-row voiced: が line is 0x3060, ぢ 0x3062, づ 0x3065, で 0x3067, ど 0x3069
    if codepoint == 0x3060 or codepoint == 0x3062 or codepoint == 0x3065:
        return True
    if codepoint == 0x3067 or codepoint == 0x3069:
        return True
    # H-row voiced: ば び ぶ べ ぼ
    if codepoint == 0x3070 or codepoint == 0x3073 or codepoint == 0x3076:
        return True
    if codepoint == 0x3079 or codepoint == 0x307C:
        return True
    return False


def _is_hiragana_handakuten_voiced(codepoint: Int) -> Bool:
    # ぱ ぴ ぷ ぺ ぽ
    if codepoint == 0x3071 or codepoint == 0x3074 or codepoint == 0x3077:
        return True
    if codepoint == 0x307A or codepoint == 0x307D:
        return True
    return False


def has_dakuten(codepoint: Int) -> Bool:
    if _is_hiragana_dakuten_voiced(codepoint):
        return True
    var hiragana_equivalent = codepoint - HiraganaKatakanaOffset
    return _is_hiragana_dakuten_voiced(hiragana_equivalent)


def has_handakuten(codepoint: Int) -> Bool:
    if _is_hiragana_handakuten_voiced(codepoint):
        return True
    var hiragana_equivalent = codepoint - HiraganaKatakanaOffset
    return _is_hiragana_handakuten_voiced(hiragana_equivalent)


def remove_dakuten_codepoint(codepoint: Int) raises -> Int:
    if not has_dakuten(codepoint):
        raise Error("remove_dakuten_codepoint: codepoint does not carry dakuten")
    return codepoint - 1


def remove_handakuten_codepoint(codepoint: Int) raises -> Int:
    if not has_handakuten(codepoint):
        raise Error("remove_handakuten_codepoint: codepoint does not carry handakuten")
    return codepoint - 2
