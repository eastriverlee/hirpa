"""Hangul (Korean syllable) primitives for char-level tasks.

Modern Korean writing composes syllables from three slots — 초성
(onset consonant), 중성 (vowel), 종성 (optional final consonant /
받침). The Unicode Hangul Syllables block (U+AC00..U+D7A3) encodes
each composed syllable as a single codepoint, laid out so that:

    codepoint = 0xAC00 + (choseong_index · 588) + (jungseong_index · 28)
                + jongseong_index

where 588 = 21 · 28. `choseong_index ∈ [0, 19)`, `jungseong_index ∈
[0, 21)`, `jongseong_index ∈ [0, 28)` with index 0 meaning "no 종성".

This module gives HIRPA the decompose/compose primitives needed to
implement Category A.2 jamo-level tasks from
`ideas/data-verifiable-tasks.md` (choseong extraction, 받침 check,
jamo count). It does not touch the tokenizer's vocab — the tokenizer
treats each Hangul syllable as a single grapheme token; jamo ops are
task-level reasoning on top of those tokens.

Output codepoints use the Hangul Compatibility Jamo block (U+3130+)
so that emitted jamo characters are the standalone forms a Korean
user would recognize (ㄱ, ㅏ, ㅁ), not the combining-only forms in
U+1100–U+11FF.
"""

from src.data.tokenizer import _decode_utf8_codepoint


comptime HangulSyllableStart = 0xAC00
comptime HangulSyllableEnd = 0xD7A3
comptime ChoseongCount = 19
comptime JungseongCount = 21
comptime JongseongCount = 28
comptime JungseongBlockPerChoseong = JungseongCount * JongseongCount


struct HangulJamoIndices(Copyable, Movable):
    var choseong_index: Int
    var jungseong_index: Int
    var jongseong_index: Int

    def __init__(
        out self,
        choseong_index: Int,
        jungseong_index: Int,
        jongseong_index: Int,
    ):
        self.choseong_index = choseong_index
        self.jungseong_index = jungseong_index
        self.jongseong_index = jongseong_index


def is_hangul_syllable(codepoint: Int) -> Bool:
    return codepoint >= HangulSyllableStart and codepoint <= HangulSyllableEnd


def decompose_hangul_syllable(codepoint: Int) raises -> HangulJamoIndices:
    if not is_hangul_syllable(codepoint):
        raise Error("decompose_hangul_syllable: codepoint is not a Hangul syllable")
    var syllable_offset = codepoint - HangulSyllableStart
    var jongseong_index = syllable_offset % JongseongCount
    var remaining = syllable_offset // JongseongCount
    var jungseong_index = remaining % JungseongCount
    var choseong_index = remaining // JungseongCount
    return HangulJamoIndices(choseong_index, jungseong_index, jongseong_index)


def compose_hangul_syllable(
    choseong_index: Int,
    jungseong_index: Int,
    jongseong_index: Int,
) raises -> Int:
    if choseong_index < 0 or choseong_index >= ChoseongCount:
        raise Error("compose_hangul_syllable: choseong_index out of range")
    if jungseong_index < 0 or jungseong_index >= JungseongCount:
        raise Error("compose_hangul_syllable: jungseong_index out of range")
    if jongseong_index < 0 or jongseong_index >= JongseongCount:
        raise Error("compose_hangul_syllable: jongseong_index out of range")
    return (
        HangulSyllableStart
        + choseong_index * JungseongBlockPerChoseong
        + jungseong_index * JongseongCount
        + jongseong_index
    )


def has_batchim(codepoint: Int) raises -> Bool:
    var indices = decompose_hangul_syllable(codepoint)
    return indices.jongseong_index != 0


def hangul_syllable_codepoints(text: String) raises -> List[Int]:
    var codepoints = List[Int]()
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        if is_hangul_syllable(decoded.codepoint):
            codepoints.append(decoded.codepoint)
        offset += decoded.byte_length
    return codepoints^


def count_hangul_syllables(text: String) raises -> Int:
    return len(hangul_syllable_codepoints(text))


def choseong_compatibility_codepoint(choseong_index: Int) raises -> Int:
    # 초성 lookup table — Hangul Compatibility Jamo codepoints. The
    # mapping is *not* linear because HCJ interleaves single/double
    # consonants; doing this by index table avoids a long branching
    # chain and matches the canonical table from Unicode TR 29.
    if choseong_index < 0 or choseong_index >= ChoseongCount:
        raise Error("choseong_compatibility_codepoint: index out of range")
    var table = _choseong_codepoint_table()
    return table[choseong_index]


def jungseong_compatibility_codepoint(jungseong_index: Int) raises -> Int:
    if jungseong_index < 0 or jungseong_index >= JungseongCount:
        raise Error("jungseong_compatibility_codepoint: index out of range")
    return 0x314F + jungseong_index


def jongseong_compatibility_codepoint(jongseong_index: Int) raises -> Int:
    # 종성 index 0 means "no 받침" — caller must check with has_batchim
    # first. For index 1..27 the HCJ codepoints are returned via table.
    if jongseong_index <= 0 or jongseong_index >= JongseongCount:
        raise Error("jongseong_compatibility_codepoint: index must be in [1, 27]")
    var table = _jongseong_codepoint_table()
    return table[jongseong_index - 1]


def _choseong_codepoint_table() -> List[Int]:
    var table = List[Int]()
    table.append(0x3131)  # ㄱ
    table.append(0x3132)  # ㄲ
    table.append(0x3134)  # ㄴ
    table.append(0x3137)  # ㄷ
    table.append(0x3138)  # ㄸ
    table.append(0x3139)  # ㄹ
    table.append(0x3141)  # ㅁ
    table.append(0x3142)  # ㅂ
    table.append(0x3143)  # ㅃ
    table.append(0x3145)  # ㅅ
    table.append(0x3146)  # ㅆ
    table.append(0x3147)  # ㅇ
    table.append(0x3148)  # ㅈ
    table.append(0x3149)  # ㅉ
    table.append(0x314A)  # ㅊ
    table.append(0x314B)  # ㅋ
    table.append(0x314C)  # ㅌ
    table.append(0x314D)  # ㅍ
    table.append(0x314E)  # ㅎ
    return table^


def _jongseong_codepoint_table() -> List[Int]:
    var table = List[Int]()
    table.append(0x3131)  # ㄱ
    table.append(0x3132)  # ㄲ
    table.append(0x3133)  # ㄳ
    table.append(0x3134)  # ㄴ
    table.append(0x3135)  # ㄵ
    table.append(0x3136)  # ㄶ
    table.append(0x3137)  # ㄷ
    table.append(0x3139)  # ㄹ
    table.append(0x313A)  # ㄺ
    table.append(0x313B)  # ㄻ
    table.append(0x313C)  # ㄼ
    table.append(0x313D)  # ㄽ
    table.append(0x313E)  # ㄾ
    table.append(0x313F)  # ㄿ
    table.append(0x3140)  # ㅀ
    table.append(0x3141)  # ㅁ
    table.append(0x3142)  # ㅂ
    table.append(0x3144)  # ㅄ
    table.append(0x3145)  # ㅅ
    table.append(0x3146)  # ㅆ
    table.append(0x3147)  # ㅇ
    table.append(0x3148)  # ㅈ
    table.append(0x314A)  # ㅊ
    table.append(0x314B)  # ㅋ
    table.append(0x314C)  # ㅌ
    table.append(0x314D)  # ㅍ
    table.append(0x314E)  # ㅎ
    return table^
