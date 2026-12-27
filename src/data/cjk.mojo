"""CJK Unified Ideographs primitives for Chinese / Japanese kanji tasks.

Modern Chinese (Simplified + Traditional) and Japanese kanji share the
CJK Unified Ideographs block at U+4E00..U+9FFF (20,992 codepoints).
This module covers that primary block — CJK Extensions A–I are
out of scope per architecture.md §3.2 (the T2 vocab excludes them).

Scope of this initial cut: range detection, count, and extraction of
CJK ideographs from mixed text. Meaningful kanji-level tasks (stroke
count, pinyin, simplified↔traditional) require external dictionaries
and are deferred.
"""

from src.data.tokenizer import _decode_utf8_codepoint


comptime CjkUnifiedIdeographsStart = 0x4E00
comptime CjkUnifiedIdeographsEnd = 0x9FFF


def is_cjk_ideograph(codepoint: Int) -> Bool:
    return (
        codepoint >= CjkUnifiedIdeographsStart
        and codepoint <= CjkUnifiedIdeographsEnd
    )


def contains_cjk_ideograph(text: String) raises -> Bool:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        if is_cjk_ideograph(decoded.codepoint):
            return True
        offset += decoded.byte_length
    return False


def count_cjk_ideographs(text: String) raises -> Int:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    var count = 0
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        if is_cjk_ideograph(decoded.codepoint):
            count += 1
        offset += decoded.byte_length
    return count


def extract_cjk_ideographs(text: String) raises -> String:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var offset = 0
    var result = String("")
    while offset < total_bytes:
        var decoded = _decode_utf8_codepoint(text, offset)
        if is_cjk_ideograph(decoded.codepoint):
            result += chr(decoded.codepoint)
        offset += decoded.byte_length
    return result^
