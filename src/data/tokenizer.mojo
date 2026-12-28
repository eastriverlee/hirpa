"""Grapheme tokenizer for the 11-language vocabulary (architecture §3.2, §3.4).

Scope of M4a: **codepoint-level** tokenization — each Unicode codepoint maps
to one token. Multi-codepoint grapheme clusters (emoji ZWJ sequences,
combining marks) decompose to their constituent codepoint tokens; true
grapheme-cluster segmentation is deferred to a later M4a.1 once M4
verifies the pipeline is otherwise stable.

Vocabulary layout follows §3.4:
- IDs `0..127`: ASCII identity (`'A'` = 65, space = 32, …).
- IDs `128..643`: special tokens (PAD, EOS, UNK, kind anchors — populated
  elsewhere in `src/model/signals/text.mojo`).
- IDs `644..1023`: reserved for future special-token expansion.
- IDs `1024..`: non-ASCII codepoints, assigned in first-seen order as the
  corpus is scanned.

Build-from-corpus flow: `register(codepoint)` during a scan over training
text, then `encode(text)` for any string (registered codepoints map to
their stored ID, unknown non-ASCII codepoints fall back to `<UNK>` = 130).
"""

from std.collections import Dict


comptime TokenUNK = 130
comptime NonAsciiIDStart = 1024


struct CodepointDecoded(Copyable, Movable):
    var codepoint: Int
    var byte_length: Int

    def __init__(out self, codepoint: Int, byte_length: Int):
        self.codepoint = codepoint
        self.byte_length = byte_length


def _decode_utf8_codepoint(text: String, offset: Int) -> CodepointDecoded:
    var bytes = text.as_bytes()
    var total_bytes = len(bytes)
    var first = Int(bytes[offset])
    if first < 0x80:
        return CodepointDecoded(first, 1)
    if (first & 0xE0) == 0xC0 and offset + 1 < total_bytes:
        var second = Int(bytes[offset + 1])
        if (second & 0xC0) == 0x80:
            var codepoint = ((first & 0x1F) << 6) | (second & 0x3F)
            return CodepointDecoded(codepoint, 2)
        return CodepointDecoded(-1, 1)
    if (first & 0xF0) == 0xE0 and offset + 2 < total_bytes:
        var second = Int(bytes[offset + 1])
        var third = Int(bytes[offset + 2])
        if (second & 0xC0) == 0x80 and (third & 0xC0) == 0x80:
            var codepoint = (
                ((first & 0x0F) << 12) | ((second & 0x3F) << 6) | (third & 0x3F)
            )
            return CodepointDecoded(codepoint, 3)
        return CodepointDecoded(-1, 1)
    if (first & 0xF8) == 0xF0 and offset + 3 < total_bytes:
        var second = Int(bytes[offset + 1])
        var third = Int(bytes[offset + 2])
        var fourth = Int(bytes[offset + 3])
        if (
            (second & 0xC0) == 0x80
            and (third & 0xC0) == 0x80
            and (fourth & 0xC0) == 0x80
        ):
            var codepoint = (
                ((first & 0x07) << 18)
                | ((second & 0x3F) << 12)
                | ((third & 0x3F) << 6)
                | (fourth & 0x3F)
            )
            return CodepointDecoded(codepoint, 4)
        return CodepointDecoded(-1, 1)
    return CodepointDecoded(-1, 1)


struct GraphemeTokenizer:
    var _codepoint_to_token: Dict[Int, Int]
    var _token_to_codepoint: List[Int]

    def __init__(out self):
        self._codepoint_to_token = Dict[Int, Int]()
        self._token_to_codepoint = List[Int]()

    def vocab_size(self) -> Int:
        return NonAsciiIDStart + len(self._token_to_codepoint)

    def register(mut self, codepoint: Int) raises -> Int:
        if codepoint < 0:
            return TokenUNK
        if codepoint < 128:
            return codepoint
        if codepoint in self._codepoint_to_token:
            return self._codepoint_to_token[codepoint]
        var assigned_id = NonAsciiIDStart + len(self._token_to_codepoint)
        self._codepoint_to_token[codepoint] = assigned_id
        self._token_to_codepoint.append(codepoint)
        return assigned_id

    def build_from_text(mut self, text: String) raises:
        var bytes = text.as_bytes()
        var total_bytes = len(bytes)
        var offset = 0
        while offset < total_bytes:
            var decoded = _decode_utf8_codepoint(text, offset)
            _ = self.register(decoded.codepoint)
            offset += decoded.byte_length

    def token_count(self, text: String) -> Int:
        var bytes = text.as_bytes()
        var total_bytes = len(bytes)
        var offset = 0
        var token_count = 0
        while offset < total_bytes:
            var decoded = _decode_utf8_codepoint(text, offset)
            offset += decoded.byte_length
            token_count += 1
        return token_count

    def encode(self, text: String, mut output: List[Int]) raises:
        var bytes = text.as_bytes()
        var total_bytes = len(bytes)
        var offset = 0
        while offset < total_bytes:
            var decoded = _decode_utf8_codepoint(text, offset)
            var token_id = self._lookup_token(decoded.codepoint)
            output.append(token_id)
            offset += decoded.byte_length

    def _lookup_token(self, codepoint: Int) raises -> Int:
        if codepoint < 0:
            return TokenUNK
        if codepoint < 128:
            return codepoint
        if codepoint in self._codepoint_to_token:
            return self._codepoint_to_token[codepoint]
        return TokenUNK

    def codepoint_for_token(self, token_id: Int) raises -> Int:
        if token_id < 128:
            return token_id
        if token_id < NonAsciiIDStart:
            raise Error("codepoint_for_token: special-token IDs have no codepoint")
        var offset = token_id - NonAsciiIDStart
        if offset >= len(self._token_to_codepoint):
            raise Error("codepoint_for_token: token_id out of range")
        return self._token_to_codepoint[offset]
