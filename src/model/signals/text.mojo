"""Text modality plugin (architecture §5.4).

`TextSignal` carries a char-level natural-language segment. `TextEncoder`
tokenizes the text and produces `Float2D [T, d]` via a grapheme embedding
table.

M3a scope: ASCII-identity tokenization only. Each byte under 128 becomes a
token whose ID equals the byte value (matches §3.4 vocabulary layout).
Bytes at 128+ currently map to `<UNK>`; M4's data pipeline populates the
non-ASCII grapheme table for the 9-language set (§3.2).

Vocab layout this encoder assumes:
  0..127         : ASCII (identity, so 'A' = 65, ' ' = 32, ...)
  128..643       : special tokens (§3.5: PAD, EOS, UNK, kind anchors)
  644..vocab-1   : non-ASCII graphemes (populated by M4)

The embedding table is sized to `vocab_size` at construction. For M3a
sanity a caller passes `vocab_size = 1024` (128 ASCII + 516 specials +
reserved slack).
"""

from std.memory import alloc

from src.tensor import (
    F32,
    Float1D,
    Float2D,
    FloatStorage,
    _allocate_normal,
    _allocate_zeros,
    _as_2d,
)
from src.model.contracts import (
    KindNarration,
    KindSpeech,
    KindThought,
    KindAction,
    NoSubject,
    Signal,
)


comptime TokenPAD = 128
comptime TokenEOS = 129
comptime TokenUNK = 130


struct TextSignal(Signal):
    var _kind: Int
    var _subject_id: Int
    var _text: String

    fn __init__(out self, kind: Int, subject_id: Int, var text: String):
        self._kind = kind
        self._subject_id = subject_id
        self._text = text^

    fn __copyinit__(out self, read copy: Self):
        self._kind = copy._kind
        self._subject_id = copy._subject_id
        self._text = copy._text

    fn kind(self) -> Int:
        return self._kind

    fn subject_id(self) -> Int:
        return self._subject_id

    fn text(self) -> String:
        return self._text


struct TextEncoder:
    var _embedding_storage: FloatStorage
    var _vocab_size: Int
    var _d: Int

    fn __init__(
        out self,
        vocab_size: Int,
        d: Int,
        init_scale: Float32,
    ):
        self._vocab_size = vocab_size
        self._d = d
        self._embedding_storage = _allocate_normal(vocab_size * d, init_scale)

    fn __del__(deinit self):
        self._embedding_storage.free()

    fn embedding_table(self) -> Float2D:
        return _as_2d(self._embedding_storage, self._vocab_size, self._d)

    fn token_count(self, text: String) -> Int:
        # M3a: one token per byte (ASCII identity, non-ASCII → <UNK>).
        return len(text.as_bytes())

    fn encode(self, text: String, output_storage: FloatStorage) raises:
        # Writes `token_count(text) × d` floats into output_storage (caller-
        # owned). Use `token_count` first to size the buffer.
        var byte_count = len(text.as_bytes())
        var embedding = self.embedding_table()
        var bytes = text.as_bytes()
        for byte_index in range(byte_count):
            var byte_value = Int(bytes[byte_index])
            var token_id = byte_value if byte_value < 128 else TokenUNK
            var row_offset = byte_index * self._d
            for feature_index in range(self._d):
                output_storage[row_offset + feature_index] = (
                    embedding[token_id, feature_index][0]
                )

    fn decode_next_token(self, u_0: Float2D) -> Int:
        # Tied-embedding decode: argmax over vocab of dot(u_0[0, :],
        # embedding[token, :]). Single-sample (batch 0). Returns the token
        # ID whose embedding row best matches u_0.
        var embedding = self.embedding_table()
        var best_token = 0
        var best_score = -Float32(1e30)
        for token_id in range(self._vocab_size):
            var score: Float32 = 0.0
            for feature_index in range(self._d):
                score = score + (
                    u_0[0, feature_index][0] * embedding[token_id, feature_index][0]
                )
            if score > best_score:
                best_score = score
                best_token = token_id
        return best_token
