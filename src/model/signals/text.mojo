"""Text modality plugin (architecture §5.4).

`TextSignal` carries a char-level natural-language segment. `TextEncoder`
tokenizes the text with a `GraphemeTokenizer` and produces `Float2D [T, d]`
via a grapheme embedding table.

Vocab layout (§3.4):
  0..127         : ASCII (identity, so 'A' = 65, ' ' = 32, ...)
  128..643       : special tokens (PAD, EOS, UNK, kind anchors)
  644..1023      : reserved special-token slack
  1024..vocab-1  : non-ASCII graphemes, assigned on first-seen order by
                   the tokenizer as the corpus is scanned

The embedding table is sized to `vocab_size` at construction — the
caller chooses that bound (e.g. 1024 for ASCII-only sanity, or
~40K once the full 11-language corpus scan has registered every
grapheme). Token IDs returned by the tokenizer that fall outside
`[0, vocab_size)` get remapped to `<UNK>` at encode time so the
embedding lookup stays in bounds.

The encoder owns its tokenizer — callers populate the vocab by calling
`register_corpus_text` on the encoder before encoding multilingual
text. For ASCII-only workloads the tokenizer stays empty and every
byte under 128 encodes via identity (no registration needed).
"""


from src.data.tokenizer import GraphemeTokenizer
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

    def __init__(out self, kind: Int, subject_id: Int, var text: String):
        self._kind = kind
        self._subject_id = subject_id
        self._text = text^

    def __init__(out self, *, copy: Self):
        self._kind = copy._kind
        self._subject_id = copy._subject_id
        self._text = copy._text

    def kind(self) -> Int:
        return self._kind

    def subject_id(self) -> Int:
        return self._subject_id

    def text(self) -> String:
        return self._text


struct TextEncoder:
    var _embedding_storage: FloatStorage
    var _vocab_size: Int
    var _d: Int
    var _tokenizer: GraphemeTokenizer

    def __init__(
        out self,
        vocab_size: Int,
        d: Int,
        init_scale: Float32,
    ):
        self._vocab_size = vocab_size
        self._d = d
        self._embedding_storage = _allocate_normal(vocab_size * d, init_scale)
        self._tokenizer = GraphemeTokenizer()

    def __deinit__(deinit self):
        self._embedding_storage.free()

    def register_corpus_text(mut self, text: String) raises:
        self._tokenizer.build_from_text(text)

    def tokenizer_vocab_size(self) -> Int:
        return self._tokenizer.vocab_size()

    def embedding_table(self) -> Float2D:
        return _as_2d(self._embedding_storage, self._vocab_size, self._d)

    def token_count(self, text: String) -> Int:
        return self._tokenizer.token_count(text)

    def encode(self, text: String, mut output_storage: FloatStorage) raises:
        var token_ids = List[Int]()
        self._tokenizer.encode(text, token_ids)
        var embedding = self.embedding_table()
        for token_index in range(len(token_ids)):
            var raw_token_id = token_ids[token_index]
            var safe_token_id = (
                raw_token_id
                if raw_token_id >= 0 and raw_token_id < self._vocab_size
                else TokenUNK
            )
            var row_offset = token_index * self._d
            for feature_index in range(self._d):
                output_storage[row_offset + feature_index] = (
                    embedding[safe_token_id, feature_index][0]
                )

    def decode_next_token(self, u_0: Float2D) -> Int:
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
