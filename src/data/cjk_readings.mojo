"""CJK character readings loader (Japanese on/kun, Mandarin pinyin, Korean hanja).

Loads `data/cjk_readings.tsv` at runtime. The TSV is generated once by
`scripts/generate_cjk_readings.py` from the Unicode Unihan database
(Unicode License — permissive) and committed to the repo so that tests
do not require network access or external tooling.

Filter scope: **JIS X 0208** (6,356 kanji) — the standard industrial
2-byte Japanese character set. Covers all 2,136 常用漢字 (jōyō) plus
all 863 人名用漢字 (jinmeiyō) plus additional kanji used in business,
technical, and classical contexts. This is a superset of what everyday
Japanese text needs and what a char-level model should be able to
handle as input.

Per-entry fields:
- `codepoint`: Int, the Unicode codepoint.
- `japanese`: mixed katakana (on-yomi) + hiragana (kun-yomi), space-
  separated, Unihan's native format. E.g. `"ゲツ ガツ ガチ つき"` for 月.
- `mandarin`: primary Mandarin pinyin with tone marks. E.g. `"yuè"`.
- `hangul`: Korean 한자음 in Hangul. E.g. `"월"`.
- `strokes`: total stroke count.
- `definition`: English gloss from Unihan.

Lookup cost: O(1) after the one-time load (Dict[Int, List index]).
"""

from std.collections import Dict


struct CjkReading(Copyable, Movable):
    var codepoint: Int
    var japanese: String
    var mandarin: String
    var hangul: String
    var strokes: Int
    var definition: String

    def __init__(
        out self,
        codepoint: Int,
        var japanese: String,
        var mandarin: String,
        var hangul: String,
        strokes: Int,
        var definition: String,
    ):
        self.codepoint = codepoint
        self.japanese = japanese^
        self.mandarin = mandarin^
        self.hangul = hangul^
        self.strokes = strokes
        self.definition = definition^

    def __init__(out self, *, copy: Self):
        self.codepoint = copy.codepoint
        self.japanese = String(copy.japanese)
        self.mandarin = String(copy.mandarin)
        self.hangul = String(copy.hangul)
        self.strokes = copy.strokes
        self.definition = String(copy.definition)

    def __init__(out self, *, deinit move: Self):
        self.codepoint = move.codepoint
        self.japanese = move.japanese^
        self.mandarin = move.mandarin^
        self.hangul = move.hangul^
        self.strokes = move.strokes
        self.definition = move.definition^


struct CjkReadingsTable(Movable):
    var entries: List[CjkReading]
    var codepoint_to_index: Dict[Int, Int]

    def __init__(
        out self,
        var entries: List[CjkReading],
        var codepoint_to_index: Dict[Int, Int],
    ):
        self.entries = entries^
        self.codepoint_to_index = codepoint_to_index^

    def __init__(out self, *, deinit move: Self):
        self.entries = move.entries^
        self.codepoint_to_index = move.codepoint_to_index^

    def size(self) -> Int:
        return len(self.entries)

    def contains(self, codepoint: Int) -> Bool:
        return codepoint in self.codepoint_to_index

    def lookup(self, codepoint: Int) raises -> CjkReading:
        if codepoint not in self.codepoint_to_index:
            raise Error("CjkReadingsTable.lookup: codepoint not in table")
        var index = self.codepoint_to_index[codepoint]
        return self.entries[index].copy()


def _parse_hex_codepoint(hex_string: String) raises -> Int:
    var result = 0
    var bytes = hex_string.as_bytes()
    for byte_index in range(len(bytes)):
        var byte_value = Int(bytes[byte_index])
        if byte_value >= Int(ord("0")) and byte_value <= Int(ord("9")):
            result = result * 16 + (byte_value - Int(ord("0")))
        elif byte_value >= Int(ord("A")) and byte_value <= Int(ord("F")):
            result = result * 16 + (byte_value - Int(ord("A")) + 10)
        elif byte_value >= Int(ord("a")) and byte_value <= Int(ord("f")):
            result = result * 16 + (byte_value - Int(ord("a")) + 10)
        else:
            raise Error("_parse_hex_codepoint: invalid hex digit")
    return result


def _line_is_comment_or_empty(line: String) -> Bool:
    var bytes = line.as_bytes()
    if len(bytes) == 0:
        return True
    return bytes[0] == UInt8(ord("#"))


def load_cjk_readings(path: String) raises -> CjkReadingsTable:
    var entries = List[CjkReading]()
    var codepoint_to_index = Dict[Int, Int]()
    with open(path, "r") as file_handle:
        var content = file_handle.read()
        var lines = content.split(String("\n"))
        for line_index in range(len(lines)):
            var line = String(lines[line_index])
            if _line_is_comment_or_empty(line):
                continue
            var parts = line.split(String("\t"))
            if len(parts) != 7:
                continue
            var codepoint = _parse_hex_codepoint(String(parts[0]))
            var stroke_field = String(parts[5])
            var strokes = (
                atol(stroke_field)
                if len(stroke_field.as_bytes()) > 0 else 0
            )
            var entry_index = len(entries)
            entries.append(CjkReading(
                codepoint,
                String(parts[2]),
                String(parts[3]),
                String(parts[4]),
                strokes,
                String(parts[6]),
            ))
            codepoint_to_index[codepoint] = entry_index
    return CjkReadingsTable(entries^, codepoint_to_index^)


def default_cjk_readings_table() raises -> CjkReadingsTable:
    return load_cjk_readings(String("data/cjk_readings.tsv"))
