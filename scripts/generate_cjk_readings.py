"""Generate data/cjk_readings.tsv from Unicode Unihan database.

Source: https://www.unicode.org/Public/UCD/latest/ucd/Unihan.zip
License: Unicode License (https://www.unicode.org/terms_of_use.html) —
permissive, commercial use OK.

Filter: kanji with JIS X 0208 membership (kIRG_JSource starts with "J0-").
JIS X 0208 is the standard industrial 2-byte Japanese character set and
contains all 2,136 常用漢字 (jōyō) + 863 人名用漢字 (jinmeiyō) plus
additional kanji for business/technical use — roughly 6,355 kanji total.

Output columns (tab-separated):
    codepoint_hex   character   japanese    mandarin    hangul  strokes     definition

- japanese: native Unihan format — mixed katakana (on-yomi) + hiragana
  (kun-yomi), space-separated. E.g. `ゲツ ガツ ガチ つき` for 月.
- mandarin: primary Mandarin pinyin with tone marks. E.g. `yuè`.
- hangul: Korean 한자음 in Hangul. E.g. `월` (colon-suffixed priority
  stripped).
- strokes: total stroke count.
- definition: English gloss (first-line excerpt).
"""

import os
from collections import defaultdict


UNIHAN_DIR = "/tmp/unihan_extracted"
OUTPUT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "data",
    "cjk_readings.tsv",
)

DESIRED_FIELDS = frozenset([
    "kJapanese",
    "kMandarin",
    "kHangul",
    "kDefinition",
    "kIRG_JSource",
    "kTotalStrokes",
])

SOURCE_FILES = [
    "Unihan_Readings.txt",
    "Unihan_IRGSources.txt",
]


def parse_unihan_files(unihanDirectory: str) -> dict[int, dict[str, str]]:
    merged = defaultdict(dict)
    for filename in SOURCE_FILES:
        filepath = os.path.join(unihanDirectory, filename)
        with open(filepath, encoding="utf-8") as fileHandle:
            for line in fileHandle:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 3:
                    continue
                codepointString, fieldName, value = parts
                if fieldName not in DESIRED_FIELDS:
                    continue
                codepoint = int(codepointString[2:], 16)
                merged[codepoint][fieldName] = value
    return merged


def normalize_hangul_field(rawHangulField: str) -> str:
    if not rawHangulField:
        return ""
    return rawHangulField.split(":")[0].strip()


def sanitize_for_tsv(text: str) -> str:
    return text.replace("\t", " ").replace("\n", " ").replace("\r", " ")


def build_rows(parsedData: dict[int, dict[str, str]]) -> list[tuple]:
    rows = []
    for codepoint, fields in parsedData.items():
        japaneseSource = fields.get("kIRG_JSource", "")
        if not japaneseSource.startswith("J0-"):
            continue
        character = chr(codepoint)
        japaneseReading = fields.get("kJapanese", "")
        mandarinPinyin = fields.get("kMandarin", "")
        hangulReading = normalize_hangul_field(fields.get("kHangul", ""))
        strokeCount = fields.get("kTotalStrokes", "")
        definition = sanitize_for_tsv(fields.get("kDefinition", ""))
        rows.append((
            codepoint,
            character,
            japaneseReading,
            mandarinPinyin,
            hangulReading,
            strokeCount,
            definition,
        ))
    rows.sort(key=lambda row: row[0])
    return rows


def write_tsv(rows: list[tuple], outputPath: str) -> None:
    os.makedirs(os.path.dirname(outputPath), exist_ok=True)
    with open(outputPath, "w", encoding="utf-8") as fileHandle:
        fileHandle.write("# CJK readings (JIS X 0208 subset)\n")
        fileHandle.write("# Source: Unicode Unihan database\n")
        fileHandle.write("# License: Unicode License\n")
        fileHandle.write(
            "# Columns: codepoint_hex\tcharacter\tjapanese\tmandarin\thangul\tstrokes\tdefinition\n"
        )
        for row in rows:
            codepoint, character, japanese, mandarin, hangul, strokes, definition = row
            fileHandle.write(
                f"{codepoint:04X}\t{character}\t{japanese}\t{mandarin}\t{hangul}\t{strokes}\t{definition}\n"
            )


def main() -> None:
    parsed = parse_unihan_files(UNIHAN_DIR)
    rows = build_rows(parsed)
    write_tsv(rows, OUTPUT_PATH)
    print(f"Wrote {len(rows)} entries to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
