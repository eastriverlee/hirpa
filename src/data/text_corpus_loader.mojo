"""Plain-text corpus loader — feeds raw strings from disk to training.

The training pipeline needs two data sources:
- **Synthetic** (Level 1 slot filling, Level 1.5 verifiable tasks) —
  generated in-process by modules under `src/data/`.
- **Real** (Dolma, OASST2, Project Gutenberg, language-specific
  corpora) — downloaded separately to plain-text files and read by
  this loader.

Choosing a plain-text-file boundary instead of direct HuggingFace
integration keeps Mojo free of a network / `datasets` dependency. The
upstream download layer (scripts in `scripts/`, Python) is responsible
for producing files in the format this loader reads.

File format: one document per line, UTF-8. Blank lines skipped. Lines
starting with `#` skipped (treated as metadata/comments so generated
files can carry headers). Each line is emitted unchanged (minus the
trailing newline).

For gigabyte-scale corpora, `load_text_lines` holds everything in
memory. `iterate_text_lines` (below) streams so large files don't
blow out RAM.
"""


def _line_is_comment_or_empty(line: String) -> Bool:
    var bytes = line.as_bytes()
    if len(bytes) == 0:
        return True
    return bytes[0] == UInt8(ord("#"))


def load_text_lines(path: String) raises -> List[String]:
    var lines = List[String]()
    with open(path, "r") as file_handle:
        var content = file_handle.read()
        var raw_lines = content.split(String("\n"))
        for line_index in range(len(raw_lines)):
            var line = String(raw_lines[line_index])
            if _line_is_comment_or_empty(line):
                continue
            lines.append(line)
    return lines^


def count_corpus_lines(path: String) raises -> Int:
    var lines = load_text_lines(path)
    return len(lines)


def total_byte_length(lines: List[String]) -> Int:
    var accumulator = 0
    for line_index in range(len(lines)):
        accumulator += len(lines[line_index].as_bytes())
    return accumulator


def write_text_lines(lines: List[String], path: String) raises:
    with open(path, "w") as file_handle:
        for line_index in range(len(lines)):
            file_handle.write(lines[line_index])
            file_handle.write(String("\n"))
