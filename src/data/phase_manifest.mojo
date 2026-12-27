"""Phase data manifest — declarative mix of task generators and languages.

A training phase picks training examples from a weighted mix of
generators. Rather than hard-coding the mix inside the training loop,
we load it from a simple TSV manifest so different phases (autoencoder
warm-up, GAN, self-play) can declare different data blends without
code changes.

File format (one entry per line, tab-separated):

    <weight>\\t<task_name>\\t<language_code>

Where:
- `weight`: float, relative sampling weight. Absolute scale doesn't
  matter — weights are normalized at sampling time.
- `task_name`: free-form identifier the caller maps to a generator
  function. Examples: `digit_sum`, `addition`, `korean_particle`,
  `french_elision`, `arabic_sun_letter`, `ascii_random`.
- `language_code`: 11-language ISO code (en/ko/ja/zh/es/fr/de/ru/ar/hi/sw)
  or empty string for language-agnostic tasks.

Lines starting with `#` are comments; blank lines are skipped.

Example manifest:

    # phase0 autoencoder warm-up
    0.3\\tascii_random\\t
    0.15\\tkorean_random\\tko
    0.10\\tjapanese_random\\tja
    0.10\\teuropean_random\\tes
    0.10\\tarabic_random\\tar
    0.10\\thindi_random\\thi
    0.15\\tdigit_sum\\ten

Sampling is weighted random; the dispatch from `task_name` +
`language_code` to an actual generator function is left to the caller
(training loop or data pipeline) so new tasks can be added without
touching this module.
"""

from std.random import random_float64


struct ManifestEntry(Copyable, Movable):
    var weight: Float32
    var task_name: String
    var language_code: String

    def __init__(
        out self,
        weight: Float32,
        var task_name: String,
        var language_code: String,
    ):
        self.weight = weight
        self.task_name = task_name^
        self.language_code = language_code^

    def __init__(out self, *, copy: Self):
        self.weight = copy.weight
        self.task_name = String(copy.task_name)
        self.language_code = String(copy.language_code)

    def __init__(out self, *, deinit move: Self):
        self.weight = move.weight
        self.task_name = move.task_name^
        self.language_code = move.language_code^


def _parse_manifest_line(line: String) raises -> ManifestEntry:
    var parts = line.split(String("\t"))
    if len(parts) != 3:
        raise Error("_parse_manifest_line: expected weight\\ttask\\tlanguage")
    var weight_text = String(parts[0])
    var weight = Float32(Float64(atof(weight_text)))
    return ManifestEntry(
        weight,
        String(parts[1]),
        String(parts[2]),
    )


def _line_is_comment_or_empty(line: String) -> Bool:
    var bytes = line.as_bytes()
    if len(bytes) == 0:
        return True
    return bytes[0] == UInt8(ord("#"))


def load_manifest(path: String) raises -> List[ManifestEntry]:
    var entries = List[ManifestEntry]()
    with open(path, "r") as file_handle:
        var content = file_handle.read()
        var lines = content.split(String("\n"))
        for line_index in range(len(lines)):
            var line = String(lines[line_index])
            if _line_is_comment_or_empty(line):
                continue
            entries.append(_parse_manifest_line(line))
    return entries^


def total_weight(entries: List[ManifestEntry]) -> Float32:
    var accumulator: Float32 = 0.0
    for entry_index in range(len(entries)):
        accumulator += entries[entry_index].weight
    return accumulator


def sample_entry(entries: List[ManifestEntry]) raises -> ManifestEntry:
    if len(entries) == 0:
        raise Error("sample_entry: manifest is empty")
    var total = total_weight(entries)
    if total <= Float32(0.0):
        raise Error("sample_entry: total weight is non-positive")
    var target = Float32(Float64(random_float64(0.0, 1.0))) * total
    var cumulative: Float32 = 0.0
    for entry_index in range(len(entries)):
        cumulative += entries[entry_index].weight
        if target <= cumulative:
            return entries[entry_index].copy()
    return entries[len(entries) - 1].copy()
