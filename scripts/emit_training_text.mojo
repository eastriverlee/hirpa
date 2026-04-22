"""Emit verifiable-task examples as plain UTF-8 text, one example per line.

Same manifest/pipeline as `emit_training_tsv.mojo` but writes a format
the Phase 1 `SlidingWindowDataset` can read directly — question and
answer joined by a space separator, one example per line.

Mixing this with TinyStories raw text gives the model exposure to
both natural prose and verifiable-reasoning examples in the same
autoregressive training window.

Usage:
    pixi run mojo run -I . scripts/emit_training_text.mojo \\
        data/manifests/phase0.tsv 100000 data/real/verifiable.txt 42
"""

from std.sys import argv

from std.random import seed

from src.data.phase_manifest import load_manifest, sample_entry
from src.data.pipeline import WordBanks, dispatch_task_example


def main() raises:
    var arguments = argv()
    if len(arguments) < 5:
        print("usage: emit_training_text <manifest> <count> <output> <seed>")
        return

    var manifest_path = String(arguments[1])
    var example_count = atol(String(arguments[2]))
    var output_path = String(arguments[3])
    var seed_value = atol(String(arguments[4]))

    seed(seed_value)

    var manifest = load_manifest(manifest_path)
    print("manifest entries:", len(manifest))

    var banks = WordBanks()

    with open(output_path, "w") as file_handle:
        file_handle.write(
            "# plain-text verifiable examples, one per line (question + ' ' + answer)\n"
        )
        for _ in range(example_count):
            var entry = sample_entry(manifest)
            var example = dispatch_task_example(
                entry.task_name, entry.language_code, banks
            )
            file_handle.write(example.question)
            file_handle.write(String(" "))
            file_handle.write(example.answer)
            file_handle.write(String("\n"))

    print("wrote", example_count, "examples →", output_path)
