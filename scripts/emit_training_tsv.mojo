"""Emit a tokenized training TSV from a phase manifest.

Loads a manifest (weight / task / language), dispatches to the
verifiable-task generators in `src/data/pipeline.mojo`, tokenizes
the result with a `GraphemeTokenizer`, and writes the batch to the
output path in the TokenizedExample TSV format that
`scripts/train_phase0.py` consumes.

Usage:
    pixi run mojo run -I . scripts/emit_training_tsv.mojo \\
        data/manifests/phase0.tsv 100000 data/tokenized/phase0.tsv 42

Positional args: <manifest> <example_count> <output_tsv> <seed>
"""

from std.sys import argv

from std.random import seed

from src.data.phase_manifest import load_manifest
from src.data.pipeline import WordBanks, generate_training_dataset
from src.data.tokenizer import GraphemeTokenizer


def main() raises:
    var arguments = argv()
    if len(arguments) < 5:
        print("usage: emit_training_tsv <manifest> <count> <output> <seed>")
        return

    var manifest_path = String(arguments[1])
    var example_count = atol(String(arguments[2]))
    var output_path = String(arguments[3])
    var seed_value = atol(String(arguments[4]))

    seed(seed_value)

    var manifest = load_manifest(manifest_path)
    print("manifest entries:", len(manifest))

    var banks = WordBanks()
    var tokenizer = GraphemeTokenizer()

    var written_count = generate_training_dataset(
        manifest, banks^, tokenizer, example_count, output_path
    )
    print("wrote", written_count, "examples →", output_path)
    print("tokenizer vocab size:", tokenizer.vocab_size())
