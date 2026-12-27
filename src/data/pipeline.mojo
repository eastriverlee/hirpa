"""End-to-end training-data pipeline.

Ties together the pieces built in `src/data/`:

1. Load a `phase_manifest` describing which generators to call and in
   what weighted mix.
2. Load default word banks for every language.
3. Sample from the manifest N times, dispatching to the matching
   generator.
4. Tokenize each `VerifiableExample` into a `TokenizedExample` using
   a `GraphemeTokenizer`.
5. Write the batch to a TSV file (via `serialization`) so it can be
   reused across training epochs.

The dispatcher covers the top-level `generate_random_*_example`
functions per language. Script-specific micro-tasks (Korean particle,
Japanese dakuten, Hindi matra, Arabic sun letter, arithmetic) are
reachable as separate manifest `task_name`s.
"""

from src.data.batch import (
    TokenizedExample,
    register_example_codepoints,
    tokenize_verifiable_example,
)
from src.data.phase_manifest import ManifestEntry, sample_entry
from src.data.serialization import write_tokenized_examples_to_tsv
from src.data.tokenizer import GraphemeTokenizer
from src.data.verifiable_tasks import (
    VerifiableExample,
    default_arabic_word_bank,
    default_ascii_word_bank,
    default_chinese_word_bank,
    default_european_word_bank,
    default_hindi_word_bank,
    default_hiragana_word_bank,
    default_katakana_word_bank,
    default_korean_word_bank,
    default_russian_word_bank,
    default_swahili_word_bank,
    generate_cjk_count_example,
    generate_devanagari_letter_count_example,
    generate_random_arithmetic_example,
    generate_random_european_example,
    generate_random_example,
    generate_random_japanese_example,
    generate_random_korean_example,
    generate_random_russian_example,
    generate_strip_harakat_example,
)


struct WordBanks(Movable):
    var ascii: List[String]
    var korean: List[String]
    var hiragana: List[String]
    var katakana: List[String]
    var russian: List[String]
    var european: List[String]
    var chinese: List[String]
    var arabic: List[String]
    var hindi: List[String]
    var swahili: List[String]

    def __init__(out self):
        self.ascii = default_ascii_word_bank()
        self.korean = default_korean_word_bank()
        self.hiragana = default_hiragana_word_bank()
        self.katakana = default_katakana_word_bank()
        self.russian = default_russian_word_bank()
        self.european = default_european_word_bank()
        self.chinese = default_chinese_word_bank()
        self.arabic = default_arabic_word_bank()
        self.hindi = default_hindi_word_bank()
        self.swahili = default_swahili_word_bank()

    def __init__(out self, *, deinit move: Self):
        self.ascii = move.ascii^
        self.korean = move.korean^
        self.hiragana = move.hiragana^
        self.katakana = move.katakana^
        self.russian = move.russian^
        self.european = move.european^
        self.chinese = move.chinese^
        self.arabic = move.arabic^
        self.hindi = move.hindi^
        self.swahili = move.swahili^


def dispatch_task_example(
    task_name: String,
    language_code: String,
    banks: WordBanks,
) raises -> VerifiableExample:
    if task_name == String("ascii_random"):
        return generate_random_example(banks.ascii)
    if task_name == String("korean_random"):
        return generate_random_korean_example(banks.korean)
    if task_name == String("japanese_random"):
        return generate_random_japanese_example(banks.hiragana, banks.katakana)
    if task_name == String("russian_random"):
        return generate_random_russian_example(banks.russian)
    if task_name == String("european_random"):
        return generate_random_european_example(banks.european)
    if task_name == String("chinese_count"):
        return generate_cjk_count_example(banks.chinese)
    if task_name == String("arabic_strip_harakat"):
        return generate_strip_harakat_example(banks.arabic)
    if task_name == String("hindi_letter_count"):
        return generate_devanagari_letter_count_example(banks.hindi)
    if task_name == String("swahili_random"):
        return generate_random_example(banks.swahili)
    if task_name == String("arithmetic_random"):
        var chosen_language = (
            String("en") if len(language_code.as_bytes()) == 0
            else language_code
        )
        return generate_random_arithmetic_example(chosen_language)
    raise Error("dispatch_task_example: unknown task_name")


def generate_training_examples(
    manifest: List[ManifestEntry],
    banks: WordBanks,
    example_count: Int,
) raises -> List[VerifiableExample]:
    var examples = List[VerifiableExample]()
    for _ in range(example_count):
        var entry = sample_entry(manifest)
        examples.append(
            dispatch_task_example(entry.task_name, entry.language_code, banks)
        )
    return examples^


def tokenize_examples(
    examples: List[VerifiableExample],
    mut tokenizer: GraphemeTokenizer,
) raises -> List[TokenizedExample]:
    for example_index in range(len(examples)):
        register_example_codepoints(tokenizer, examples[example_index])
    var tokenized_examples = List[TokenizedExample]()
    for example_index in range(len(examples)):
        tokenized_examples.append(
            tokenize_verifiable_example(tokenizer, examples[example_index])
        )
    return tokenized_examples^


def generate_training_dataset(
    manifest: List[ManifestEntry],
    banks: WordBanks,
    mut tokenizer: GraphemeTokenizer,
    example_count: Int,
    output_path: String,
) raises -> Int:
    var examples = generate_training_examples(manifest, banks, example_count)
    var tokenized = tokenize_examples(examples, tokenizer)
    write_tokenized_examples_to_tsv(tokenized, output_path)
    return len(tokenized)
