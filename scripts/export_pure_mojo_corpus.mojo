"""Export a large zero-trivia 11-language corpus from existing pure-Mojo generators.

Wraps every generated example in HIRPA's Zero-Trust role-token format
(`<speech>...<answer>...<EOS>` or `<narration>...<EOS>`) so Stage 2 training
never mixes formats across reasoning and script/morphology tasks.

Usage:
    pixi run mojo run -I . scripts/export_pure_mojo_corpus.mojo \
        <manifest_tsv> <train_out> <heldout_out> <train_count> <heldout_count> <seed>
"""

from std.collections import Dict, List
from std.random import random_si64, seed as seed_rng
from std.sys import argv

from src.data.phase_manifest import ManifestEntry, load_manifest, sample_entry
from src.data.pipeline import WordBanks, dispatch_task_example
from src.data.seed_bank import json_escape_string
from src.data.slot_filling import (
    Template,
    default_english_slot_dictionary,
    fill_template,
    parse_template,
)
from src.data.slot_filling_fr import (
    default_french_noun_bank,
    default_french_short_word_bank,
    elide_short_word,
)
from src.data.slot_filling_ko import (
    default_korean_noun_bank,
    default_korean_verb_bank,
    generate_korean_topic_sentence,
    generate_korean_transitive_sentence,
    select_object_particle,
    select_subject_particle,
    select_topic_particle,
)


def _format_corpus_row(lang: String, kind: String, prompt: String, target: String) -> String:
    return (
        '{"lang":"'
        + json_escape_string(lang)
        + '","axis":"'
        + json_escape_string(kind)
        + '","prompt":"'
        + json_escape_string(prompt)
        + '","target":"'
        + json_escape_string(target)
        + '"}'
    )


def _language_for_entry(entry: ManifestEntry) -> String:
    if len(entry.language_code.as_bytes()) > 0:
        return entry.language_code.copy()
    if entry.task_name == "ascii_random":
        return String("en")
    if entry.task_name == "korean_random":
        return String("ko")
    if entry.task_name == "japanese_random":
        return String("ja")
    if entry.task_name == "russian_random":
        return String("ru")
    if entry.task_name == "chinese_count":
        return String("zh")
    if entry.task_name == "arabic_strip_harakat":
        return String("ar")
    if entry.task_name == "hindi_letter_count":
        return String("hi")
    if entry.task_name == "swahili_random":
        return String("sw")
    return String("en")


def _emit_split(
    output_path: String,
    manifest: List[ManifestEntry],
    banks: WordBanks,
    total_count: Int,
) raises -> Dict[String, Int]:
    var ko_nouns = default_korean_noun_bank()
    var ko_verbs = default_korean_verb_bank()
    var fr_shorts = default_french_short_word_bank()
    var fr_nouns = default_french_noun_bank()
    var en_templates = List[Template]()
    en_templates.append(parse_template(String("The {animal} is {color}.")))
    en_templates.append(parse_template(String("I saw a {color} {animal} in the {place}.")))
    en_templates.append(parse_template(String("The {color} {object} is on the {place}.")))
    en_templates.append(parse_template(String("A {animal} eats {food} in the {place}.")))
    var en_dict = default_english_slot_dictionary()
    var lang_counts = Dict[String, Int]()

    var ko_quota = (total_count * 12) // 100
    var fr_quota = (total_count * 8) // 100
    var en_quota = (total_count * 8) // 100
    var manifest_quota = total_count - ko_quota - fr_quota - en_quota

    with open(output_path, "w") as writer:
        for _ in range(manifest_quota):
            var entry = sample_entry(manifest)
            var example = dispatch_task_example(
                entry.task_name, entry.language_code, banks
            )
            var lang = _language_for_entry(entry)
            var prompt = "<speech>" + example.question + "<answer>"
            var target = example.answer + "<EOS>"
            writer.write(_format_corpus_row(lang, entry.task_name, prompt, target))
            writer.write(String("\n"))
            lang_counts[lang] = lang_counts.get(lang, 0) + 1

        for index in range(ko_quota):
            var mode = index % 4
            var prompt: String
            var target: String
            if mode == 0:
                var sentence = generate_korean_topic_sentence(ko_nouns, ko_verbs)
                prompt = String("<narration>")
                target = sentence + "<EOS>"
            elif mode == 1:
                var sentence = generate_korean_transitive_sentence(ko_nouns, ko_verbs)
                prompt = String("<narration>")
                target = sentence + "<EOS>"
            elif mode == 2:
                var noun = ko_nouns[Int(random_si64(0, Int64(len(ko_nouns) - 1)))].copy()
                prompt = "<speech>" + noun + " 뒤에 붙는 목적격 조사(을/를)?<answer>"
                target = select_object_particle(noun) + "<EOS>"
            else:
                var noun = ko_nouns[Int(random_si64(0, Int64(len(ko_nouns) - 1)))].copy()
                var particle = select_subject_particle(noun) if (index % 2 == 0) else select_topic_particle(noun)
                var label = String("주격(이/가)") if (index % 2 == 0) else String("보조사(은/는)")
                prompt = "<speech>" + noun + " 뒤에 붙는 " + label + "?<answer>"
                target = particle + "<EOS>"
            writer.write(_format_corpus_row(String("ko"), String("ko_grammar"), prompt, target))
            writer.write(String("\n"))
            lang_counts[String("ko")] = lang_counts.get(String("ko"), 0) + 1

        for _ in range(fr_quota):
            var short_word = fr_shorts[Int(random_si64(0, Int64(len(fr_shorts) - 1)))].copy()
            var noun = fr_nouns[Int(random_si64(0, Int64(len(fr_nouns) - 1)))].copy()
            var elided = elide_short_word(short_word, noun)
            var prompt = "<speech>élision: " + short_word + " + " + noun + "?<answer>"
            var target = elided + "<EOS>"
            writer.write(_format_corpus_row(String("fr"), String("fr_elision"), prompt, target))
            writer.write(String("\n"))
            lang_counts[String("fr")] = lang_counts.get(String("fr"), 0) + 1

        for _ in range(en_quota):
            var picked = en_templates[Int(random_si64(0, Int64(len(en_templates) - 1)))].copy()
            var sentence = fill_template(picked, en_dict)
            writer.write(
                _format_corpus_row(
                    String("en"),
                    String("en_grammar"),
                    String("<narration>"),
                    sentence + "<EOS>",
                )
            )
            writer.write(String("\n"))
            lang_counts[String("en")] = lang_counts.get(String("en"), 0) + 1
    return lang_counts^


def main() raises:
    var args = argv()
    if len(args) < 7:
        raise Error(
            "Expected: export_pure_mojo_corpus.mojo <manifest> <train_out> <heldout_out> <train_count> <heldout_count> <seed>"
        )
    var manifest_path = String(args[1])
    var train_out = String(args[2])
    var heldout_out = String(args[3])
    var train_count = Int(String(args[4]))
    var heldout_count = Int(String(args[5]))
    var rng_seed = Int(String(args[6]))

    var manifest = load_manifest(manifest_path)
    var banks = WordBanks()

    seed_rng(rng_seed)
    var train_langs = _emit_split(train_out, manifest, banks, train_count)
    seed_rng(rng_seed + 99999)
    var heldout_langs = _emit_split(heldout_out, manifest, banks, heldout_count)

    print("train_rows:", train_count, "train_langs:", len(train_langs))
    print("heldout_rows:", heldout_count, "heldout_langs:", len(heldout_langs))
