"""Validate all 11-language seed JSONL files and mutation stress tests in pure Mojo."""

from std.collections import Dict, List
from std.random import seed as seed_rng

from src.data.infinite_loop import (
    EvolutionArchive,
    LoopConfig,
    filter_generated_candidate,
    mutate_verifiable_seed,
)
from src.data.seed_bank import (
    allowed_axes,
    allowed_languages,
    count_cross_lingual_concepts,
    is_expression_verifier,
    load_seed_bank,
    validate_seed_episode,
)


def main() raises:
    var episodes = load_seed_bank(String("data/seeds"))
    var seen_ids = Dict[String, Bool]()
    var seen_prompts = Dict[String, Bool]()
    var lang_counts = Dict[String, Int]()
    var axis_counts = Dict[String, Int]()
    var verifier_counts = Dict[String, Int]()
    var min_bytes = 1_000_000
    var max_bytes = 0
    var sum_bytes = 0

    for index in range(len(episodes)):
        var episode = episodes[index].copy()
        if episode.id in seen_ids:
            raise Error("Duplicate seed id: " + episode.id)
        seen_ids[episode.id] = True

        var prompt_key = episode.lang + "\t" + episode.prompt
        if prompt_key in seen_prompts:
            raise Error("Duplicate (lang, prompt): " + episode.id)
        seen_prompts[prompt_key] = True

        lang_counts[episode.lang] = lang_counts.get(episode.lang, 0) + 1
        axis_counts[episode.axis] = axis_counts.get(episode.axis, 0) + 1
        verifier_counts[episode.verifier] = verifier_counts.get(episode.verifier, 0) + 1

        var byte_count = episode.byte_length()
        if byte_count < min_bytes:
            min_bytes = byte_count
        if byte_count > max_bytes:
            max_bytes = byte_count
        sum_bytes += byte_count

    var langs = allowed_languages()
    for index in range(len(langs)):
        if not (langs[index] in lang_counts):
            raise Error("Missing language: " + langs[index])

    var axes = allowed_axes()
    for index in range(len(axes)):
        if not (axes[index] in axis_counts):
            raise Error("Missing axis: " + axes[index])

    var concept_stats = count_cross_lingual_concepts(episodes)
    var archive = EvolutionArchive(episodes.copy())
    var config = LoopConfig()
    seed_rng(42)

    var verifiable_count = 0
    var mutation_ok_count = 0
    for index in range(len(episodes)):
        var episode = episodes[index].copy()
        if not is_expression_verifier(episode.verifier):
            continue
        verifiable_count += 1
        var mutated_opt = mutate_verifiable_seed(episode, index)
        if not mutated_opt:
            raise Error("Mutation returned None for " + episode.id)
        var mutated = mutated_opt.value().copy()
        var errors = validate_seed_episode(mutated)
        if len(errors) > 0:
            raise Error("Invalid mutation for " + episode.id + ": " + errors[0])
        var decision = filter_generated_candidate(
            mutated.prompt,
            mutated.target,
            archive,
            config,
            mutated.verifier,
            mutated.expr,
        )
        if not decision.accepted:
            raise Error("Mutation rejected by filter for " + episode.id + ": " + decision.reason)
        mutation_ok_count += 1

    print("total_count:", len(episodes))
    print("language_count:", len(lang_counts))
    print("axis_count:", len(axis_counts))
    print("byte_min:", min_bytes, "byte_max:", max_bytes, "byte_mean:", Float64(sum_bytes) / Float64(len(episodes)))
    print("unique_concept_count:", concept_stats[0], "cross_lingual_concept_count:", concept_stats[1])
    print("mutation_stress_pass:", mutation_ok_count, "/", verifiable_count)
