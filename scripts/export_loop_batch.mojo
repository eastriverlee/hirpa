"""Export a validated, anchor-balanced training batch and filter model proposals in Mojo.

Usage:
    pixi run mojo run -I . scripts/export_loop_batch.mojo \
        <seed_dir> <out_jsonl> <mutation_rounds> <batch_size> <rng_seed> [candidates_jsonl]
"""

from std.collections import Dict, List
from std.random import random_si64, seed as seed_rng
from std.sys import argv

from src.data.infinite_loop import (
    EvolutionArchive,
    GeneratedEpisode,
    LoopConfig,
    filter_generated_candidate,
    mutate_verifiable_seed,
    select_balanced_training_batch,
)
from src.data.seed_bank import (
    ExprSpec,
    is_expression_verifier,
    json_escape_string,
    load_seed_bank,
    parse_seed_json_line,
)


def _format_training_row(lang: String, prompt: String, target: String) -> String:
    return (
        '{"lang":"'
        + json_escape_string(lang)
        + '","prompt":"'
        + json_escape_string(prompt)
        + '","target":"'
        + json_escape_string(target)
        + '"}'
    )


def _ingest_candidates(
    candidates_path: String,
    mut archive: EvolutionArchive,
    config: LoopConfig,
) raises -> Tuple[Int, Int]:
    var content: String
    try:
        with open(candidates_path, "r") as reader:
            content = reader.read()
    except:
        return (0, 0)

    var accepted_count = 0
    var rejected_count = 0
    var lines = content.split(String("\n"))
    for index in range(len(lines)):
        var line = String(lines[index])
        if len(line.strip()) == 0:
            continue
        try:
            var episode = parse_seed_json_line(line)
            # Quarantine unverified open-ended model proposals so hallucinations cannot poison replay.
            if not is_expression_verifier(episode.verifier):
                rejected_count += 1
                continue
            var decision = filter_generated_candidate(
                episode.prompt,
                episode.target,
                archive,
                config,
                episode.verifier,
                episode.expr,
            )
            if not decision.accepted:
                rejected_count += 1
                continue
            archive.register_accepted(
                GeneratedEpisode(
                    episode.id.copy(),
                    archive.generation_index,
                    String("model_proposal"),
                    episode.lang.copy(),
                    episode.axis.copy(),
                    episode.prompt.copy(),
                    episode.target.copy(),
                    episode.verifier.copy(),
                    0.5,
                    decision.novelty_score,
                    True,
                    String(""),
                ),
                config.novelty_window_size,
            )
            accepted_count += 1
        except:
            rejected_count += 1
            continue
    return (accepted_count, rejected_count)


def main() raises:
    var args = argv()
    if len(args) < 6:
        raise Error(
            "Expected: export_loop_batch.mojo <seed_dir> <out_jsonl> <mutation_rounds> <batch_size> <rng_seed> [candidates_jsonl]"
        )
    var seed_dir = String(args[1])
    var out_jsonl = String(args[2])
    var mutation_rounds = Int(String(args[3]))
    var batch_size = Int(String(args[4]))
    var rng_seed = Int(String(args[5]))
    var candidates_path = String(args[6]) if len(args) >= 7 else String("")

    seed_rng(rng_seed)
    var seeds = load_seed_bank(seed_dir)
    var verifiable_indices = List[Int]()
    for index in range(len(seeds)):
        if is_expression_verifier(seeds[index].verifier):
            verifiable_indices.append(index)

    var archive = EvolutionArchive(seeds.copy())
    var config = LoopConfig()
    var mutation_accepted = 0
    var mutation_rejected = 0

    for round_index in range(mutation_rounds):
        for offset in range(len(verifiable_indices)):
            var parent_index = verifiable_indices[offset]
            var parent = archive.anchor_seeds[parent_index].copy()
            var mutation_id = round_index * 10000 + parent_index
            var mutated_opt = mutate_verifiable_seed(parent, mutation_id)
            if not mutated_opt:
                mutation_rejected += 1
                continue
            var mutated = mutated_opt.value().copy()
            var decision = filter_generated_candidate(
                mutated.prompt,
                mutated.target,
                archive,
                config,
                mutated.verifier,
                mutated.expr,
            )
            if not decision.accepted:
                mutation_rejected += 1
                continue
            archive.register_accepted(
                GeneratedEpisode(
                    mutated.id.copy(),
                    round_index,
                    parent.id.copy(),
                    mutated.lang.copy(),
                    mutated.axis.copy(),
                    mutated.prompt.copy(),
                    mutated.target.copy(),
                    mutated.verifier.copy(),
                    0.5,
                    decision.novelty_score,
                    True,
                    String(""),
                ),
                config.novelty_window_size,
            )
            mutation_accepted += 1

    var model_accepted = 0
    var model_rejected = 0
    if len(candidates_path) > 0:
        var stats = _ingest_candidates(candidates_path, archive, config)
        model_accepted = stats[0]
        model_rejected = stats[1]

    var batch = select_balanced_training_batch(archive, batch_size, config)
    var lang_counts = Dict[String, Int]()
    with open(out_jsonl, "w") as writer:
        for index in range(len(batch)):
            var sample = batch[index].copy()
            lang_counts[sample.lang] = lang_counts.get(sample.lang, 0) + 1
            writer.write(_format_training_row(sample.lang, sample.prompt, sample.target))
            writer.write(String("\n"))

    print(
        "exported:", len(batch),
        "anchor_seeds:", len(archive.anchor_seeds),
        "mutation_accepted:", mutation_accepted,
        "mutation_rejected:", mutation_rejected,
        "model_accepted:", model_accepted,
        "model_rejected:", model_rejected,
        "languages:", len(lang_counts),
    )
