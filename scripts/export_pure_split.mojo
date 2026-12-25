"""Export leak-free train anchors, verified mutations, and held-out seeds in Mojo.

Usage:
    pixi run mojo run -I . scripts/export_pure_split.mojo \
        <seed_dir> <out_dir> <mutation_rounds> <rng_seed>
"""

from std.collections import Dict, List
from std.random import seed as seed_rng
from std.sys import argv

from src.data.infinite_loop import (
    EvolutionArchive,
    GeneratedEpisode,
    LoopConfig,
    filter_generated_candidate,
    mutate_verifiable_seed,
)
from src.data.seed_bank import (
    SeedEpisode,
    allowed_languages,
    is_expression_verifier,
    json_escape_string,
    load_seed_bank,
)


def _format_row(episode: SeedEpisode, source: String) -> String:
    return (
        '{"id":"'
        + json_escape_string(episode.id)
        + '","lang":"'
        + json_escape_string(episode.lang)
        + '","axis":"'
        + json_escape_string(episode.axis)
        + '","source":"'
        + json_escape_string(source)
        + '","prompt":"'
        + json_escape_string(episode.prompt)
        + '","target":"'
        + json_escape_string(episode.target)
        + '"}'
    )


def _write_rows(path: String, episodes: List[SeedEpisode], source: String) raises:
    with open(path, "w") as writer:
        for index in range(len(episodes)):
            writer.write(_format_row(episodes[index], source))
            writer.write(String("\n"))


def main() raises:
    var args = argv()
    if len(args) < 5:
        raise Error(
            "Expected: export_pure_split.mojo <seed_dir> <out_dir> <mutation_rounds> <rng_seed>"
        )
    var seed_dir = String(args[1])
    var out_dir = String(args[2])
    var mutation_rounds = Int(String(args[3]))
    var rng_seed = Int(String(args[4]))

    seed_rng(rng_seed)
    var all_seeds = load_seed_bank(seed_dir)
    var lang_seen = Dict[String, Int]()
    var train_anchors = List[SeedEpisode]()
    var heldout_seeds = List[SeedEpisode]()

    for index in range(len(all_seeds)):
        var episode = all_seeds[index].copy()
        var position = lang_seen.get(episode.lang, 0)
        lang_seen[episode.lang] = position + 1
        # Hold out ~10% stratified per language before generating any mutations.
        if position % 10 == 3:
            heldout_seeds.append(episode^)
        else:
            train_anchors.append(episode^)

    var archive = EvolutionArchive(train_anchors.copy())
    var config = LoopConfig()
    var train_mutations = List[SeedEpisode]()
    var rejected_count = 0

    for round_index in range(mutation_rounds):
        for seed_index in range(len(train_anchors)):
            var parent = train_anchors[seed_index].copy()
            if not is_expression_verifier(parent.verifier):
                continue
            var mutated_opt = mutate_verifiable_seed(
                parent, round_index * 10000 + seed_index
            )
            if not mutated_opt:
                rejected_count += 1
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
                rejected_count += 1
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
            train_mutations.append(mutated^)

    _write_rows(out_dir + "/pure_train_anchors.jsonl", train_anchors, String("anchor"))
    _write_rows(out_dir + "/pure_train_mutations.jsonl", train_mutations, String("mutation"))
    _write_rows(out_dir + "/pure_heldout.jsonl", heldout_seeds, String("heldout"))

    print(
        "total_seeds:", len(all_seeds),
        "train_anchors:", len(train_anchors),
        "heldout_seeds:", len(heldout_seeds),
        "train_mutations:", len(train_mutations),
        "rejected_mutations:", rejected_count,
        "languages:", len(allowed_languages()),
    )
