"""Pure Mojo non-exhausting data generation and anti-collapse archive.

Replaces the temporary Python prototype with zero-dependency Mojo primitives:
  - Sorted FNV-1a 64-bit byte 4-gram sets with linear two-pointer Jaccard novelty
  - Byte Shannon entropy + distinct 4-gram ratio floor (blocks repetition collapse)
  - Language-preserving variable substitution for verifiable seed mutations
    (with language-neutral formal fallback when bindings are implicit in prose)
  - Goldilocks pass@k learnability band and inverse-frequency 11-language balancing
"""

from std.collections import Dict, List
from std.math import log
from std.random import random_si64

from src.data.seed_bank import (
    BindingPair,
    CausalEdge,
    DefaultMaxSeedBytes,
    ExprSpec,
    SeedEpisode,
    evaluate_causal_dag,
    evaluate_safe_expr,
    has_ungrounded_trivia_year,
    is_expression_verifier,
    json_escape_string,
    string_contains,
    validate_role_structure,
    verify_expr_spec,
)


comptime FnvOffsetBasis: UInt64 = 14695981039346656037
comptime FnvPrime: UInt64 = 1099511628211


@fieldwise_init
struct LoopConfig(Copyable, Movable):
    var max_utf8_bytes: Int
    var min_shannon_entropy: Float64
    var min_distinct_ngram_ratio: Float64
    var max_jaccard_similarity: Float64
    var min_pass_fraction: Float64
    var max_pass_fraction: Float64
    var anchor_replay_fraction: Float64
    var canary_max_drop: Float64
    var novelty_window_size: Int

    def __init__(out self):
        self.max_utf8_bytes = DefaultMaxSeedBytes
        self.min_shannon_entropy = 2.6
        self.min_distinct_ngram_ratio = 0.55
        self.max_jaccard_similarity = 0.72
        self.min_pass_fraction = 0.25
        self.max_pass_fraction = 0.75
        self.anchor_replay_fraction = 0.40
        self.canary_max_drop = 0.02
        self.novelty_window_size = 256


struct GeneratedEpisode(Copyable, Movable):
    var episode_id: String
    var generation_index: Int
    var parent_seed_id: String
    var lang: String
    var axis: String
    var prompt: String
    var target: String
    var verifier: String
    var pass_rate: Float64
    var novelty_score: Float64
    var accepted: Bool
    var rejection_reason: String

    def __init__(
        out self,
        var episode_id: String,
        generation_index: Int,
        var parent_seed_id: String,
        var lang: String,
        var axis: String,
        var prompt: String,
        var target: String,
        var verifier: String,
        pass_rate: Float64,
        novelty_score: Float64,
        accepted: Bool,
        var rejection_reason: String,
    ):
        self.episode_id = episode_id^
        self.generation_index = generation_index
        self.parent_seed_id = parent_seed_id^
        self.lang = lang^
        self.axis = axis^
        self.prompt = prompt^
        self.target = target^
        self.verifier = verifier^
        self.pass_rate = pass_rate
        self.novelty_score = novelty_score
        self.accepted = accepted
        self.rejection_reason = rejection_reason^

    def __init__(out self, *, copy: Self):
        self.episode_id = copy.episode_id.copy()
        self.generation_index = copy.generation_index
        self.parent_seed_id = copy.parent_seed_id.copy()
        self.lang = copy.lang.copy()
        self.axis = copy.axis.copy()
        self.prompt = copy.prompt.copy()
        self.target = copy.target.copy()
        self.verifier = copy.verifier.copy()
        self.pass_rate = copy.pass_rate
        self.novelty_score = copy.novelty_score
        self.accepted = copy.accepted
        self.rejection_reason = copy.rejection_reason.copy()


struct FilterDecision(Copyable, Movable):
    var accepted: Bool
    var novelty_score: Float64
    var reason: String

    def __init__(out self, accepted: Bool, novelty_score: Float64, var reason: String):
        self.accepted = accepted
        self.novelty_score = novelty_score
        self.reason = reason^

    def __init__(out self, *, copy: Self):
        self.accepted = copy.accepted
        self.novelty_score = copy.novelty_score
        self.reason = copy.reason.copy()


struct TrainingSample(Copyable, Movable):
    var lang: String
    var prompt: String
    var target: String

    def __init__(out self, var lang: String, var prompt: String, var target: String):
        self.lang = lang^
        self.prompt = prompt^
        self.target = target^

    def __init__(out self, *, copy: Self):
        self.lang = copy.lang.copy()
        self.prompt = copy.prompt.copy()
        self.target = copy.target.copy()


def _fnv1a_ngram(raw: Span[UInt8, _], start: Int, width: Int) -> UInt64:
    var digest = FnvOffsetBasis
    for offset in range(width):
        digest = digest ^ UInt64(raw[start + offset])
        digest = digest * FnvPrime
    return digest


def _quicksort_u64(mut values: List[UInt64], low: Int, high: Int):
    if high - low <= 16:
        for outer in range(low + 1, high + 1):
            var key = values[outer]
            var inner = outer - 1
            while inner >= low and values[inner] > key:
                values[inner + 1] = values[inner]
                inner -= 1
            values[inner + 1] = key
        return
    var pivot = values[(low + high) // 2]
    var left = low
    var right = high
    while left <= right:
        while values[left] < pivot:
            left += 1
        while values[right] > pivot:
            right -= 1
        if left <= right:
            var temp = values[left]
            values[left] = values[right]
            values[right] = temp
            left += 1
            right -= 1
    if low < right:
        _quicksort_u64(values, low, right)
    if left < high:
        _quicksort_u64(values, left, high)


def compute_sorted_byte_ngrams(text: String, width: Int = 4) -> List[UInt64]:
    var raw = text.as_bytes()
    var hashes = List[UInt64]()
    if len(raw) == 0:
        return hashes^
    if len(raw) < width:
        hashes.append(_fnv1a_ngram(raw, 0, len(raw)))
        return hashes^
    var total = len(raw) - width + 1
    for start in range(total):
        hashes.append(_fnv1a_ngram(raw, start, width))
    _quicksort_u64(hashes, 0, len(hashes) - 1)
    var unique = List[UInt64]()
    unique.append(hashes[0])
    for index in range(1, len(hashes)):
        if hashes[index] != hashes[index - 1]:
            unique.append(hashes[index])
    return unique^


def distinct_ngram_ratio(text: String, width: Int = 4) -> Float64:
    var raw = text.as_bytes()
    if len(raw) < width:
        return 1.0 if len(raw) > 0 else 0.0
    var total = len(raw) - width + 1
    var unique = compute_sorted_byte_ngrams(text, width)
    return Float64(len(unique)) / Float64(total)


def byte_shannon_entropy(text: String) -> Float64:
    var raw = text.as_bytes()
    if len(raw) == 0:
        return 0.0
    var counts = List[Int]()
    for _ in range(256):
        counts.append(0)
    for index in range(len(raw)):
        counts[Int(raw[index])] += 1
    var total = Float64(len(raw))
    var entropy: Float64 = 0.0
    var log2_base = log(Float64(2.0))
    for bucket in range(256):
        if counts[bucket] == 0:
            continue
        var probability = Float64(counts[bucket]) / total
        entropy -= probability * (log(probability) / log2_base)
    return entropy


def jaccard_similarity(left: List[UInt64], right: List[UInt64]) -> Float64:
    if len(left) == 0 or len(right) == 0:
        return 0.0
    var i = 0
    var j = 0
    var intersection = 0
    while i < len(left) and j < len(right):
        if left[i] == right[j]:
            intersection += 1
            i += 1
            j += 1
        elif left[i] < right[j]:
            i += 1
        else:
            j += 1
    var union_count = len(left) + len(right) - intersection
    if union_count == 0:
        return 0.0
    return Float64(intersection) / Float64(union_count)


struct EvolutionArchive:
    var anchor_seeds: List[SeedEpisode]
    var accepted_pool: List[GeneratedEpisode]
    var seen_ngrams: List[List[UInt64]]
    var generation_index: Int

    def __init__(out self, var anchor_seeds: List[SeedEpisode]):
        self.anchor_seeds = anchor_seeds^
        self.accepted_pool = List[GeneratedEpisode]()
        self.seen_ngrams = List[List[UInt64]]()
        self.generation_index = 0
        for index in range(len(self.anchor_seeds)):
            var combined = (
                self.anchor_seeds[index].prompt + self.anchor_seeds[index].target
            )
            self.seen_ngrams.append(compute_sorted_byte_ngrams(combined))

    def register_accepted(mut self, var episode: GeneratedEpisode, max_window: Int):
        var combined = episode.prompt + episode.target
        self.accepted_pool.append(episode^)
        self.seen_ngrams.append(compute_sorted_byte_ngrams(combined))
        var anchor_count = len(self.anchor_seeds)
        var allowed_total = anchor_count + max_window
        if len(self.seen_ngrams) > allowed_total:
            var trimmed = List[List[UInt64]]()
            for index in range(anchor_count):
                trimmed.append(self.seen_ngrams[index].copy())
            var keep_start = len(self.seen_ngrams) - max_window
            for index in range(keep_start, len(self.seen_ngrams)):
                trimmed.append(self.seen_ngrams[index].copy())
            self.seen_ngrams = trimmed^


def max_similarity_in_archive(
    candidate: List[UInt64], archive: EvolutionArchive, window_size: Int
) -> Float64:
    var total = len(archive.seen_ngrams)
    var start = total - window_size if total > window_size else 0
    var highest: Float64 = 0.0
    for index in range(start, total):
        var score = jaccard_similarity(candidate, archive.seen_ngrams[index])
        if score > highest:
            highest = score
    return highest


def filter_generated_candidate(
    prompt: String,
    target: String,
    archive: EvolutionArchive,
    config: LoopConfig,
    verifier: String,
    expr: ExprSpec,
) -> FilterDecision:
    var role_errors = validate_role_structure(prompt, target)
    if len(role_errors) > 0:
        return FilterDecision(False, 0.0, role_errors[0].copy())

    var combined = prompt + target
    var byte_length = len(combined.as_bytes())
    if byte_length > config.max_utf8_bytes:
        return FilterDecision(
            False, 0.0, "byte_length_exceeded:" + String(byte_length)
        )

    # Short repeated outputs drop sharply in both Shannon entropy and distinct 4-grams.
    if (
        byte_shannon_entropy(target) < config.min_shannon_entropy
        or distinct_ngram_ratio(target) < config.min_distinct_ngram_ratio
    ):
        return FilterDecision(False, 0.0, String("low_entropy_repetition"))

    if has_ungrounded_trivia_year(prompt, target, verifier):
        return FilterDecision(False, 0.0, String("ungrounded_trivia_year"))

    if verifier == "abstention" and (
        not string_contains(target, String("<abstain>"))
        or not string_contains(target, String("UNKNOWN"))
    ):
        return FilterDecision(False, 0.0, String("invalid_abstention_target"))

    if is_expression_verifier(verifier):
        try:
            verify_expr_spec(verifier, expr)
        except error:
            return FilterDecision(False, 0.0, String(error))

    var candidate_ngrams = compute_sorted_byte_ngrams(combined)
    var similarity = max_similarity_in_archive(
        candidate_ngrams, archive, config.novelty_window_size
    )
    var novelty = Float64(1.0) - similarity
    if similarity > config.max_jaccard_similarity:
        return FilterDecision(False, novelty, String("near_duplicate"))
    return FilterDecision(True, novelty, String(""))


def score_learnability_band(pass_flags: List[Bool], config: LoopConfig) -> Tuple[Bool, Float64]:
    if len(pass_flags) == 0:
        return (False, 0.0)
    var hits = 0
    for index in range(len(pass_flags)):
        if pass_flags[index]:
            hits += 1
    var pass_rate = Float64(hits) / Float64(len(pass_flags))
    var in_band = (
        pass_rate >= config.min_pass_fraction
        and pass_rate <= config.max_pass_fraction
    )
    return (in_band, pass_rate)


def _is_ident_boundary(raw: Span[UInt8, _], position: Int) -> Bool:
    if position < 0 or position >= len(raw):
        return True
    var value = raw[position]
    var is_alnum = (
        (value >= UInt8(ord("a")) and value <= UInt8(ord("z")))
        or (value >= UInt8(ord("A")) and value <= UInt8(ord("Z")))
        or (value >= UInt8(ord("0")) and value <= UInt8(ord("9")))
        or value == UInt8(ord("_"))
    )
    return not is_alnum


def _replace_exact_binding(text: String, needle: String, replacement: String) -> Tuple[String, Bool]:
    var hay = text.as_bytes()
    var ned = needle.as_bytes()
    var rep = replacement.as_bytes()
    var out = List[UInt8]()
    var index = 0
    var replaced = False
    while index < len(hay):
        var matched = False
        if index + len(ned) <= len(hay) and _is_ident_boundary(hay, index - 1) and _is_ident_boundary(hay, index + len(ned)):
            matched = True
            for offset in range(len(ned)):
                if hay[index + offset] != ned[offset]:
                    matched = False
                    break
        if matched:
            for offset in range(len(rep)):
                out.append(rep[offset])
            index += len(ned)
            replaced = True
        else:
            out.append(hay[index])
            index += 1
    return (String(unsafe_from_utf8=Span(out)), replaced)


def mutate_verifiable_seed(seed: SeedEpisode, mutation_index: Int) raises -> Optional[SeedEpisode]:
    if not seed.expr.present or not is_expression_verifier(seed.verifier):
        return None

    var new_expr = ExprSpec()
    new_expr.present = True
    new_expr.mode = seed.expr.mode.copy()
    new_expr.has_expected = True

    var prompt: String
    var target: String

    if seed.verifier == "ast_expr" or seed.verifier == "bit_ops":
        new_expr.code = seed.expr.code.copy()
        var preserved_prompt = seed.prompt.copy()
        var all_substituted = len(seed.expr.env) > 0
        var bindings_text = String("")
        for index in range(len(seed.expr.env)):
            var old_pair = seed.expr.env[index].copy()
            var low = Int64(0) if seed.verifier == "bit_ops" else Int64(-16)
            var high = Int64(255) if seed.verifier == "bit_ops" else Int64(64)
            var new_value = Int(random_si64(low, high))
            new_expr.env.append(BindingPair(old_pair.name.copy(), new_value))
            if index > 0:
                bindings_text += ", "
            bindings_text += old_pair.name + "=" + String(new_value)

            var old_assign = old_pair.name + "=" + String(old_pair.value)
            var new_assign = old_pair.name + "=" + String(new_value)
            var replaced_pair = _replace_exact_binding(preserved_prompt, old_assign, new_assign)
            if replaced_pair[1]:
                preserved_prompt = replaced_pair[0].copy()
            else:
                all_substituted = False
        try:
            new_expr.expected = evaluate_safe_expr(new_expr)
        except:
            return None
        if all_substituted:
            prompt = preserved_prompt^
        else:
            prompt = "<obs>" + new_expr.code + "; " + bindings_text + "<action>eval<thought>"
        target = (
            bindings_text
            + " -> "
            + new_expr.code
            + " = "
            + String(new_expr.expected)
            + "<answer>"
            + String(new_expr.expected)
            + "<EOS>"
        )
    else:
        new_expr.query = seed.expr.query.copy()
        var edge_text = String("")
        for index in range(len(seed.expr.edges)):
            var old_edge = seed.expr.edges[index].copy()
            var weight = 1 if random_si64(0, 1) == 0 else -1
            if new_expr.mode == "linear":
                var magnitude = Int(random_si64(1, 3))
                weight = weight * magnitude
            new_expr.edges.append(
                CausalEdge(old_edge.source.copy(), old_edge.destination.copy(), weight)
            )
            if index > 0:
                edge_text += "; "
            var sign_prefix = String("+") if weight > 0 else String("")
            edge_text += (
                old_edge.source + "(" + sign_prefix + String(weight) + ")" + old_edge.destination
            )
        var do_text = String("")
        for index in range(len(seed.expr.interventions)):
            var old_do = seed.expr.interventions[index].copy()
            var low = Int64(-3) if new_expr.mode == "linear" else Int64(0)
            var high = Int64(4) if new_expr.mode == "linear" else Int64(1)
            var value = Int(random_si64(low, high))
            new_expr.interventions.append(BindingPair(old_do.name.copy(), value))
            if index > 0:
                do_text += ", "
            do_text += "do(" + old_do.name + "=" + String(value) + ")"
        try:
            new_expr.expected = evaluate_causal_dag(new_expr)
        except:
            return None
        prompt = (
            "<obs>"
            + edge_text
            + "; "
            + do_text
            + "<action>"
            + new_expr.query
            + "?<thought>"
        )
        target = (
            do_text
            + " -> "
            + new_expr.query
            + "="
            + String(new_expr.expected)
            + "<answer>"
            + String(new_expr.expected)
            + "<EOS>"
        )

    return SeedEpisode(
        seed.id + "_mut" + String(mutation_index),
        seed.lang.copy(),
        seed.script.copy(),
        seed.axis.copy(),
        seed.difficulty,
        prompt^,
        target^,
        seed.concepts.copy(),
        seed.verifier.copy(),
        new_expr^,
    )


def select_balanced_training_batch(
    archive: EvolutionArchive, batch_size: Int, config: LoopConfig
) raises -> List[TrainingSample]:
    var batch = List[TrainingSample]()
    if batch_size <= 0 or len(archive.anchor_seeds) == 0:
        return batch^
    var anchor_quota = Int(Float64(batch_size) * config.anchor_replay_fraction + 0.5)
    if anchor_quota < 1:
        anchor_quota = 1
    if len(archive.accepted_pool) == 0:
        anchor_quota = batch_size
    var generated_quota = batch_size - anchor_quota
    if generated_quota < 0:
        generated_quota = 0

    var anchor_groups = Dict[String, List[Int]]()
    var anchor_langs = List[String]()
    for index in range(len(archive.anchor_seeds)):
        var lang = archive.anchor_seeds[index].lang.copy()
        if lang in anchor_groups:
            var group = anchor_groups[lang].copy()
            group.append(index)
            anchor_groups[lang] = group^
        else:
            var fresh = List[Int]()
            fresh.append(index)
            anchor_groups[lang] = fresh^
            anchor_langs.append(lang^)

    for _ in range(anchor_quota):
        var lang_index = Int(random_si64(0, Int64(len(anchor_langs) - 1)))
        var lang = anchor_langs[lang_index].copy()
        var indices = anchor_groups[lang].copy()
        var pick = indices[Int(random_si64(0, Int64(len(indices) - 1)))]
        var seed = archive.anchor_seeds[pick].copy()
        batch.append(TrainingSample(seed.lang.copy(), seed.prompt.copy(), seed.target.copy()))

    if generated_quota > 0 and len(archive.accepted_pool) > 0:
        var gen_groups = Dict[String, List[Int]]()
        var gen_langs = List[String]()
        for index in range(len(archive.accepted_pool)):
            var lang = archive.accepted_pool[index].lang.copy()
            if lang in gen_groups:
                var group = gen_groups[lang].copy()
                group.append(index)
                gen_groups[lang] = group^
            else:
                var fresh = List[Int]()
                fresh.append(index)
                gen_groups[lang] = fresh^
                gen_langs.append(lang^)
        for _ in range(generated_quota):
            var lang_index = Int(random_si64(0, Int64(len(gen_langs) - 1)))
            var lang = gen_langs[lang_index].copy()
            var indices = gen_groups[lang].copy()
            var pick = indices[Int(random_si64(0, Int64(len(indices) - 1)))]
            var item = archive.accepted_pool[pick].copy()
            batch.append(TrainingSample(item.lang.copy(), item.prompt.copy(), item.target.copy()))
    return batch^


def format_episode_audit_json(episode: GeneratedEpisode) -> String:
    var accepted_text = String("true") if episode.accepted else String("false")
    return (
        '{"episode_id":"'
        + json_escape_string(episode.episode_id)
        + '","generation_index":'
        + String(episode.generation_index)
        + ',"parent_seed_id":"'
        + json_escape_string(episode.parent_seed_id)
        + '","lang":"'
        + json_escape_string(episode.lang)
        + '","axis":"'
        + json_escape_string(episode.axis)
        + '","prompt":"'
        + json_escape_string(episode.prompt)
        + '","target":"'
        + json_escape_string(episode.target)
        + '","verifier":"'
        + json_escape_string(episode.verifier)
        + '","pass_rate":'
        + String(episode.pass_rate)
        + ',"novelty_score":'
        + String(episode.novelty_score)
        + ',"accepted":'
        + accepted_text
        + ',"rejection_reason":"'
        + json_escape_string(episode.rejection_reason)
        + '"}'
    )


def append_audit_jsonl(path: String, records: List[GeneratedEpisode]) raises:
    var existing = String("")
    try:
        with open(path, "r") as reader:
            existing = reader.read()
    except:
        existing = String("")
    with open(path, "w") as writer:
        if len(existing) > 0:
            writer.write(existing)
        for index in range(len(records)):
            writer.write(format_episode_audit_json(records[index]))
            writer.write(String("\n"))
