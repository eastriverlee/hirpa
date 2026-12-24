"""Mojo TestSuite for pure-Mojo seed bank validation and infinite loop primitives."""

from std.collections import List
from std.random import seed as seed_rng
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from src.data.infinite_loop import (
    EvolutionArchive,
    LoopConfig,
    byte_shannon_entropy,
    filter_generated_candidate,
    mutate_verifiable_seed,
    score_learnability_band,
    select_balanced_training_batch,
)
from src.data.seed_bank import (
    BindingPair,
    CausalEdge,
    ExprSpec,
    SeedEpisode,
    evaluate_causal_dag,
    evaluate_safe_expr,
    load_seed_bank,
    parse_seed_json_line,
    validate_seed_episode,
)


def _sample_seeds() -> List[SeedEpisode]:
    var seeds = List[SeedEpisode]()

    var bit_expr = ExprSpec()
    bit_expr.present = True
    bit_expr.code = String("(x ^ y) & 15")
    bit_expr.env.append(BindingPair(String("x"), 12))
    bit_expr.env.append(BindingPair(String("y"), 5))
    bit_expr.has_expected = True
    bit_expr.expected = 9
    var bit_concepts = List[String]()
    bit_concepts.append(String("xor"))
    bit_concepts.append(String("bitmask"))
    seeds.append(
        SeedEpisode(
            String("en_001"),
            String("en"),
            String("Latin"),
            String("byte_algo_structure"),
            2,
            String("<obs>x=12, y=5<speech>compute (x ^ y) & 15<thought>"),
            String("1100 ^ 0101 = 1001<answer>9<EOS>"),
            bit_concepts^,
            String("bit_ops"),
            bit_expr^,
        )
    )

    var dag_expr = ExprSpec()
    dag_expr.present = True
    dag_expr.mode = String("binary")
    dag_expr.edges.append(CausalEdge(String("valve"), String("pressure"), 1))
    dag_expr.edges.append(CausalEdge(String("pressure"), String("alarm"), -1))
    dag_expr.interventions.append(BindingPair(String("valve"), 1))
    dag_expr.query = String("alarm")
    dag_expr.has_expected = True
    dag_expr.expected = 0
    var dag_concepts = List[String]()
    dag_concepts.append(String("valve"))
    dag_concepts.append(String("pressure"))
    seeds.append(
        SeedEpisode(
            String("ko_001"),
            String("ko"),
            String("Hangul"),
            String("causal_discovery"),
            2,
            String("<obs>a->b(+1), b->c(-1). do(valve=1)<speech>경보는?<thought>"),
            String("압력이 높아져 경보가 꺼짐.<answer>0<EOS>"),
            dag_concepts^,
            String("causal_dag"),
            dag_expr^,
        )
    )

    var open_concepts = List[String]()
    open_concepts.append(String("buoyancy"))
    open_concepts.append(String("density"))
    seeds.append(
        SeedEpisode(
            String("sw_001"),
            String("sw"),
            String("Latin"),
            String("physical_intuition"),
            1,
            String("<obs>jiwe zito linazama majini; jani linaelea.<speech>kwa nini?<thought>"),
            String("uzito wa kitu na msukumo wa maji huamua kuzama.<answer>uzito<EOS>"),
            open_concepts^,
            String("open_reasoning"),
            ExprSpec(),
        )
    )
    return seeds^


def test_safe_expr_and_causal_dag_verifiers() raises:
    var expr = ExprSpec()
    expr.present = True
    expr.code = String("(a + b) * 3")
    expr.env.append(BindingPair(String("a"), 2))
    expr.env.append(BindingPair(String("b"), 5))
    assert_equal(evaluate_safe_expr(expr), 21)

    var bit_expr = ExprSpec()
    bit_expr.present = True
    bit_expr.code = String("(x ^ y) & 0xff")
    bit_expr.env.append(BindingPair(String("x"), 170))
    bit_expr.env.append(BindingPair(String("y"), 85))
    assert_equal(evaluate_safe_expr(bit_expr), 255)

    var reverse_dag = ExprSpec()
    reverse_dag.present = True
    reverse_dag.mode = String("binary")
    reverse_dag.edges.append(CausalEdge(String("a"), String("b"), 1))
    reverse_dag.edges.append(CausalEdge(String("a"), String("c"), 1))
    reverse_dag.interventions.append(BindingPair(String("b"), 1))
    reverse_dag.query = String("a")
    assert_equal(evaluate_causal_dag(reverse_dag), 0)

    var linear_dag = ExprSpec()
    linear_dag.present = True
    linear_dag.mode = String("linear")
    linear_dag.edges.append(CausalEdge(String("x"), String("y"), 2))
    linear_dag.edges.append(CausalEdge(String("x"), String("z"), 1))
    linear_dag.edges.append(CausalEdge(String("y"), String("w"), -1))
    linear_dag.edges.append(CausalEdge(String("z"), String("w"), 3))
    linear_dag.interventions.append(BindingPair(String("x"), 2))
    linear_dag.query = String("w")
    assert_equal(evaluate_causal_dag(linear_dag), 2)


def test_validate_seed_rejects_bad_tags_and_years() raises:
    var seeds = _sample_seeds()
    var valid_errors = validate_seed_episode(seeds[0])
    assert_equal(len(valid_errors), 0)

    var closing = seeds[2].copy()
    closing.prompt = String("<obs>a=1</obs><speech>ok?<thought>")
    assert_true(len(validate_seed_episode(closing)) > 0)

    var year_leak = seeds[2].copy()
    year_leak.target = String("happened in 1997<EOS>")
    assert_true(len(validate_seed_episode(year_leak)) > 0)

    var product_expr = ExprSpec()
    product_expr.present = True
    product_expr.code = String("a * b")
    product_expr.env.append(BindingPair(String("a"), 40))
    product_expr.env.append(BindingPair(String("b"), 35))
    product_expr.has_expected = True
    product_expr.expected = 1400
    var computed = seeds[0].copy()
    computed.verifier = String("ast_expr")
    computed.target = String("40 * 35 = 1400<answer>1400<EOS>")
    computed.expr = product_expr^
    assert_equal(len(validate_seed_episode(computed)), 0)


def test_filter_blocks_repetition_and_duplicates() raises:
    var archive = EvolutionArchive(_sample_seeds())
    var config = LoopConfig()

    var repeat_target = String("")
    for _ in range(40):
        repeat_target += "aaaa"
    repeat_target += "<EOS>"
    assert_true(byte_shannon_entropy(repeat_target) < config.min_shannon_entropy)

    var rep_decision = filter_generated_candidate(
        String("<obs>a=1<speech>repeat?<thought>"),
        repeat_target,
        archive,
        config,
        String("open_reasoning"),
        ExprSpec(),
    )
    assert_false(rep_decision.accepted)
    assert_equal(rep_decision.reason, String("low_entropy_repetition"))

    var first = archive.anchor_seeds[0].copy()
    var dup_decision = filter_generated_candidate(
        first.prompt, first.target, archive, config, first.verifier, first.expr
    )
    assert_false(dup_decision.accepted)
    assert_equal(dup_decision.reason, String("near_duplicate"))


def test_mutation_preserves_native_prompt_when_bindings_match() raises:
    seed_rng(7)
    var seeds = _sample_seeds()
    var mutated_opt = mutate_verifiable_seed(seeds[0], 1)
    assert_true(Bool(mutated_opt))
    var mutated = mutated_opt.value().copy()
    assert_equal(evaluate_safe_expr(mutated.expr), mutated.expr.expected)
    assert_true(mutated.prompt.byte_length() > 0)
    assert_equal(len(validate_seed_episode(mutated)), 0)


def test_learnability_band_and_balanced_batch() raises:
    var config = LoopConfig()
    var all_true = List[Bool]()
    var all_false = List[Bool]()
    var mixed = List[Bool]()
    for _ in range(4):
        all_true.append(True)
        all_false.append(False)
    mixed.append(True)
    mixed.append(False)
    mixed.append(True)
    mixed.append(False)

    assert_false(score_learnability_band(all_true, config)[0])
    assert_false(score_learnability_band(all_false, config)[0])
    assert_true(score_learnability_band(mixed, config)[0])

    seed_rng(11)
    var archive = EvolutionArchive(_sample_seeds())
    var batch = select_balanced_training_batch(archive, 12, config)
    assert_equal(len(batch), 12)


def test_real_seed_bank_loads_all_448_episodes() raises:
    var episodes = load_seed_bank(String("data/seeds"))
    assert_equal(len(episodes), 448)

    var parsed = parse_seed_json_line(
        String('{"id":"en_t","lang":"en","script":"Latin","axis":"causal_discovery","difficulty":1,"prompt":"<obs>a=1<speech>ok?<thought>","target":"yes<answer>1<EOS>","concepts":["logic","valve"],"verifier":"open_reasoning","expr":null}')
    )
    assert_equal(parsed.id, String("en_t"))
    assert_equal(len(validate_seed_episode(parsed)), 0)


def main() raises:
    var suite = TestSuite()
    suite.test[test_safe_expr_and_causal_dag_verifiers]()
    suite.test[test_validate_seed_rejects_bad_tags_and_years]()
    suite.test[test_filter_blocks_repetition_and_duplicates]()
    suite.test[test_mutation_preserves_native_prompt_when_bindings_match]()
    suite.test[test_learnability_band_and_balanced_batch]()
    suite.test[test_real_seed_bank_loads_all_448_episodes]()
    suite^.run()
