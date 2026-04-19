"""End-to-end pipeline sanity check (M4 deliverable).

Verifies the full path from synthetic data generation → tokenizer vocab
build → TextEncoder embedding → HIRPA recursive-CoT `react()`. The
point is to prove every piece composes without surprise: the same
tokenizer that encodes the question's characters also decodes the
model's output tokens.

Scope is deliberately small (d=8, N=4, handful of examples) — the test
asserts shape-level invariants, not learned quality. Learned quality
arrives with M5+ training.
"""

from std.random import seed
from std.testing import TestSuite, assert_true

from src.data.verifiable_tasks import (
    default_ascii_word_bank,
    generate_random_example,
)
from src.model.contracts import (
    KindSpeech,
    KindThought,
    NoSubject,
)
from src.model.hirpa import Reaction, make_empty_reaction, react
from src.model.memory_array import (
    DefaultGate,
    DefaultPath,
    DefaultRead,
    HIRPA,
    NoOpPlasticity,
)
from src.model.signals.text import TextEncoder, TextSignal


def test_generated_example_flows_end_to_end() raises:
    var d = 8
    var N = 4
    var batch = 1
    var vocab_size = 1024
    seed(0)

    var model = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )
    var encoder = TextEncoder(vocab_size, d, Float32(0.02))

    var word_bank = default_ascii_word_bank()
    var example = generate_random_example(word_bank)

    var signal = TextSignal(KindSpeech, NoSubject, example.question)
    var reaction = make_empty_reaction()
    react(
        model, encoder, signal, reaction,
        max_iterations=6,
        halt_threshold=Float32(0.5),
        alpha_halt=Float32(0.001),
    )

    assert_true(len(reaction.segment_kinds) >= 1)
    assert_true(len(reaction.segment_token_ids) == len(reaction.segment_kinds))
    var final_index = len(reaction.segment_kinds) - 1
    assert_true(reaction.segment_kinds[final_index] == KindSpeech)
    for iteration_index in range(len(reaction.segment_token_ids)):
        var token_id = reaction.segment_token_ids[iteration_index]
        assert_true(token_id >= 0)
        assert_true(token_id < vocab_size)


def test_many_generated_examples_all_react_without_error() raises:
    var d = 8
    var N = 4
    var batch = 1
    var vocab_size = 1024
    seed(1)

    var model = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )
    var encoder = TextEncoder(vocab_size, d, Float32(0.02))
    var word_bank = default_ascii_word_bank()

    var example_count = 8
    for _ in range(example_count):
        var example = generate_random_example(word_bank)
        var signal = TextSignal(KindSpeech, NoSubject, example.question)
        var reaction = make_empty_reaction()
        react(
            model, encoder, signal, reaction,
            max_iterations=4,
            halt_threshold=Float32(0.5),
            alpha_halt=Float32(0.001),
        )
        assert_true(len(reaction.segment_kinds) >= 1)


def test_multilingual_text_encodes_with_registered_vocab() raises:
    var d = 8
    var N = 4
    var batch = 1
    var vocab_size = 2048
    seed(2)

    var model = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )
    var encoder = TextEncoder(vocab_size, d, Float32(0.02))
    encoder.register_corpus_text(String("안녕하세요"))
    assert_true(encoder.tokenizer_vocab_size() >= 1024 + 5)

    var signal = TextSignal(KindSpeech, NoSubject, String("안녕"))
    var reaction = make_empty_reaction()
    react(
        model, encoder, signal, reaction,
        max_iterations=4,
        halt_threshold=Float32(0.5),
        alpha_halt=Float32(0.001),
    )
    assert_true(len(reaction.segment_kinds) >= 1)


def main() raises:
    var suite = TestSuite()
    suite.test[test_generated_example_flows_end_to_end]()
    suite.test[test_many_generated_examples_all_react_without_error]()
    suite.test[test_multilingual_text_encodes_with_registered_vocab]()
    suite^.run()
