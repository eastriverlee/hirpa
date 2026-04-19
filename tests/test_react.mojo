"""Mojo TestSuite for HIRPA.react recursive-CoT loop (M3d)."""

from std.random import seed
from std.testing import TestSuite, assert_true

from src.model.contracts import KindSpeech, KindThought, KindNarration, NoSubject
from src.model.hirpa import Reaction, make_empty_reaction, react
from src.model.memory_array import (
    DefaultGate,
    DefaultPath,
    DefaultRead,
    HIRPA,
    NoOpPlasticity,
)
from src.model.signals.text import TextEncoder, TextSignal


def test_react_emits_at_least_one_segment() raises:
    var d = 8
    var N = 4
    var batch = 1
    seed(0)
    var model = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )
    var encoder = TextEncoder(1024, d, Float32(0.02))
    var signal = TextSignal(KindNarration, NoSubject, String("hi"))

    var reaction = make_empty_reaction()
    react(
        model, encoder, signal, reaction,
        max_iterations=8,
        halt_threshold=Float32(0.5),
        alpha_halt=Float32(0.001),
    )

    assert_true(len(reaction.segment_kinds) >= 1)
    assert_true(len(reaction.segment_token_ids) == len(reaction.segment_kinds))


def test_react_final_segment_is_speech() raises:
    var d = 8
    var N = 4
    var batch = 1
    seed(1)
    var model = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )
    var encoder = TextEncoder(1024, d, Float32(0.02))
    var signal = TextSignal(KindNarration, NoSubject, String("test"))

    var reaction = make_empty_reaction()
    react(
        model, encoder, signal, reaction,
        max_iterations=8,
        halt_threshold=Float32(0.5),
        alpha_halt=Float32(0.001),
    )

    var final_index = len(reaction.segment_kinds) - 1
    assert_true(reaction.segment_kinds[final_index] == KindSpeech)


def test_react_earlier_segments_are_thoughts() raises:
    """Pre-final segments (if any) should be Thought kind."""
    var d = 8
    var N = 4
    var batch = 1
    seed(2)
    var model = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )
    var encoder = TextEncoder(1024, d, Float32(0.02))
    var signal = TextSignal(KindNarration, NoSubject, String("hello world"))

    var reaction = make_empty_reaction()
    react(
        model, encoder, signal, reaction,
        max_iterations=16,
        halt_threshold=Float32(0.99),
        alpha_halt=Float32(0.001),
    )

    var count = len(reaction.segment_kinds)
    for iteration in range(count - 1):
        assert_true(reaction.segment_kinds[iteration] == KindThought)


def test_react_respects_max_iterations() raises:
    var d = 8
    var N = 4
    var batch = 1
    seed(3)
    var model = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )
    var encoder = TextEncoder(1024, d, Float32(0.02))
    var signal = TextSignal(KindNarration, NoSubject, String("a"))

    var reaction = make_empty_reaction()
    var max_iterations = 4
    react(
        model, encoder, signal, reaction,
        max_iterations=max_iterations,
        halt_threshold=Float32(0.99),
        alpha_halt=Float32(0.0),
    )

    assert_true(len(reaction.segment_kinds) <= max_iterations)


def test_react_tokens_are_valid_ids() raises:
    var d = 8
    var N = 4
    var batch = 1
    var vocab_size = 512
    seed(4)
    var model = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )
    var encoder = TextEncoder(vocab_size, d, Float32(0.02))
    var signal = TextSignal(KindNarration, NoSubject, String("xyz"))

    var reaction = make_empty_reaction()
    react(
        model, encoder, signal, reaction,
        max_iterations=8,
        halt_threshold=Float32(0.5),
        alpha_halt=Float32(0.001),
    )

    for iteration in range(len(reaction.segment_token_ids)):
        var token_id = reaction.segment_token_ids[iteration]
        assert_true(token_id >= 0)
        assert_true(token_id < vocab_size)


def main() raises:
    var suite = TestSuite()
    suite.test[test_react_emits_at_least_one_segment]()
    suite.test[test_react_final_segment_is_speech]()
    suite.test[test_react_earlier_segments_are_thoughts]()
    suite.test[test_react_respects_max_iterations]()
    suite.test[test_react_tokens_are_valid_ids]()
    suite^.run()
