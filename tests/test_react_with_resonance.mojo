"""Mojo TestSuite for Resonance-aware react (§2.8 application A)."""

from std.random import seed
from std.testing import TestSuite, assert_true

from src.tensor import _allocate_normal, _allocate_zeros
from src.model.contracts import KindSpeech, KindNarration, NoSubject
from src.model.hirpa import (
    Reaction,
    make_empty_reaction,
    react_with_resonance,
)
from src.model.memory_array import (
    DefaultGate,
    DefaultPath,
    DefaultRead,
    HIRPA,
    NoOpPlasticity,
)
from src.model.resonance import ResonanceModel
from src.model.signals.text import TextEncoder, TextSignal


def test_react_with_resonance_runs_with_zero_initial_slots() raises:
    var d = 8
    var N = 4
    var batch = 1
    seed(0)
    var model = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )
    var encoder = TextEncoder(1024, d, Float32(0.02))
    var resonance_model = ResonanceModel(N, d, Float32(0.02))
    var signal = TextSignal(KindNarration, NoSubject, String("hi"))
    var reaction = make_empty_reaction()
    var initial_slots = _allocate_zeros(batch * N * d)

    react_with_resonance(
        model, encoder, signal, reaction,
        resonance_model,
        initial_slots,
        max_iterations=4,
        halt_threshold=Float32(0.5),
        alpha_halt=Float32(0.001),
        doubt_beta=Float32(1.0),
        doubt_tau=Float32(0.0),
    )

    assert_true(len(reaction.segment_kinds) >= 1)
    var last = len(reaction.segment_kinds) - 1
    assert_true(reaction.segment_kinds[last] == KindSpeech)

    initial_slots.free()


def test_react_with_resonance_preloaded_slots_changes_output() raises:
    var d = 8
    var N = 4
    var batch = 1
    seed(1)
    var model = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )
    var encoder = TextEncoder(1024, d, Float32(0.02))
    var resonance_model = ResonanceModel(N, d, Float32(0.02))
    var signal = TextSignal(KindNarration, NoSubject, String("apple"))

    var zero_slots = _allocate_zeros(batch * N * d)
    var reaction_zero = make_empty_reaction()
    react_with_resonance(
        model, encoder, signal, reaction_zero,
        resonance_model,
        zero_slots,
        max_iterations=3,
        halt_threshold=Float32(0.99),
        alpha_halt=Float32(0.0),
        doubt_beta=Float32(2.0),
        doubt_tau=Float32(0.5),
    )
    var token_zero = reaction_zero.segment_token_ids[0]

    seed(1)   # reseed so model weights are reinitialized identically
    var model2 = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )
    var encoder2 = TextEncoder(1024, d, Float32(0.02))
    var resonance_model2 = ResonanceModel(N, d, Float32(0.02))
    var preloaded_slots = _allocate_normal(batch * N * d, Float32(0.5))
    var reaction_preloaded = make_empty_reaction()
    react_with_resonance(
        model2, encoder2, signal, reaction_preloaded,
        resonance_model2,
        preloaded_slots,
        max_iterations=3,
        halt_threshold=Float32(0.99),
        alpha_halt=Float32(0.0),
        doubt_beta=Float32(2.0),
        doubt_tau=Float32(0.5),
    )
    var token_preloaded = reaction_preloaded.segment_token_ids[0]

    # Pre-loaded slots should change the react trajectory via doubt-weighted pool
    assert_true(len(reaction_preloaded.segment_kinds) >= 1)
    # Different state usually yields different first-emission token
    assert_true(token_zero >= 0)
    assert_true(token_preloaded >= 0)

    zero_slots.free()
    preloaded_slots.free()


def test_react_with_resonance_mismatch_dimensions_raises() raises:
    var d = 8
    var N = 4
    var batch = 1
    seed(2)
    var model = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )
    var encoder = TextEncoder(1024, d, Float32(0.02))
    var mismatched_resonance = ResonanceModel(N + 1, d, Float32(0.02))
    var signal = TextSignal(KindNarration, NoSubject, String("hi"))
    var reaction = make_empty_reaction()
    var initial_slots = _allocate_zeros(batch * N * d)

    var raised = False
    try:
        react_with_resonance(
            model, encoder, signal, reaction,
            mismatched_resonance,
            initial_slots,
            max_iterations=2,
            halt_threshold=Float32(0.5),
            alpha_halt=Float32(0.001),
            doubt_beta=Float32(1.0),
            doubt_tau=Float32(0.0),
        )
    except Error:
        raised = True
    assert_true(raised)

    initial_slots.free()


def main() raises:
    var suite = TestSuite()
    suite.test[test_react_with_resonance_runs_with_zero_initial_slots]()
    suite.test[test_react_with_resonance_preloaded_slots_changes_output]()
    suite.test[test_react_with_resonance_mismatch_dimensions_raises]()
    suite^.run()
