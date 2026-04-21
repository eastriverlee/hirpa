"""Recursive Chain-of-Thought orchestration (architecture §2.7).

`react()` consumes an input `Signal` and produces a `Reaction` — the stream
of `Kind`-labelled segments the model emits. Implements the §2.7 loop:
each iteration runs one `forward` pass with the current `v_0`, decodes the
resulting `u_0` to a token, checks the halt probability, and either emits
a `Thought` segment (feeding `u_0` back as the next iteration's input)
or commits to a final `Speech` segment and breaks.

M3d scope is end-to-end wiring. Encoding is the §2.2 mean-pool fallback
(`encoder_decoder.mean_pool_encode`); decoding is tied-embedding argmax
(`TextEncoder.decode_next_token`). Each iteration emits one token-per-
segment — token merging / multi-char segment generation is deferred until
the inner-recursion upgrade replaces mean pool. The CoT loop itself is
already the one from §2.7 and doesn't change when encoder/decoder
internals upgrade.

Fresh scratch state (slots, fast weights) is allocated per `react()`
call; cross-turn persistence is the caller's concern. Batch fixed to 1
here since each `react()` services one stimulus at a time.
"""

from std.memory import alloc

from src.tensor import (
    F32,
    Float1D,
    Float2D,
    Float3D,
    Float4D,
    FloatStorage,
    _allocate_zeros,
    _as_1d,
    _as_2d,
    _as_3d,
    _as_4d,
)
from src.model.contracts import (
    GateModulator,
    KindSpeech,
    KindThought,
    PathStrategy,
    PlasticityUpdate,
    ReadStrategy,
)
from src.model.encoder_decoder import mean_pool_encode
from src.model.memory_array import HIRPA
from src.model.resonance import (
    ResonanceModel,
    compute_depth_weights,
    compute_resonance_tensor,
    doubt_weighted_mean_pool_encode,
)
from src.model.signals.text import TextEncoder, TextSignal


@fieldwise_init
struct Reaction(Movable, ImplicitlyDestructible):
    var segment_kinds: List[Int]
    var segment_token_ids: List[Int]


fn make_empty_reaction() -> Reaction:
    return Reaction(List[Int](), List[Int]())


fn react[
    P: PathStrategy,
    G: GateModulator,
    R: ReadStrategy,
    U: PlasticityUpdate,
](
    model: HIRPA[P, G, R, U],
    encoder: TextEncoder,
    signal: TextSignal,
    mut reaction: Reaction,
    max_iterations: Int,
    halt_threshold: Float32,
    alpha_halt: Float32,
) raises:
    var d = model.base.d
    var N = model.base.N
    var batch = 1

    var token_count = encoder.token_count(signal.text())
    var char_embedding_storage = _allocate_zeros(token_count * d)
    encoder.encode(signal.text(), char_embedding_storage)
    var v_0_storage = _allocate_zeros(batch * d)
    mean_pool_encode(
        _as_2d(char_embedding_storage, token_count, d),
        _as_2d(v_0_storage, batch, d),
        token_count,
        d,
    )

    var slots_a_storage = _allocate_zeros(batch * N * d)
    var slots_b_storage = _allocate_zeros(batch * N * d)
    var hebbian_a_storage = _allocate_zeros(batch * N * d * d)
    var hebbian_b_storage = _allocate_zeros(batch * N * d * d)
    var u_0_storage = _allocate_zeros(batch * d)

    for iteration in range(max_iterations):
        var reads_from_a = (iteration % 2) == 0
        var slots_in = (
            _as_3d(slots_a_storage, batch, N, d) if reads_from_a
            else _as_3d(slots_b_storage, batch, N, d)
        )
        var slots_out = (
            _as_3d(slots_b_storage, batch, N, d) if reads_from_a
            else _as_3d(slots_a_storage, batch, N, d)
        )
        var hebbian_in = (
            _as_4d(hebbian_a_storage, batch, N, d, d) if reads_from_a
            else _as_4d(hebbian_b_storage, batch, N, d, d)
        )
        var hebbian_out = (
            _as_4d(hebbian_b_storage, batch, N, d, d) if reads_from_a
            else _as_4d(hebbian_a_storage, batch, N, d, d)
        )

        model.forward(
            _as_2d(v_0_storage, batch, d),
            slots_in,
            slots_out,
            hebbian_in,
            hebbian_out,
            _as_2d(u_0_storage, batch, d),
            Float32(1.0),
        )

        var p_halt = model.compute_halt_probability(
            _as_2d(u_0_storage, batch, d),
            model.scratch.modulation(),
            alpha_halt,
        )
        var token_id = encoder.decode_next_token(
            _as_2d(u_0_storage, batch, d)
        )

        var should_halt = (
            p_halt > halt_threshold or iteration == max_iterations - 1
        )
        var segment_kind = KindSpeech if should_halt else KindThought
        reaction.segment_kinds.append(segment_kind)
        reaction.segment_token_ids.append(token_id)

        if should_halt:
            break

        for feature_index in range(batch * d):
            v_0_storage[feature_index] = u_0_storage[feature_index]

    char_embedding_storage.free()
    v_0_storage.free()
    slots_a_storage.free()
    slots_b_storage.free()
    hebbian_a_storage.free()
    hebbian_b_storage.free()
    u_0_storage.free()


fn react_with_resonance[
    P: PathStrategy,
    G: GateModulator,
    R: ReadStrategy,
    U: PlasticityUpdate,
](
    model: HIRPA[P, G, R, U],
    encoder: TextEncoder,
    signal: TextSignal,
    mut reaction: Reaction,
    resonance_model: ResonanceModel,
    initial_slots_storage: FloatStorage,
    max_iterations: Int,
    halt_threshold: Float32,
    alpha_halt: Float32,
    doubt_beta: Float32,
    doubt_tau: Float32,
) raises:
    """Resonance-aware react: doubt-weighted input pool at iteration 0.

    When `initial_slots_storage` carries zeros (fresh state), the
    doubt-weighted mean pool reduces to the plain mean pool (ResonanceModel
    predictions are all zero → uniform weights). When slots are pre-loaded
    with trained belief state, the resonance filter suppresses tokens that
    contradict those beliefs before the forward pass sees them. This is
    application (A) from architecture.md §2.8.

    Applications (B) gate modulation and (C) read-attention bias are not
    applied here — they require integration inside `HIRPA.forward` itself
    and land in a future step.
    """
    if resonance_model.slot_count() != model.base.N:
        raise Error("react_with_resonance: resonance slot_count mismatches model N")
    if resonance_model.embedding_dim() != model.base.d:
        raise Error("react_with_resonance: resonance embedding_dim mismatches model d")

    var d = model.base.d
    var N = model.base.N
    var batch = 1

    var token_count = encoder.token_count(signal.text())
    var char_embedding_storage = _allocate_zeros(token_count * d)
    encoder.encode(signal.text(), char_embedding_storage)

    var resonance_storage = _allocate_zeros(token_count * N)
    compute_resonance_tensor(
        _as_2d(char_embedding_storage, token_count, d),
        _as_2d(initial_slots_storage, N, d),
        resonance_model,
        _as_2d(resonance_storage, token_count, N),
        token_count,
    )

    var depth_weights_storage = _allocate_zeros(N)
    compute_depth_weights(
        resonance_model.depth_weight_storage(),
        _as_1d(depth_weights_storage, N),
        N,
    )

    var v_0_storage = _allocate_zeros(batch * d)
    doubt_weighted_mean_pool_encode(
        _as_2d(char_embedding_storage, token_count, d),
        _as_2d(resonance_storage, token_count, N),
        _as_1d(depth_weights_storage, N),
        _as_2d(v_0_storage, batch, d),
        token_count, N, d,
        doubt_beta, doubt_tau,
    )

    var slots_a_storage = _allocate_zeros(batch * N * d)
    var slots_b_storage = _allocate_zeros(batch * N * d)
    # Seed slots_a with the caller-provided initial state
    for feature_index in range(batch * N * d):
        slots_a_storage[feature_index] = initial_slots_storage[feature_index]
    var hebbian_a_storage = _allocate_zeros(batch * N * d * d)
    var hebbian_b_storage = _allocate_zeros(batch * N * d * d)
    var u_0_storage = _allocate_zeros(batch * d)

    for iteration in range(max_iterations):
        var reads_from_a = (iteration % 2) == 0
        var slots_in = (
            _as_3d(slots_a_storage, batch, N, d) if reads_from_a
            else _as_3d(slots_b_storage, batch, N, d)
        )
        var slots_out = (
            _as_3d(slots_b_storage, batch, N, d) if reads_from_a
            else _as_3d(slots_a_storage, batch, N, d)
        )
        var hebbian_in = (
            _as_4d(hebbian_a_storage, batch, N, d, d) if reads_from_a
            else _as_4d(hebbian_b_storage, batch, N, d, d)
        )
        var hebbian_out = (
            _as_4d(hebbian_b_storage, batch, N, d, d) if reads_from_a
            else _as_4d(hebbian_a_storage, batch, N, d, d)
        )

        model.forward(
            _as_2d(v_0_storage, batch, d),
            slots_in,
            slots_out,
            hebbian_in,
            hebbian_out,
            _as_2d(u_0_storage, batch, d),
            Float32(1.0),
        )

        var p_halt = model.compute_halt_probability(
            _as_2d(u_0_storage, batch, d),
            model.scratch.modulation(),
            alpha_halt,
        )
        var token_id = encoder.decode_next_token(
            _as_2d(u_0_storage, batch, d)
        )

        var should_halt = (
            p_halt > halt_threshold or iteration == max_iterations - 1
        )
        var segment_kind = KindSpeech if should_halt else KindThought
        reaction.segment_kinds.append(segment_kind)
        reaction.segment_token_ids.append(token_id)

        if should_halt:
            break

        for feature_index in range(batch * d):
            v_0_storage[feature_index] = u_0_storage[feature_index]

    char_embedding_storage.free()
    resonance_storage.free()
    depth_weights_storage.free()
    v_0_storage.free()
    slots_a_storage.free()
    slots_b_storage.free()
    hebbian_a_storage.free()
    hebbian_b_storage.free()
    u_0_storage.free()
