"""HIRPA memory-array primitive — trait-composed Layer 1.

`MemoryArrayBase` owns the core learnable parameters. `MemoryArrayScratch`
owns per-forward buffers. `HIRPA[R, U]` is the generic model struct,
parameterized on a `ReadStrategy` and a `PlasticityUpdate` strategy.

The forward pipeline has fixed phases; the two trait-dispatched hooks
are the **read** phase (base slow-weight projection vs. Hebbian fused
read) and the **plasticity update** phase (no-op vs. Hebbian outer
product). Future milestones will add `PathStrategy` and `GateModulator`
hooks when PC and Neuromodulation arrive.

Tests: `pixi run mojo run -I . tests/test_memory_array.mojo`
       `pixi run mojo run -I . tests/test_hebbian.mojo`
"""

from std.math import exp, pow, sqrt

from src.tensor import (
    F32,
    Float1D,
    Float2D,
    Float3D,
    Float4D,
    FloatStorage,
    _allocate_normal,
    _allocate_zeros,
    _as_1d,
    _as_2d,
    _as_3d,
    _cumulative_softplus,
    _extract_slot,
    _matmul,
    _matvec,
    _offset_1d,
    _offset_2d,
    _place_slot,
    _sigmoid,
    _silu_inplace,
    _softmax_rows,
    _softplus,
)
from src.model.contracts import (
    GateModulator,
    PathStrategy,
    PlasticityUpdate,
    ReadStrategy,
)
from src.model.brain.sleep import (
    decay_hebbian,
    distill_hebbian_into_slow,
    reset_shallow_slots,
)


struct MemoryArrayBase:
    var d: Int
    var N: Int
    var T_ref: Float32
    var _W_in_storage: FloatStorage
    var _W_out_storage: FloatStorage
    var _w_gate_storage: FloatStorage
    var _gate_bias_storage: FloatStorage
    var _W_q_storage: FloatStorage
    var _W_k_storage: FloatStorage
    var _W_v_storage: FloatStorage
    var _read_bias_storage: FloatStorage
    var _halt_weight_storage: FloatStorage

    def __init__(out self, d: Int, N: Int, T_ref: Float32, init_scale: Float32):
        self.d = d
        self.N = N
        self.T_ref = T_ref
        var two_d = 2 * d
        self._W_in_storage = _allocate_normal(N * two_d * two_d, init_scale)
        self._W_out_storage = _allocate_normal(N * two_d * d, init_scale)
        self._w_gate_storage = _allocate_normal(N * two_d, init_scale)
        self._gate_bias_storage = _allocate_zeros(N)
        self._W_q_storage = _allocate_normal(d * d, init_scale)
        self._W_k_storage = _allocate_normal(d * d, init_scale)
        self._W_v_storage = _allocate_normal(d * d, init_scale)
        self._read_bias_storage = _allocate_zeros(N)
        self._halt_weight_storage = _allocate_zeros(d)

    def W_in(self, slot_index: Int) -> Float2D:
        var two_d = 2 * self.d
        return _offset_2d(self._W_in_storage, slot_index, two_d, two_d)

    def W_out(self, slot_index: Int) -> Float2D:
        return _offset_2d(self._W_out_storage, slot_index, 2 * self.d, self.d)

    def w_gate(self, slot_index: Int) -> Float1D:
        return _offset_1d(self._w_gate_storage, slot_index, 2 * self.d)

    def gate_bias_raw(self) -> Float1D:
        return _as_1d(self._gate_bias_storage, self.N)

    def read_bias_raw(self) -> Float1D:
        return _as_1d(self._read_bias_storage, self.N)

    def W_q(self) -> Float2D:
        return _as_2d(self._W_q_storage, self.d, self.d)

    def W_k(self) -> Float2D:
        return _as_2d(self._W_k_storage, self.d, self.d)

    def W_v(self) -> Float2D:
        return _as_2d(self._W_v_storage, self.d, self.d)

    def halt_weight(self) -> Float1D:
        return _as_1d(self._halt_weight_storage, self.d)

    def __deinit__(deinit self):
        self._W_in_storage.free()
        self._W_out_storage.free()
        self._w_gate_storage.free()
        self._gate_bias_storage.free()
        self._W_q_storage.free()
        self._W_k_storage.free()
        self._W_v_storage.free()
        self._read_bias_storage.free()
        self._halt_weight_storage.free()


struct MemoryArrayScratch:
    var batch: Int
    var d: Int
    var N: Int
    var _mlp_input: FloatStorage
    var _errors: FloatStorage
    var _slot_input: FloatStorage
    var _hidden: FloatStorage
    var _slot_output: FloatStorage
    var _slot_signal: FloatStorage
    var _candidates: FloatStorage
    var _signals: FloatStorage
    var _gate_bias_cumulative: FloatStorage
    var _read_bias_cumulative: FloatStorage
    var _gate: FloatStorage
    var _query: FloatStorage
    var _key: FloatStorage
    var _value: FloatStorage
    var _attention_scores: FloatStorage
    var _attention_weights: FloatStorage
    var _projection_source: FloatStorage
    var _projection_target: FloatStorage
    var _modulation: FloatStorage

    def __init__(out self, batch: Int, N: Int, d: Int):
        self.batch = batch
        self.N = N
        self.d = d
        var two_d = 2 * d
        self._mlp_input = _allocate_zeros(batch * N * two_d)
        self._errors = _allocate_zeros(batch * N * d)
        self._slot_input = _allocate_zeros(batch * two_d)
        self._hidden = _allocate_zeros(batch * two_d)
        self._slot_output = _allocate_zeros(batch * d)
        self._slot_signal = _allocate_zeros(batch)
        self._candidates = _allocate_zeros(batch * N * d)
        self._signals = _allocate_zeros(batch * N)
        self._gate_bias_cumulative = _allocate_zeros(N)
        self._read_bias_cumulative = _allocate_zeros(N)
        self._gate = _allocate_zeros(batch * N)
        self._query = _allocate_zeros(batch * d)
        self._key = _allocate_zeros(batch * N * d)
        self._value = _allocate_zeros(batch * N * d)
        self._attention_scores = _allocate_zeros(batch * N)
        self._attention_weights = _allocate_zeros(batch * N)
        self._projection_source = _allocate_zeros(batch * d)
        self._projection_target = _allocate_zeros(batch * d)
        self._modulation = _allocate_zeros(batch)

    def mlp_input(self) -> Float3D:
        return _as_3d(self._mlp_input, self.batch, self.N, 2 * self.d)

    def errors(self) -> Float3D:
        return _as_3d(self._errors, self.batch, self.N, self.d)

    def slot_input(self) -> Float2D:
        return _as_2d(self._slot_input, self.batch, 2 * self.d)

    def hidden(self) -> Float2D:
        return _as_2d(self._hidden, self.batch, 2 * self.d)

    def slot_output(self) -> Float2D:
        return _as_2d(self._slot_output, self.batch, self.d)

    def slot_signal(self) -> Float1D:
        return _as_1d(self._slot_signal, self.batch)

    def candidates(self) -> Float3D:
        return _as_3d(self._candidates, self.batch, self.N, self.d)

    def signals(self) -> Float2D:
        return _as_2d(self._signals, self.batch, self.N)

    def gate_bias_cumulative(self) -> Float1D:
        return _as_1d(self._gate_bias_cumulative, self.N)

    def read_bias_cumulative(self) -> Float1D:
        return _as_1d(self._read_bias_cumulative, self.N)

    def gate(self) -> Float2D:
        return _as_2d(self._gate, self.batch, self.N)

    def query(self) -> Float2D:
        return _as_2d(self._query, self.batch, self.d)

    def key(self) -> Float3D:
        return _as_3d(self._key, self.batch, self.N, self.d)

    def value(self) -> Float3D:
        return _as_3d(self._value, self.batch, self.N, self.d)

    def attention_scores(self) -> Float2D:
        return _as_2d(self._attention_scores, self.batch, self.N)

    def attention_weights(self) -> Float2D:
        return _as_2d(self._attention_weights, self.batch, self.N)

    def projection_source(self) -> Float2D:
        return _as_2d(self._projection_source, self.batch, self.d)

    def projection_target(self) -> Float2D:
        return _as_2d(self._projection_target, self.batch, self.d)

    def modulation(self) -> Float1D:
        return _as_1d(self._modulation, self.batch)

    def __deinit__(deinit self):
        self._mlp_input.free()
        self._errors.free()
        self._slot_input.free()
        self._hidden.free()
        self._slot_output.free()
        self._slot_signal.free()
        self._candidates.free()
        self._signals.free()
        self._gate_bias_cumulative.free()
        self._read_bias_cumulative.free()
        self._gate.free()
        self._query.free()
        self._key.free()
        self._value.free()
        self._attention_scores.free()
        self._attention_weights.free()
        self._projection_source.free()
        self._projection_target.free()
        self._modulation.free()


@fieldwise_init
struct DefaultPath(PathStrategy):
    def build_mlp_input(
        self,
        mlp_input: Float3D,
        errors: Float3D,
        v_0: Float2D,
        slots: Float3D,
        batch: Int, N: Int, d: Int,
    ) raises:
        # Concatenate the lower-level slot value with the current slot.
        # `errors` is unused — default path has no predictive coding.
        for b in range(batch):
            for k in range(d):
                mlp_input[b, 0, k] = v_0[b, k]
                mlp_input[b, 0, d + k] = slots[b, 0, k]
            for slot_index in range(1, N):
                for k in range(d):
                    mlp_input[b, slot_index, k] = slots[b, slot_index - 1, k]
                    mlp_input[b, slot_index, d + k] = slots[b, slot_index, k]


@fieldwise_init
struct DefaultGate(GateModulator):
    def compute(
        self,
        modulation: Float1D,
        errors: Float3D,
        v_0: Float2D,
        batch: Int, N: Int, d: Int,
    ) raises:
        # Identity modulator: m = 1 for every batch sample.
        for b in range(batch):
            modulation[b] = Float32(1.0)


@fieldwise_init
struct DefaultRead(ReadStrategy):
    def read(
        self,
        u_0: Float2D,
        attention: Float2D,
        slots: Float3D,
        W_v: Float2D,
        hebbian_in: Float4D,
        batch: Int, N: Int, d: Int,
    ) raises:
        # Accumulate u_0 = Σ_i attn_i · (slots_i · W_v) without any H contribution.
        for b in range(batch):
            for row in range(d):
                u_0[b, row] = Float32(0.0)
            for slot_index in range(N):
                var weight = attention[b, slot_index][0]
                for output_index in range(d):
                    var projection: Float32 = 0.0
                    for input_index in range(d):
                        projection = projection + (
                            slots[b, slot_index, input_index][0]
                            * W_v[input_index, output_index][0]
                        )
                    u_0[b, output_index] = u_0[b, output_index][0] + weight * projection


@fieldwise_init
struct NoOpPlasticity(PlasticityUpdate):
    def update(
        self,
        hebbian_out: Float4D,
        hebbian_in: Float4D,
        v_0: Float2D,
        slots: Float3D,
        candidates: Float3D,
        modulation: Float1D,
        batch: Int, N: Int, d: Int,
    ) raises:
        pass


struct HIRPA[
    P: PathStrategy = DefaultPath,
    G: GateModulator = DefaultGate,
    R: ReadStrategy = DefaultRead,
    U: PlasticityUpdate = NoOpPlasticity,
]:
    var base: MemoryArrayBase
    var scratch: MemoryArrayScratch
    var path: Self.P
    var gate: Self.G
    var read: Self.R
    var plasticity: Self.U

    def __init__(
        out self,
        d: Int, N: Int, T_ref: Float32, init_scale: Float32, batch: Int,
        var path: Self.P,
        var gate: Self.G,
        var read: Self.R,
        var plasticity: Self.U,
    ):
        self.base = MemoryArrayBase(d, N, T_ref, init_scale)
        self.scratch = MemoryArrayScratch(batch, N, d)
        self.path = path^
        self.gate = gate^
        self.read = read^
        self.plasticity = plasticity^

    def forward(
        self,
        v_0: Float2D,
        slots: Float3D,
        new_slots: Float3D,
        hebbian_in: Float4D,
        hebbian_out: Float4D,
        u_0: Float2D,
        turn_length: Float32,
    ) raises:
        var batch = self.scratch.batch
        var N = self.base.N
        var d = self.base.d

        _cumulative_softplus(self.scratch.gate_bias_cumulative(), self.base.gate_bias_raw(), N)
        _cumulative_softplus(self.scratch.read_bias_cumulative(), self.base.read_bias_raw(), N)

        self.path.build_mlp_input(
            self.scratch.mlp_input(),
            self.scratch.errors(),
            v_0,
            slots,
            batch, N, d,
        )
        _run_slot_mlps(self.base, self.scratch)

        self.gate.compute(
            self.scratch.modulation(),
            self.scratch.errors(),
            v_0,
            batch, N, d,
        )

        var exponent = turn_length / self.base.T_ref
        _compute_gate(
            self.scratch.gate(), self.scratch.signals(),
            self.scratch.gate_bias_cumulative(),
            self.scratch.modulation(),
            batch, N, exponent,
        )
        _apply_gated_update(
            new_slots, slots, self.scratch.candidates(),
            self.scratch.gate(), batch, N, d,
        )

        _compute_attention(self.base, self.scratch, v_0, new_slots)

        self.read.read(
            u_0,
            self.scratch.attention_weights(),
            new_slots,
            self.base.W_v(),
            hebbian_in,
            batch, N, d,
        )
        self.plasticity.update(
            hebbian_out,
            hebbian_in,
            v_0,
            slots,
            self.scratch.candidates(),
            self.scratch.modulation(),
            batch, N, d,
        )

    def compute_halt_probability(
        self,
        u_0: Float2D,
        modulation: Float1D,
        alpha: Float32,
    ) -> Float32:
        # p_halt = σ(w_halt · u_0 + α·(1 - m^t))   (architecture §2.7)
        # Batch-size-1 version for the recursive CoT loop.
        var halt_weight = self.base.halt_weight()
        var dot_product: Float32 = 0.0
        for k in range(self.base.d):
            dot_product = dot_product + halt_weight[k][0] * u_0[0, k][0]
        var modulation_penalty = alpha * (Float32(1.0) - modulation[0][0])
        var logit = dot_product + modulation_penalty
        return Float32(1.0) / (Float32(1.0) + exp(-logit))

    def sleep_step(
        self,
        slots: Float3D,
        hebbian_in: Float4D,
        hebbian_out: Float4D,
        alpha: Float32,
        beta: Float32,
        shallow_count: Int,
        reset_factor: Float32,
    ) raises:
        # One sleep / consolidation cycle (architecture §2.6).
        # Distill fast-weight knowledge into the slow W_v, decay the fast
        # weights, and partially reset the shallow slots. Replay generation
        # and replay-driven gradient steps are a training-pipeline concern
        # and live elsewhere.
        var batch = self.scratch.batch
        var N = self.base.N
        var d = self.base.d
        distill_hebbian_into_slow(self.base.W_v(), hebbian_in, alpha, batch, N, d)
        decay_hebbian(hebbian_out, hebbian_in, beta, batch, N, d)
        reset_shallow_slots(slots, shallow_count, reset_factor, batch, N, d)


def _compute_gate(
    gate: Float2D, signal: Float2D, gate_bias_cumulative: Float1D,
    modulation: Float1D,
    batch: Int, N: Int, exponent: Float32,
):
    for b in range(batch):
        var m_b = modulation[b][0]
        for slot_index in range(N):
            var raw = _sigmoid(signal[b, slot_index][0] - gate_bias_cumulative[slot_index][0])
            var gated_raw = raw * m_b
            var one_minus_gated = Float32(1.0) - gated_raw
            if one_minus_gated < Float32(1e-6):
                one_minus_gated = Float32(1e-6)
            gate[b, slot_index] = Float32(1.0) - pow(one_minus_gated, exponent)


def _apply_gated_update(
    new_slots: Float3D, slots: Float3D, candidates: Float3D, gate: Float2D,
    batch: Int, N: Int, d: Int,
):
    for b in range(batch):
        for slot_index in range(N):
            var gate_open = gate[b, slot_index][0]
            var gate_keep = Float32(1.0) - gate_open
            for k in range(d):
                new_slots[b, slot_index, k] = (
                    gate_keep * slots[b, slot_index, k][0]
                    + gate_open * candidates[b, slot_index, k][0]
                )


def _compute_attention_scores(
    scores: Float2D, query: Float2D, key: Float3D,
    read_bias_cumulative: Float1D,
    batch: Int, N: Int, d: Int,
):
    var scale = Float32(1.0) / sqrt(Float32(d))
    for b in range(batch):
        for slot_index in range(N):
            var accumulator: Float32 = 0.0
            for k in range(d):
                accumulator = accumulator + query[b, k][0] * key[b, slot_index, k][0]
            scores[b, slot_index] = (
                accumulator * scale + read_bias_cumulative[slot_index][0]
            )


def _run_slot_mlps(base: MemoryArrayBase, scratch: MemoryArrayScratch) raises:
    var batch = scratch.batch
    var N = base.N
    var d = base.d
    var two_d = 2 * d
    var slot_input = scratch.slot_input()
    var hidden = scratch.hidden()
    var slot_output = scratch.slot_output()
    var slot_signal = scratch.slot_signal()
    var signals = scratch.signals()
    for slot_index in range(N):
        _extract_slot(slot_input, scratch.mlp_input(), slot_index, batch, two_d)
        _matmul(hidden, slot_input, base.W_in(slot_index))
        _silu_inplace(hidden, batch, two_d)
        _matmul(slot_output, hidden, base.W_out(slot_index))
        _matvec(slot_signal, hidden, base.w_gate(slot_index), batch, two_d)
        _place_slot(scratch.candidates(), slot_output, slot_index, batch, d)
        for b in range(batch):
            signals[b, slot_index] = slot_signal[b]


def _project_keys(
    base: MemoryArrayBase, scratch: MemoryArrayScratch, slots: Float3D,
) raises:
    var batch = scratch.batch
    var N = base.N
    var d = base.d
    var source = scratch.projection_source()
    var target = scratch.projection_target()
    for slot_index in range(N):
        _extract_slot(source, slots, slot_index, batch, d)
        _matmul(target, source, base.W_k())
        _place_slot(scratch.key(), target, slot_index, batch, d)


def _compute_attention(
    base: MemoryArrayBase,
    scratch: MemoryArrayScratch,
    v_0: Float2D,
    new_slots: Float3D,
) raises:
    var batch = scratch.batch
    var N = base.N
    var d = base.d

    _matmul(scratch.query(), v_0, base.W_q())
    _project_keys(base, scratch, new_slots)
    _compute_attention_scores(
        scratch.attention_scores(), scratch.query(), scratch.key(),
        scratch.read_bias_cumulative(), batch, N, d,
    )
    _softmax_rows(
        scratch.attention_weights(), scratch.attention_scores(), batch, N,
    )
