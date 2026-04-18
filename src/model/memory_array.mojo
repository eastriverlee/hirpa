"""HIRPA memory array primitive — pure Mojo.

`LayoutTensor` is the primary abstraction. Raw pointers live only as heap
storage inside `MemoryArrayState` / `MemoryArrayScratch` and are wrapped
into tensor views at access time. All kernels take `LayoutTensor` values.

Math routes through MAX-native kernels (`linalg.matmul`, `LayoutTensor`,
`std.math`). No Python, no PythonObject, no PyInit bindings.

Tests: `pixi run mojo run -I . tests/test_memory_array.mojo`
"""

from std.algorithm.functional import IndexList
from std.math import exp, log, pow, sqrt
from std.memory import alloc
from std.random import random_float64

from layout import Layout, LayoutTensor, UNKNOWN_VALUE
from layout.runtime_layout import RuntimeLayout
from linalg.matmul import matmul

from src.model.brain_features import read_with_hebbian, update_hebbian_weights


comptime F32 = DType.float32

comptime Layout1D = Layout.row_major(UNKNOWN_VALUE)
comptime Layout2D = Layout.row_major(UNKNOWN_VALUE, UNKNOWN_VALUE)
comptime Layout3D = Layout.row_major(UNKNOWN_VALUE, UNKNOWN_VALUE, UNKNOWN_VALUE)
comptime Layout4D = Layout.row_major(
    UNKNOWN_VALUE, UNKNOWN_VALUE, UNKNOWN_VALUE, UNKNOWN_VALUE
)

comptime Runtime1D = RuntimeLayout[Layout1D]
comptime Runtime2D = RuntimeLayout[Layout2D]
comptime Runtime3D = RuntimeLayout[Layout3D]
comptime Runtime4D = RuntimeLayout[Layout4D]

comptime Float1D = LayoutTensor[F32, Layout1D, MutExternalOrigin]
comptime Float2D = LayoutTensor[F32, Layout2D, MutExternalOrigin]
comptime Float3D = LayoutTensor[F32, Layout3D, MutExternalOrigin]
comptime Float4D = LayoutTensor[F32, Layout4D, MutExternalOrigin]
comptime FloatStorage = UnsafePointer[Scalar[F32], MutExternalOrigin]

comptime HEBBIAN_ETA_INIT_RAW = Float32(-4.595)  # sigmoid(-4.595) ≈ 0.01


fn _as_1d(storage: FloatStorage, length: Int) -> Float1D:
    return Float1D(storage, Runtime1D.row_major(IndexList[1](length)))


fn _as_2d(storage: FloatStorage, rows: Int, cols: Int) -> Float2D:
    return Float2D(storage, Runtime2D.row_major(IndexList[2](rows, cols)))


fn _as_3d(storage: FloatStorage, depth: Int, rows: Int, cols: Int) -> Float3D:
    return Float3D(storage, Runtime3D.row_major(IndexList[3](depth, rows, cols)))


fn _as_4d(
    storage: FloatStorage, a: Int, b: Int, c: Int, d: Int,
) -> Float4D:
    return Float4D(storage, Runtime4D.row_major(IndexList[4](a, b, c, d)))


fn _offset_1d(storage: FloatStorage, index: Int, length: Int) -> Float1D:
    return _as_1d(storage + index * length, length)


fn _offset_2d(
    storage: FloatStorage, index: Int, rows: Int, cols: Int
) -> Float2D:
    return _as_2d(storage + index * rows * cols, rows, cols)


fn _allocate_zeros(count: Int) -> FloatStorage:
    var storage = alloc[Scalar[F32]](count)
    for index in range(count):
        storage[index] = Float32(0.0)
    return storage


fn _allocate_normal(count: Int, scale: Float32) -> FloatStorage:
    var storage = alloc[Scalar[F32]](count)
    for index in range(count):
        var uniform = Float32(random_float64(0.0, 1.0))
        var centered = uniform * Float32(2.0) - Float32(1.0)
        storage[index] = centered * scale
    return storage


fn _allocate_filled(count: Int, value: Float32) -> FloatStorage:
    var storage = alloc[Scalar[F32]](count)
    for index in range(count):
        storage[index] = value
    return storage


fn _softplus(x: Float32) -> Float32:
    return log(Float32(1.0) + exp(x))


fn _sigmoid(x: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + exp(-x))


fn _matmul(output: Float2D, lhs: Float2D, rhs: Float2D) raises:
    matmul[target="cpu", single_thread_blocking_override=True](output, lhs, rhs, None)


fn _matvec(
    output: Float1D, matrix: Float2D, vector: Float1D, rows: Int, cols: Int,
):
    for row in range(rows):
        var accumulator: Float32 = 0.0
        for col in range(cols):
            accumulator = accumulator + matrix[row, col][0] * vector[col][0]
        output[row] = accumulator


fn _silu_inplace(tensor: Float2D, rows: Int, cols: Int):
    for row in range(rows):
        for col in range(cols):
            var x = tensor[row, col][0]
            tensor[row, col] = x / (Float32(1.0) + exp(-x))


fn _softmax_rows(output: Float2D, source: Float2D, batch: Int, length: Int):
    for b in range(batch):
        var row_maximum = source[b, 0][0]
        for index in range(1, length):
            var value = source[b, index][0]
            if value > row_maximum:
                row_maximum = value
        var total: Float32 = 0.0
        for index in range(length):
            var shifted = exp(source[b, index][0] - row_maximum)
            output[b, index] = shifted
            total = total + shifted
        var inverse_total = Float32(1.0) / total
        for index in range(length):
            output[b, index] = output[b, index][0] * inverse_total


fn _cumulative_softplus(output: Float1D, source: Float1D, count: Int):
    var running: Float32 = 0.0
    for index in range(count):
        running = running + _softplus(source[index][0])
        output[index] = running


fn _extract_slot(
    destination: Float2D, source: Float3D, slot_index: Int,
    batch: Int, width: Int,
):
    for b in range(batch):
        for k in range(width):
            destination[b, k] = source[b, slot_index, k]


fn _place_slot(
    destination: Float3D, source: Float2D, slot_index: Int,
    batch: Int, width: Int,
):
    for b in range(batch):
        for k in range(width):
            destination[b, slot_index, k] = source[b, k]


fn _build_mlp_input(
    mlp_input: Float3D, v_0: Float2D, slots: Float3D,
    batch: Int, N: Int, d: Int,
):
    for b in range(batch):
        for k in range(d):
            mlp_input[b, 0, k] = v_0[b, k]
            mlp_input[b, 0, d + k] = slots[b, 0, k]
        for slot_index in range(1, N):
            for k in range(d):
                mlp_input[b, slot_index, k] = slots[b, slot_index - 1, k]
                mlp_input[b, slot_index, d + k] = slots[b, slot_index, k]


fn _compute_gate(
    gate: Float2D, signal: Float2D, gate_bias_cumulative: Float1D,
    batch: Int, N: Int, exponent: Float32,
):
    for b in range(batch):
        for slot_index in range(N):
            var raw = _sigmoid(signal[b, slot_index][0] - gate_bias_cumulative[slot_index][0])
            gate[b, slot_index] = Float32(1.0) - pow(Float32(1.0) - raw, exponent)


fn _apply_gated_update(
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


fn _compute_attention_scores(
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


fn _attention_weighted_sum(
    output: Float2D, attention: Float2D, value: Float3D,
    batch: Int, N: Int, d: Int,
):
    for b in range(batch):
        for k in range(d):
            output[b, k] = Float32(0.0)
        for slot_index in range(N):
            var weight = attention[b, slot_index][0]
            for k in range(d):
                output[b, k] = (
                    output[b, k][0] + weight * value[b, slot_index, k][0]
                )


struct MemoryArrayState:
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
    var _eta_raw_storage: FloatStorage

    fn __init__(out self, d: Int, N: Int, T_ref: Float32, init_scale: Float32):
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
        self._eta_raw_storage = _allocate_filled(N, HEBBIAN_ETA_INIT_RAW)

    fn W_in(self, slot_index: Int) -> Float2D:
        var two_d = 2 * self.d
        return _offset_2d(self._W_in_storage, slot_index, two_d, two_d)

    fn W_out(self, slot_index: Int) -> Float2D:
        return _offset_2d(self._W_out_storage, slot_index, 2 * self.d, self.d)

    fn w_gate(self, slot_index: Int) -> Float1D:
        return _offset_1d(self._w_gate_storage, slot_index, 2 * self.d)

    fn gate_bias_raw(self) -> Float1D:
        return _as_1d(self._gate_bias_storage, self.N)

    fn read_bias_raw(self) -> Float1D:
        return _as_1d(self._read_bias_storage, self.N)

    fn W_q(self) -> Float2D:
        return _as_2d(self._W_q_storage, self.d, self.d)

    fn W_k(self) -> Float2D:
        return _as_2d(self._W_k_storage, self.d, self.d)

    fn W_v(self) -> Float2D:
        return _as_2d(self._W_v_storage, self.d, self.d)

    fn eta_raw(self) -> Float1D:
        return _as_1d(self._eta_raw_storage, self.N)

    fn __del__(deinit self):
        self._W_in_storage.free()
        self._W_out_storage.free()
        self._w_gate_storage.free()
        self._gate_bias_storage.free()
        self._W_q_storage.free()
        self._W_k_storage.free()
        self._W_v_storage.free()
        self._read_bias_storage.free()
        self._eta_raw_storage.free()


struct MemoryArrayScratch:
    var batch: Int
    var d: Int
    var N: Int
    var _mlp_input: FloatStorage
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

    fn __init__(out self, batch: Int, N: Int, d: Int):
        self.batch = batch
        self.N = N
        self.d = d
        var two_d = 2 * d
        self._mlp_input = alloc[Scalar[F32]](batch * N * two_d)
        self._slot_input = alloc[Scalar[F32]](batch * two_d)
        self._hidden = alloc[Scalar[F32]](batch * two_d)
        self._slot_output = alloc[Scalar[F32]](batch * d)
        self._slot_signal = alloc[Scalar[F32]](batch)
        self._candidates = alloc[Scalar[F32]](batch * N * d)
        self._signals = alloc[Scalar[F32]](batch * N)
        self._gate_bias_cumulative = alloc[Scalar[F32]](N)
        self._read_bias_cumulative = alloc[Scalar[F32]](N)
        self._gate = alloc[Scalar[F32]](batch * N)
        self._query = alloc[Scalar[F32]](batch * d)
        self._key = alloc[Scalar[F32]](batch * N * d)
        self._value = alloc[Scalar[F32]](batch * N * d)
        self._attention_scores = alloc[Scalar[F32]](batch * N)
        self._attention_weights = alloc[Scalar[F32]](batch * N)
        self._projection_source = alloc[Scalar[F32]](batch * d)
        self._projection_target = alloc[Scalar[F32]](batch * d)

    fn mlp_input(self) -> Float3D:
        return _as_3d(self._mlp_input, self.batch, self.N, 2 * self.d)

    fn slot_input(self) -> Float2D:
        return _as_2d(self._slot_input, self.batch, 2 * self.d)

    fn hidden(self) -> Float2D:
        return _as_2d(self._hidden, self.batch, 2 * self.d)

    fn slot_output(self) -> Float2D:
        return _as_2d(self._slot_output, self.batch, self.d)

    fn slot_signal(self) -> Float1D:
        return _as_1d(self._slot_signal, self.batch)

    fn candidates(self) -> Float3D:
        return _as_3d(self._candidates, self.batch, self.N, self.d)

    fn signals(self) -> Float2D:
        return _as_2d(self._signals, self.batch, self.N)

    fn gate_bias_cumulative(self) -> Float1D:
        return _as_1d(self._gate_bias_cumulative, self.N)

    fn read_bias_cumulative(self) -> Float1D:
        return _as_1d(self._read_bias_cumulative, self.N)

    fn gate(self) -> Float2D:
        return _as_2d(self._gate, self.batch, self.N)

    fn query(self) -> Float2D:
        return _as_2d(self._query, self.batch, self.d)

    fn key(self) -> Float3D:
        return _as_3d(self._key, self.batch, self.N, self.d)

    fn value(self) -> Float3D:
        return _as_3d(self._value, self.batch, self.N, self.d)

    fn attention_scores(self) -> Float2D:
        return _as_2d(self._attention_scores, self.batch, self.N)

    fn attention_weights(self) -> Float2D:
        return _as_2d(self._attention_weights, self.batch, self.N)

    fn projection_source(self) -> Float2D:
        return _as_2d(self._projection_source, self.batch, self.d)

    fn projection_target(self) -> Float2D:
        return _as_2d(self._projection_target, self.batch, self.d)

    fn __del__(deinit self):
        self._mlp_input.free()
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


fn _run_slot_mlps(
    state: MemoryArrayState, scratch: MemoryArrayScratch,
) raises:
    var batch = scratch.batch
    var N = state.N
    var d = state.d
    var two_d = 2 * d
    var slot_input = scratch.slot_input()
    var hidden = scratch.hidden()
    var slot_output = scratch.slot_output()
    var slot_signal = scratch.slot_signal()
    var signals = scratch.signals()
    for slot_index in range(N):
        _extract_slot(slot_input, scratch.mlp_input(), slot_index, batch, two_d)
        _matmul(hidden, slot_input, state.W_in(slot_index))
        _silu_inplace(hidden, batch, two_d)
        _matmul(slot_output, hidden, state.W_out(slot_index))
        _matvec(slot_signal, hidden, state.w_gate(slot_index), batch, two_d)
        _place_slot(scratch.candidates(), slot_output, slot_index, batch, d)
        for b in range(batch):
            signals[b, slot_index] = slot_signal[b]


fn _project_keys(
    state: MemoryArrayState, scratch: MemoryArrayScratch, slots: Float3D,
) raises:
    var batch = scratch.batch
    var N = state.N
    var d = state.d
    var source = scratch.projection_source()
    var target = scratch.projection_target()
    for slot_index in range(N):
        _extract_slot(source, slots, slot_index, batch, d)
        _matmul(target, source, state.W_k())
        _place_slot(scratch.key(), target, slot_index, batch, d)


fn _project_values(
    state: MemoryArrayState, scratch: MemoryArrayScratch, slots: Float3D,
) raises:
    var batch = scratch.batch
    var N = state.N
    var d = state.d
    var source = scratch.projection_source()
    var target = scratch.projection_target()
    for slot_index in range(N):
        _extract_slot(source, slots, slot_index, batch, d)
        _matmul(target, source, state.W_v())
        _place_slot(scratch.value(), target, slot_index, batch, d)


fn _run_slot_updates(
    v_0: Float2D,
    slots: Float3D,
    new_slots: Float3D,
    state: MemoryArrayState,
    scratch: MemoryArrayScratch,
    turn_length: Float32,
) raises:
    var batch = scratch.batch
    var N = state.N
    var d = state.d

    _cumulative_softplus(scratch.gate_bias_cumulative(), state.gate_bias_raw(), N)
    _cumulative_softplus(scratch.read_bias_cumulative(), state.read_bias_raw(), N)

    _build_mlp_input(scratch.mlp_input(), v_0, slots, batch, N, d)
    _run_slot_mlps(state, scratch)

    var exponent = turn_length / state.T_ref
    _compute_gate(
        scratch.gate(), scratch.signals(), scratch.gate_bias_cumulative(),
        batch, N, exponent,
    )
    _apply_gated_update(
        new_slots, slots, scratch.candidates(), scratch.gate(), batch, N, d,
    )


fn _compute_attention(
    v_0: Float2D, new_slots: Float3D,
    state: MemoryArrayState, scratch: MemoryArrayScratch,
) raises:
    var batch = scratch.batch
    var N = state.N
    var d = state.d

    _matmul(scratch.query(), v_0, state.W_q())
    _project_keys(state, scratch, new_slots)
    _compute_attention_scores(
        scratch.attention_scores(), scratch.query(), scratch.key(),
        scratch.read_bias_cumulative(), batch, N, d,
    )
    _softmax_rows(
        scratch.attention_weights(), scratch.attention_scores(), batch, N,
    )


fn forward(
    v_0: Float2D,
    slots: Float3D,
    new_slots: Float3D,
    u_0: Float2D,
    state: MemoryArrayState,
    scratch: MemoryArrayScratch,
    turn_length: Float32,
) raises:
    var batch = scratch.batch
    var N = state.N
    var d = state.d

    _run_slot_updates(v_0, slots, new_slots, state, scratch, turn_length)

    _compute_attention(v_0, new_slots, state, scratch)
    _project_values(state, scratch, new_slots)
    _attention_weighted_sum(
        u_0, scratch.attention_weights(), scratch.value(), batch, N, d,
    )


fn forward_with_hebbian(
    v_0: Float2D,
    slots: Float3D,
    new_slots: Float3D,
    hebbian_in: Float4D,
    hebbian_out: Float4D,
    u_0: Float2D,
    state: MemoryArrayState,
    scratch: MemoryArrayScratch,
    turn_length: Float32,
) raises:
    var batch = scratch.batch
    var N = state.N
    var d = state.d

    _run_slot_updates(v_0, slots, new_slots, state, scratch, turn_length)
    _compute_attention(v_0, new_slots, state, scratch)

    read_with_hebbian(
        u_0, scratch.attention_weights(), new_slots, state.W_v(), hebbian_in,
        batch, N, d,
    )
    update_hebbian_weights(
        hebbian_out, hebbian_in, v_0, slots, scratch.candidates(),
        state.eta_raw(), batch, N, d,
    )
