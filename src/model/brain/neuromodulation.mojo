"""Neuromodulation (architecture §2.3).

`NeuromodGate` implements `GateModulator`, producing the global-per-batch
scalar

    m^t = σ(f_mod(||errors||, global_context)) ∈ [0, 1]

from the current turn's prediction errors (from `PathStrategy`) plus a
summary of the external input. `m^t` then multiplies the raw gate signal
(lowering `m` damps all slot updates) and scales the Hebbian write strength
(lowering `m` suppresses new fast-weight writes while decay continues).

`f_mod` is a 2-layer MLP:
- Input:  `[‖error_0‖, ‖error_1‖, …, ‖error_{N-1}‖, ‖v_0‖]`  (N + 1 scalars)
- Hidden: 32 units, silu activation
- Output: 1 scalar, sigmoid
"""

from std.memory import alloc
from std.math import exp, sqrt

from src.tensor import (
    F32,
    Float1D,
    Float2D,
    Float3D,
    FloatStorage,
    _allocate_normal,
    _allocate_zeros,
    _as_1d,
    _as_2d,
    _sigmoid,
)
from src.model.contracts import GateModulator


comptime MODULATION_HIDDEN = 32


fn _silu(x: Float32) -> Float32:
    return x / (Float32(1.0) + exp(-x))


struct NeuromodGate(GateModulator):
    var _W1_storage: FloatStorage
    var _b1_storage: FloatStorage
    var _W2_storage: FloatStorage
    var _b2_storage: FloatStorage
    var _input_storage: FloatStorage
    var _hidden_storage: FloatStorage
    var _batch: Int
    var _N: Int
    var _d: Int

    fn __init__(
        out self, batch: Int, N: Int, d: Int, init_scale: Float32,
    ):
        self._batch = batch
        self._N = N
        self._d = d
        var input_dim = N + 1
        self._W1_storage = _allocate_normal(input_dim * MODULATION_HIDDEN, init_scale)
        self._b1_storage = _allocate_zeros(MODULATION_HIDDEN)
        self._W2_storage = _allocate_normal(MODULATION_HIDDEN, init_scale)
        self._b2_storage = _allocate_zeros(1)
        self._input_storage = _allocate_zeros(batch * input_dim)
        self._hidden_storage = _allocate_zeros(batch * MODULATION_HIDDEN)

    fn __del__(deinit self):
        self._W1_storage.free()
        self._b1_storage.free()
        self._W2_storage.free()
        self._b2_storage.free()
        self._input_storage.free()
        self._hidden_storage.free()

    fn compute(
        self,
        modulation: Float1D,
        errors: Float3D,
        v_0: Float2D,
        batch: Int, N: Int, d: Int,
    ) raises:
        var input_dim = N + 1
        var input_view = _as_2d(self._input_storage, batch, input_dim)
        var hidden_view = _as_2d(self._hidden_storage, batch, MODULATION_HIDDEN)
        var W1 = _as_2d(self._W1_storage, input_dim, MODULATION_HIDDEN)
        var b1 = _as_1d(self._b1_storage, MODULATION_HIDDEN)
        var W2 = _as_1d(self._W2_storage, MODULATION_HIDDEN)
        var b2 = _as_1d(self._b2_storage, 1)

        _fill_input_vector(input_view, errors, v_0, batch, N, d)
        _apply_hidden_layer(hidden_view, input_view, W1, b1, batch, input_dim)
        _apply_output_layer(modulation, hidden_view, W2, b2, batch)


fn _fill_input_vector(
    input_view: Float2D,
    errors: Float3D,
    v_0: Float2D,
    batch: Int, N: Int, d: Int,
):
    for b in range(batch):
        for slot_index in range(N):
            var sum_sq: Float32 = 0.0
            for k in range(d):
                var value = errors[b, slot_index, k][0]
                sum_sq = sum_sq + value * value
            input_view[b, slot_index] = sqrt(sum_sq)
        var v_0_sum_sq: Float32 = 0.0
        for k in range(d):
            var value = v_0[b, k][0]
            v_0_sum_sq = v_0_sum_sq + value * value
        input_view[b, N] = sqrt(v_0_sum_sq)


fn _apply_hidden_layer(
    hidden_view: Float2D,
    input_view: Float2D,
    W1: Float2D,
    b1: Float1D,
    batch: Int, input_dim: Int,
):
    for b in range(batch):
        for h in range(MODULATION_HIDDEN):
            var accumulator: Float32 = b1[h][0]
            for j in range(input_dim):
                accumulator = accumulator + input_view[b, j][0] * W1[j, h][0]
            hidden_view[b, h] = _silu(accumulator)


fn _apply_output_layer(
    modulation: Float1D,
    hidden_view: Float2D,
    W2: Float1D,
    b2: Float1D,
    batch: Int,
):
    for b in range(batch):
        var accumulator: Float32 = b2[0][0]
        for h in range(MODULATION_HIDDEN):
            accumulator = accumulator + hidden_view[b, h][0] * W2[h][0]
        modulation[b] = _sigmoid(accumulator)
