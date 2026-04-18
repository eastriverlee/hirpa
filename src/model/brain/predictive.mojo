"""Predictive coding path (architecture §2.3).

`PredictivePath` implements `PathStrategy`, replacing the default
`v_prev ⊕ v_i` MLP input with `error_{i-1} ⊕ v_i`, where

    predicted_{i-1} = v_i @ W_pred_i
    error_{i-1}     = v_{i-1} - predicted_{i-1}

For slot 0, the "lower level" is the external input `v_0` (the turn's
stimulus), so `error_{-1} = v_0 - v_0 @ W_pred_0`. For slot i ≥ 1,
`error_{i-1} = slots[i-1] - slots[i] @ W_pred_i`.

`Pred_i` is a linear projection per slot. The learnable weight matrix
`W_pred_i ∈ ℝ^{d×d}` lives in a flat storage, N matrices back to back.
Upgrade to a 2-layer MLP is a later concern (M2b.1) if predictive coding
fails to learn useful predictions.

Errors are written to the shared `MemoryArrayScratch.errors()` buffer so
that M2c neuromodulation can read them for the `||errors||` signal
without crossing strategy boundaries.
"""

from std.memory import alloc

from src.tensor import (
    F32,
    Float2D,
    Float3D,
    FloatStorage,
    _allocate_normal,
    _allocate_zeros,
    _as_2d,
    _extract_slot,
    _matmul,
    _offset_2d,
)
from src.model.contracts import PathStrategy


struct PredictivePath(PathStrategy):
    var _W_pred_storage: FloatStorage
    var _source_storage: FloatStorage
    var _target_storage: FloatStorage
    var _batch: Int
    var _N: Int
    var _d: Int

    fn __init__(
        out self, batch: Int, N: Int, d: Int, init_scale: Float32,
    ):
        self._batch = batch
        self._N = N
        self._d = d
        self._W_pred_storage = _allocate_normal(N * d * d, init_scale)
        self._source_storage = _allocate_zeros(batch * d)
        self._target_storage = _allocate_zeros(batch * d)

    fn __del__(deinit self):
        self._W_pred_storage.free()
        self._source_storage.free()
        self._target_storage.free()

    fn W_pred(self, slot_index: Int) -> Float2D:
        return _offset_2d(self._W_pred_storage, slot_index, self._d, self._d)

    fn build_mlp_input(
        self,
        mlp_input: Float3D,
        errors: Float3D,
        v_0: Float2D,
        slots: Float3D,
        batch: Int, N: Int, d: Int,
    ) raises:
        var source = _as_2d(self._source_storage, batch, d)
        var predicted = _as_2d(self._target_storage, batch, d)
        for slot_index in range(N):
            _extract_slot(source, slots, slot_index, batch, d)
            _matmul(predicted, source, self.W_pred(slot_index))
            for b in range(batch):
                for k in range(d):
                    var lower_level: Float32
                    if slot_index == 0:
                        lower_level = v_0[b, k][0]
                    else:
                        lower_level = slots[b, slot_index - 1, k][0]
                    var error_value = lower_level - predicted[b, k][0]
                    errors[b, slot_index, k] = error_value
                    mlp_input[b, slot_index, k] = error_value
                    mlp_input[b, slot_index, d + k] = slots[b, slot_index, k][0]
