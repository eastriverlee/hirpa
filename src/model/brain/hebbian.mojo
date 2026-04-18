"""Hebbian fast weights (architecture §2.3, §2.4).

`HebbianRead` implements `ReadStrategy`, fusing the slow-weight value
projection with the fast-weight contribution:

    u_0 = Σ_i attn_i · v_i · (W_v + H_i)

`HebbianPlasticity` implements `PlasticityUpdate`, applying the outer-product
rank-1 update:

    H_i ← (1 - η_i) · H_i + η_i · (v_{i-1} ⊗ cand_i)

`v_{i-1}` is pre-update (`v_0` for slot 0, `slots[i-1]` otherwise).
`cand_i` comes from the slot MLP output, stored in the shared scratch.

The per-slot learning rate `η_i` is a learnable scalar stored as a raw
parameter (sigmoid-inverted from 0.01) and passed through `sigmoid` at
each forward call.
"""

from std.memory import alloc

from src.tensor import (
    F32,
    Float1D,
    Float2D,
    Float3D,
    Float4D,
    FloatStorage,
    _allocate_filled,
    _as_1d,
    _sigmoid,
)
from src.model.contracts import PlasticityUpdate, ReadStrategy


comptime HEBBIAN_ETA_INIT_RAW = Float32(-4.595)  # sigmoid(-4.595) ≈ 0.01


fn _previous_slot_value(
    v_0: Float2D, slots: Float3D,
    batch_index: Int, slot_index: Int, feature_index: Int,
) -> Float32:
    if slot_index == 0:
        return v_0[batch_index, feature_index][0]
    return slots[batch_index, slot_index - 1, feature_index][0]


@fieldwise_init
struct HebbianRead(ReadStrategy):
    fn read(
        self,
        u_0: Float2D,
        attention: Float2D,
        slots: Float3D,
        W_v: Float2D,
        hebbian_in: Float4D,
        batch: Int, N: Int, d: Int,
    ) raises:
        for b in range(batch):
            for row in range(d):
                u_0[b, row] = Float32(0.0)
            for slot_index in range(N):
                var weight = attention[b, slot_index][0]
                for output_index in range(d):
                    var projection: Float32 = 0.0
                    for input_index in range(d):
                        projection = projection + slots[b, slot_index, input_index][0] * (
                            W_v[input_index, output_index][0]
                            + hebbian_in[b, slot_index, input_index, output_index][0]
                        )
                    u_0[b, output_index] = u_0[b, output_index][0] + weight * projection


struct HebbianPlasticity(PlasticityUpdate):
    var _eta_raw_storage: FloatStorage
    var _N: Int

    fn __init__(out self, N: Int):
        self._N = N
        self._eta_raw_storage = _allocate_filled(N, HEBBIAN_ETA_INIT_RAW)

    fn __del__(deinit self):
        self._eta_raw_storage.free()

    fn eta_raw(self) -> Float1D:
        return _as_1d(self._eta_raw_storage, self._N)

    fn update(
        self,
        hebbian_out: Float4D,
        hebbian_in: Float4D,
        v_0: Float2D,
        slots: Float3D,
        candidates: Float3D,
        modulation: Float1D,
        batch: Int, N: Int, d: Int,
    ) raises:
        # Architecture §2.3:
        #     H_i ← (1 - η_i) · H_i + η_i · m^t · (v_{i-1} ⊗ cand_i)
        # Retention keeps its η factor only (unmodulated decay); write strength
        # carries the m^t scaling so low neuromodulation suppresses new writes
        # while slow decay continues.
        var eta_raw = self.eta_raw()
        for slot_index in range(N):
            var eta = _sigmoid(eta_raw[slot_index][0])
            var retention = Float32(1.0) - eta
            for b in range(batch):
                var write_strength = eta * modulation[b][0]
                for input_index in range(d):
                    var v_prev_value = _previous_slot_value(
                        v_0, slots, b, slot_index, input_index,
                    )
                    for output_index in range(d):
                        hebbian_out[b, slot_index, input_index, output_index] = (
                            retention * hebbian_in[b, slot_index, input_index, output_index][0]
                            + write_strength * v_prev_value * candidates[b, slot_index, output_index][0]
                        )
