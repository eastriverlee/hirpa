"""HIRPA brain-inspired feature kernels.

Each kernel follows the `memory_array.mojo` conventions: `LayoutTensor`-only,
MAX-native math, free functions prefixed `_` are module-internal, public
kernels take tensor views that the caller owns.

Currently implements:
- Hebbian fast weights `H_i` (architecture §2.3, §2.4)

Planned (not yet implemented):
- Predictive coding errors
- Neuromodulation scalar `m^t`
- Sleep-phase replay and fast→slow distillation
"""

from std.math import exp

from layout import Layout, LayoutTensor, UNKNOWN_VALUE


comptime F32 = DType.float32

comptime Layout1D = Layout.row_major(UNKNOWN_VALUE)
comptime Layout2D = Layout.row_major(UNKNOWN_VALUE, UNKNOWN_VALUE)
comptime Layout3D = Layout.row_major(UNKNOWN_VALUE, UNKNOWN_VALUE, UNKNOWN_VALUE)
comptime Layout4D = Layout.row_major(
    UNKNOWN_VALUE, UNKNOWN_VALUE, UNKNOWN_VALUE, UNKNOWN_VALUE
)

comptime Float1D = LayoutTensor[F32, Layout1D, MutExternalOrigin]
comptime Float2D = LayoutTensor[F32, Layout2D, MutExternalOrigin]
comptime Float3D = LayoutTensor[F32, Layout3D, MutExternalOrigin]
comptime Float4D = LayoutTensor[F32, Layout4D, MutExternalOrigin]


fn _sigmoid(x: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + exp(-x))


fn _previous_slot_value(
    v_0: Float2D, slots: Float3D, batch_index: Int, slot_index: Int, feature_index: Int,
) -> Float32:
    if slot_index == 0:
        return v_0[batch_index, feature_index][0]
    return slots[batch_index, slot_index - 1, feature_index][0]


fn update_hebbian_weights(
    hebbian_out: Float4D,
    hebbian_in: Float4D,
    v_0: Float2D,
    slots: Float3D,
    candidates: Float3D,
    eta_raw: Float1D,
    batch: Int, N: Int, d: Int,
):
    """Apply `H_i ← (1 - η_i)·H_i + η_i · (v_{i-1} ⊗ cand_i)` per batch sample.

    Index convention: `H[input_index, output_index] = v_prev[input_index] ·
    cand[output_index]`. This matches `read_with_hebbian`, where the read is
    `slots @ (W_v + H)` and the first axis of `H` is summed against the input
    slot. Uses pre-update `slots` and `v_0` for `v_{i-1}^t` (architecture §2.3).
    Neuromodulation scalar `m^t` is not yet applied (defaults to 1).
    """
    for slot_index in range(N):
        var eta = _sigmoid(eta_raw[slot_index][0])
        var retention = Float32(1.0) - eta
        for b in range(batch):
            for input_index in range(d):
                var v_prev_value = _previous_slot_value(
                    v_0, slots, b, slot_index, input_index,
                )
                for output_index in range(d):
                    hebbian_out[b, slot_index, input_index, output_index] = (
                        retention * hebbian_in[b, slot_index, input_index, output_index][0]
                        + eta * v_prev_value * candidates[b, slot_index, output_index][0]
                    )


fn read_with_hebbian(
    u_0: Float2D,
    attention: Float2D,
    slots: Float3D,
    W_v: Float2D,
    hebbian: Float4D,
    batch: Int, N: Int, d: Int,
):
    """Compute `u_0 = Σ_i attn_i · v_i · (W_v + H_i)` per batch sample.

    Matches the memory_array row-vector convention: weight matrices are
    applied on the right (`output[j] = Σ_i input[i] · W[i, j]`). Fuses the
    slow-weight value projection with the fast-weight contribution.
    """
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
                        + hebbian[b, slot_index, input_index, output_index][0]
                    )
                u_0[b, output_index] = u_0[b, output_index][0] + weight * projection
