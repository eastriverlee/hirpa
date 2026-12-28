"""Pure-Mojo biologically grounded wake-sleep consolidation engine.

Composes HIRPA's four Layer 1 brain strategies with `parent_infant.mojo`
without Python or backpropagation:
  - Wake: PredictivePath error -> NeuromodGate m^t -> Hebbian fast weights H.
    Fast-weight updates commit only on verified/accepted turns (blocks
    self-poisoning from empty babble).
  - Sleep: snapshot slow W_v -> replay accepted turns -> HIRPA.sleep_step
    (distill H -> W_v, decay H, flush shallow slots) -> frozen canary gate
    with bit-exact W_v rollback on regression.
"""

from std.math import sqrt

from src.model.brain.hebbian import HebbianPlasticity, HebbianRead
from src.model.brain.neuromodulation import NeuromodGate
from src.model.brain.predictive import PredictivePath
from src.model.memory_array import HIRPA
from src.tensor import Float2D, Float3D, Float4D, FloatStorage, _as_2d
from src.training.parent_infant import CanarySnapshot, PromotionDecision, evaluate_promotion


comptime BrainHIRPA = HIRPA[
    PredictivePath, NeuromodGate, HebbianRead, HebbianPlasticity
]


@fieldwise_init
struct WakeTurnResult(Copyable, Movable, Deinitable):
    var modulation: Float32
    var mean_error_norm: Float32
    var committed_plasticity: Bool


@fieldwise_init
struct SleepCycleReport(Copyable, Movable, Deinitable):
    var promoted: Bool
    var failed_metric: String
    var slow_weight_delta_norm: Float32
    var fast_weight_norm_before: Float32
    var fast_weight_norm_after: Float32


def make_brain_hirpa(
    d: Int, N: Int, T_ref: Float32, init_scale: Float32, batch: Int
) -> BrainHIRPA:
    return HIRPA[
        P=PredictivePath,
        G=NeuromodGate,
        R=HebbianRead,
        U=HebbianPlasticity,
    ](
        d,
        N,
        T_ref,
        init_scale,
        batch,
        PredictivePath(batch, N, d, init_scale),
        NeuromodGate(batch, N, d, init_scale),
        HebbianRead(),
        HebbianPlasticity(N),
    )


def _copy_slots(destination: Float3D, source: Float3D, batch: Int, N: Int, d: Int):
    for b in range(batch):
        for slot_index in range(N):
            for feature_index in range(d):
                destination[b, slot_index, feature_index] = source[
                    b, slot_index, feature_index
                ][0]


def _copy_hebbian(
    destination: Float4D, source: Float4D, batch: Int, N: Int, d: Int
):
    for b in range(batch):
        for slot_index in range(N):
            for row in range(d):
                for col in range(d):
                    destination[b, slot_index, row, col] = source[
                        b, slot_index, row, col
                    ][0]


def _snapshot_w_v(W_v: Float2D, d: Int) -> FloatStorage:
    var snapshot = FloatStorage(d * d)
    for row in range(d):
        for col in range(d):
            snapshot[row * d + col] = W_v[row, col][0]
    return snapshot^


def _restore_w_v(W_v: Float2D, snapshot: FloatStorage, d: Int):
    for row in range(d):
        for col in range(d):
            W_v[row, col] = snapshot[row * d + col]


def _matrix_delta_norm(W_v: Float2D, snapshot: FloatStorage, d: Int) -> Float32:
    var squared_sum: Float32 = 0.0
    for row in range(d):
        for col in range(d):
            var diff = W_v[row, col][0] - snapshot[row * d + col]
            squared_sum += diff * diff
    return sqrt(squared_sum)


def _hebbian_norm(hebbian: Float4D, batch: Int, N: Int, d: Int) -> Float32:
    var squared_sum: Float32 = 0.0
    for b in range(batch):
        for slot_index in range(N):
            for row in range(d):
                for col in range(d):
                    var value = hebbian[b, slot_index, row, col][0]
                    squared_sum += value * value
    return sqrt(squared_sum)


def _mean_error_norm(errors: Float3D, batch: Int, N: Int, d: Int) -> Float32:
    var total: Float32 = 0.0
    for b in range(batch):
        for slot_index in range(N):
            var squared_sum: Float32 = 0.0
            for feature_index in range(d):
                var value = errors[b, slot_index, feature_index][0]
                squared_sum += value * value
            total += sqrt(squared_sum)
    return total / Float32(batch * N)


def run_wake_turn(
    model: BrainHIRPA,
    v_0: Float2D,
    slots: Float3D,
    new_slots: Float3D,
    hebbian_in: Float4D,
    hebbian_out: Float4D,
    u_0: Float2D,
    turn_length: Float32,
    accepted: Bool,
) raises -> WakeTurnResult:
    var batch = model.scratch.batch
    var N = model.base.N
    var d = model.base.d

    model.forward(v_0, slots, new_slots, hebbian_in, hebbian_out, u_0, turn_length)
    var modulation = model.scratch.modulation()[0][0]
    var error_norm = _mean_error_norm(model.scratch.errors(), batch, N, d)

    _copy_slots(slots, new_slots, batch, N, d)
    if accepted:
        _copy_hebbian(hebbian_in, hebbian_out, batch, N, d)
    return WakeTurnResult(modulation, error_norm, accepted)


def run_sleep_cycle(
    model: BrainHIRPA,
    slots: Float3D,
    hebbian_in: Float4D,
    hebbian_out: Float4D,
    alpha: Float32,
    beta: Float32,
    shallow_count: Int,
    reset_factor: Float32,
    baseline_canary: CanarySnapshot,
    candidate_canary: CanarySnapshot,
    max_drop: Float32,
) raises -> SleepCycleReport:
    var batch = model.scratch.batch
    var N = model.base.N
    var d = model.base.d

    var fast_norm_before = _hebbian_norm(hebbian_in, batch, N, d)
    var slow_snapshot = _snapshot_w_v(model.base.W_v(), d)
    var slots_snapshot = FloatStorage(batch * N * d)
    for b in range(batch):
        for slot_index in range(N):
            for k in range(d):
                slots_snapshot[(b * N + slot_index) * d + k] = slots[
                    b, slot_index, k
                ][0]

    model.sleep_step(
        slots, hebbian_in, hebbian_out, alpha, beta, shallow_count, reset_factor
    )
    var delta_norm = _matrix_delta_norm(model.base.W_v(), slow_snapshot, d)
    var decision: PromotionDecision = evaluate_promotion(
        baseline_canary, candidate_canary, max_drop
    )

    if not decision.promote:
        _restore_w_v(model.base.W_v(), slow_snapshot, d)
        for b in range(batch):
            for slot_index in range(N):
                for k in range(d):
                    slots[b, slot_index, k] = slots_snapshot[
                        (b * N + slot_index) * d + k
                    ]
        var rolled_back_norm = _hebbian_norm(hebbian_in, batch, N, d)
        return SleepCycleReport(
            False,
            decision.failed_metric,
            Float32(0.0),
            fast_norm_before,
            rolled_back_norm,
        )

    _copy_hebbian(hebbian_in, hebbian_out, batch, N, d)
    var fast_norm_after = _hebbian_norm(hebbian_in, batch, N, d)
    return SleepCycleReport(
        True, "", delta_norm, fast_norm_before, fast_norm_after
    )
