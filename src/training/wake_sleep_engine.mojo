"""Pure-Mojo Layer 1 wake-sleep consolidation engine (M1-M3 baseline).

Composes HIRPA's four Layer 1 brain strategies with `parent_infant.mojo`'s
canary promotion gate without Python or backpropagation:
  - Wake: PredictivePath error -> NeuromodGate m^t -> Hebbian fast weights H.
    Both `slots` and `hebbian_in` commit only when `accepted` is True so
    rejected turns cannot leak into subsequent accepted updates.
  - Sleep: split into `prepare_sleep_consolidation` (snapshot + `sleep_step`)
    and `commit_or_rollback_sleep` (evaluate post-sleep canaries, restoring
    `W_v`, `slots`, and `hebbian_out` bit-exactly on regression).
"""

from std.math import sqrt

from src.model.brain.hebbian import HebbianPlasticity, HebbianRead
from src.model.brain.neuromodulation import NeuromodGate
from src.model.brain.predictive import PredictivePath
from src.model.memory_array import HIRPA
from src.tensor import Float2D, Float3D, Float4D, FloatStorage
from src.training.parent_infant import (
    CanarySnapshot,
    PromotionDecision,
    evaluate_promotion,
)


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


struct SleepConsolidationState(Movable, Deinitable):
    var slow_snapshot: FloatStorage
    var slots_snapshot: FloatStorage
    var hebbian_out_snapshot: FloatStorage
    var fast_weight_norm_before: Float32
    var slow_weight_delta_norm: Float32

    def __init__(
        out self,
        var slow_snapshot: FloatStorage,
        var slots_snapshot: FloatStorage,
        var hebbian_out_snapshot: FloatStorage,
        fast_weight_norm_before: Float32,
        slow_weight_delta_norm: Float32,
    ):
        self.slow_snapshot = slow_snapshot^
        self.slots_snapshot = slots_snapshot^
        self.hebbian_out_snapshot = hebbian_out_snapshot^
        self.fast_weight_norm_before = fast_weight_norm_before
        self.slow_weight_delta_norm = slow_weight_delta_norm

    def __init__(out self, *, deinit move: Self):
        self.slow_snapshot = move.slow_snapshot^
        self.slots_snapshot = move.slots_snapshot^
        self.hebbian_out_snapshot = move.hebbian_out_snapshot^
        self.fast_weight_norm_before = move.fast_weight_norm_before
        self.slow_weight_delta_norm = move.slow_weight_delta_norm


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


def _copy_slots(
    destination: Float3D, source: Float3D, batch: Int, N: Int, d: Int
):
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


def _snapshot_slots(slots: Float3D, batch: Int, N: Int, d: Int) -> FloatStorage:
    var snapshot = FloatStorage(batch * N * d)
    for b in range(batch):
        for slot_index in range(N):
            for feature_index in range(d):
                snapshot[(b * N + slot_index) * d + feature_index] = slots[
                    b, slot_index, feature_index
                ][0]
    return snapshot^


def _restore_slots(
    slots: Float3D, snapshot: FloatStorage, batch: Int, N: Int, d: Int
):
    for b in range(batch):
        for slot_index in range(N):
            for feature_index in range(d):
                slots[b, slot_index, feature_index] = snapshot[
                    (b * N + slot_index) * d + feature_index
                ]


def _snapshot_hebbian(
    hebbian: Float4D, batch: Int, N: Int, d: Int
) -> FloatStorage:
    var snapshot = FloatStorage(batch * N * d * d)
    for b in range(batch):
        for slot_index in range(N):
            for row in range(d):
                for col in range(d):
                    var flat_index = (
                        ((b * N + slot_index) * d + row) * d + col
                    )
                    snapshot[flat_index] = hebbian[b, slot_index, row, col][0]
    return snapshot^


def _restore_hebbian(
    hebbian: Float4D, snapshot: FloatStorage, batch: Int, N: Int, d: Int
):
    for b in range(batch):
        for slot_index in range(N):
            for row in range(d):
                for col in range(d):
                    var flat_index = (
                        ((b * N + slot_index) * d + row) * d + col
                    )
                    hebbian[b, slot_index, row, col] = snapshot[flat_index]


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


def _mean_error_norm(errors: Float3D, batch: Int, N: Int, d: Int) raises -> Float32:
    if batch <= 0 or N <= 0:
        raise Error("_mean_error_norm: batch and N must be positive")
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
    if batch != 1:
        raise Error("run_wake_turn: batch must be 1 until per-sample masks exist")

    model.forward(
        v_0, slots, new_slots, hebbian_in, hebbian_out, u_0, turn_length
    )
    var modulation = model.scratch.modulation()[0][0]
    var error_norm = _mean_error_norm(model.scratch.errors(), batch, N, d)

    if accepted:
        _copy_slots(slots, new_slots, batch, N, d)
        _copy_hebbian(hebbian_in, hebbian_out, batch, N, d)
    return WakeTurnResult(modulation, error_norm, accepted)


def prepare_sleep_consolidation(
    model: BrainHIRPA,
    slots: Float3D,
    hebbian_in: Float4D,
    hebbian_out: Float4D,
    alpha: Float32,
    beta: Float32,
    shallow_count: Int,
    reset_factor: Float32,
) raises -> SleepConsolidationState:
    var batch = model.scratch.batch
    var N = model.base.N
    var d = model.base.d

    var fast_norm_before = _hebbian_norm(hebbian_in, batch, N, d)
    var slow_snapshot = _snapshot_w_v(model.base.W_v(), d)
    var slots_snapshot = _snapshot_slots(slots, batch, N, d)
    var hebbian_out_snapshot = _snapshot_hebbian(hebbian_out, batch, N, d)

    model.sleep_step(
        slots, hebbian_in, hebbian_out, alpha, beta, shallow_count, reset_factor
    )
    var delta_norm = _matrix_delta_norm(model.base.W_v(), slow_snapshot, d)
    return SleepConsolidationState(
        slow_snapshot^,
        slots_snapshot^,
        hebbian_out_snapshot^,
        fast_norm_before,
        delta_norm,
    )


def commit_or_rollback_sleep(
    model: BrainHIRPA,
    slots: Float3D,
    hebbian_in: Float4D,
    hebbian_out: Float4D,
    state: SleepConsolidationState,
    baseline_canary: CanarySnapshot,
    candidate_canary: CanarySnapshot,
    max_drop: Float32,
) -> SleepCycleReport:
    var batch = model.scratch.batch
    var N = model.base.N
    var d = model.base.d

    var decision: PromotionDecision = evaluate_promotion(
        baseline_canary, candidate_canary, max_drop
    )
    if not decision.promote:
        _restore_w_v(model.base.W_v(), state.slow_snapshot, d)
        _restore_slots(slots, state.slots_snapshot, batch, N, d)
        _restore_hebbian(hebbian_out, state.hebbian_out_snapshot, batch, N, d)
        var rolled_back_norm = _hebbian_norm(hebbian_in, batch, N, d)
        return SleepCycleReport(
            False,
            decision.failed_metric,
            Float32(0.0),
            state.fast_weight_norm_before,
            rolled_back_norm,
        )

    _copy_hebbian(hebbian_in, hebbian_out, batch, N, d)
    var fast_norm_after = _hebbian_norm(hebbian_in, batch, N, d)
    return SleepCycleReport(
        True,
        "",
        state.slow_weight_delta_norm,
        state.fast_weight_norm_before,
        fast_norm_after,
    )
