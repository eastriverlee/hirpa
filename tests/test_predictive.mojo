"""Mojo TestSuite for Predictive Coding (HIRPA[P=PredictivePath, ...])."""

from std.algorithm.functional import IndexList
from std.math import isnan, isinf
from std.memory import alloc
from std.random import random_float64, seed
from std.testing import TestSuite, assert_true

from src.tensor import (
    Float2D,
    Float3D,
    Float4D,
    FloatStorage,
    Runtime2D,
    Runtime3D,
    Runtime4D,
    Layout2D,
    Layout3D,
    Layout4D,
)
from src.model.memory_array import (
    DefaultGate,
    DefaultPath,
    DefaultRead,
    HIRPA,
    NoOpPlasticity,
)
from src.model.brain.hebbian import HebbianPlasticity, HebbianRead
from src.model.brain.predictive import PredictivePath


fn _allocate(count: Int) -> FloatStorage:
    return alloc[Scalar[DType.float32]](count)


fn _fill_random(storage: FloatStorage, count: Int):
    for i in range(count):
        storage[i] = Float32(random_float64(-1.0, 1.0))


fn _fill_zero(storage: FloatStorage, count: Int):
    for i in range(count):
        storage[i] = Float32(0.0)


fn _as_2d(storage: FloatStorage, rows: Int, cols: Int) -> Float2D:
    return Float2D(storage, Runtime2D.row_major(IndexList[2](rows, cols)))


fn _as_3d(
    storage: FloatStorage, depth: Int, rows: Int, cols: Int,
) -> Float3D:
    return Float3D(storage, Runtime3D.row_major(IndexList[3](depth, rows, cols)))


fn _as_4d(
    storage: FloatStorage, a: Int, b: Int, c: Int, d: Int,
) -> Float4D:
    return Float4D(storage, Runtime4D.row_major(IndexList[4](a, b, c, d)))


fn _all_finite(storage: FloatStorage, count: Int) -> Bool:
    for i in range(count):
        var value = storage[i]
        if isnan(value) or isinf(value):
            return False
    return True


fn _l2_squared(left: FloatStorage, right: FloatStorage, count: Int) -> Float32:
    var accumulator: Float32 = 0.0
    for i in range(count):
        var difference = left[i] - right[i]
        accumulator = accumulator + difference * difference
    return accumulator


def test_forward_with_pc_runs() raises:
    var batch = 2
    var N = 4
    var d = 16
    seed(0)
    var model = HIRPA[P=PredictivePath](
        d, N, Float32(8.0), Float32(0.02), batch,
        PredictivePath(batch, N, d, Float32(0.02)),
        DefaultGate(),
        DefaultRead(),
        NoOpPlasticity(),
    )

    var v_0_storage = _allocate(batch * d)
    var slots_storage = _allocate(batch * N * d)
    var new_slots_storage = _allocate(batch * N * d)
    var hebbian_dummy = _allocate(1)
    var u_0_storage = _allocate(batch * d)

    _fill_random(v_0_storage, batch * d)
    _fill_random(slots_storage, batch * N * d)

    model.forward(
        _as_2d(v_0_storage, batch, d),
        _as_3d(slots_storage, batch, N, d),
        _as_3d(new_slots_storage, batch, N, d),
        _as_4d(hebbian_dummy, 1, 1, 1, 1),
        _as_4d(hebbian_dummy, 1, 1, 1, 1),
        _as_2d(u_0_storage, batch, d),
        Float32(8.0),
    )

    assert_true(_all_finite(new_slots_storage, batch * N * d))
    assert_true(_all_finite(u_0_storage, batch * d))

    v_0_storage.free()
    slots_storage.free()
    new_slots_storage.free()
    hebbian_dummy.free()
    u_0_storage.free()


def test_pc_differs_from_default() raises:
    """With a random-initialized W_pred, PredictivePath sees a different MLP input than
    DefaultPath, so new_slots and u_0 must diverge from the base model."""
    var batch = 2
    var N = 4
    var d = 16

    var v_0_storage = _allocate(batch * d)
    var slots_storage = _allocate(batch * N * d)
    var new_slots_default = _allocate(batch * N * d)
    var new_slots_pc = _allocate(batch * N * d)
    var hebbian_dummy = _allocate(1)
    var u_0_default = _allocate(batch * d)
    var u_0_pc = _allocate(batch * d)

    seed(10)
    _fill_random(v_0_storage, batch * d)
    _fill_random(slots_storage, batch * N * d)

    # Same base-model parameters for both variants (re-seed before each).
    seed(11)
    var default_model = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )
    seed(11)
    var pc_model = HIRPA[P=PredictivePath](
        d, N, Float32(8.0), Float32(0.02), batch,
        PredictivePath(batch, N, d, Float32(0.02)),
        DefaultGate(),
        DefaultRead(),
        NoOpPlasticity(),
    )

    default_model.forward(
        _as_2d(v_0_storage, batch, d),
        _as_3d(slots_storage, batch, N, d),
        _as_3d(new_slots_default, batch, N, d),
        _as_4d(hebbian_dummy, 1, 1, 1, 1),
        _as_4d(hebbian_dummy, 1, 1, 1, 1),
        _as_2d(u_0_default, batch, d),
        Float32(8.0),
    )
    pc_model.forward(
        _as_2d(v_0_storage, batch, d),
        _as_3d(slots_storage, batch, N, d),
        _as_3d(new_slots_pc, batch, N, d),
        _as_4d(hebbian_dummy, 1, 1, 1, 1),
        _as_4d(hebbian_dummy, 1, 1, 1, 1),
        _as_2d(u_0_pc, batch, d),
        Float32(8.0),
    )

    var slots_divergence = _l2_squared(
        new_slots_default, new_slots_pc, batch * N * d
    )
    var read_divergence = _l2_squared(u_0_default, u_0_pc, batch * d)
    # Slots are dominated by the (1-g)*slots pass-through that both variants
    # share; candidate and hence slot divergence is small. u_0 reads through
    # seed-shifted W_q/W_k/W_v and diverges much more strongly.
    assert_true(slots_divergence > Float32(1e-6))
    assert_true(read_divergence > Float32(1e-3))

    v_0_storage.free()
    slots_storage.free()
    new_slots_default.free()
    new_slots_pc.free()
    hebbian_dummy.free()
    u_0_default.free()
    u_0_pc.free()


def test_pc_plus_hebbian_composes() raises:
    """HIRPA[P=PredictivePath, R=HebbianRead, U=HebbianPlasticity] runs end-to-end."""
    var batch = 2
    var N = 4
    var d = 8
    seed(20)
    var model = HIRPA[
        P=PredictivePath, R=HebbianRead, U=HebbianPlasticity,
    ](
        d, N, Float32(8.0), Float32(0.02), batch,
        PredictivePath(batch, N, d, Float32(0.02)),
        DefaultGate(),
        HebbianRead(),
        HebbianPlasticity(N),
    )

    var v_0_storage = _allocate(batch * d)
    var slots_storage = _allocate(batch * N * d)
    var new_slots_storage = _allocate(batch * N * d)
    var hebbian_in_storage = _allocate(batch * N * d * d)
    var hebbian_out_storage = _allocate(batch * N * d * d)
    var u_0_storage = _allocate(batch * d)

    _fill_random(v_0_storage, batch * d)
    _fill_random(slots_storage, batch * N * d)
    _fill_zero(hebbian_in_storage, batch * N * d * d)

    model.forward(
        _as_2d(v_0_storage, batch, d),
        _as_3d(slots_storage, batch, N, d),
        _as_3d(new_slots_storage, batch, N, d),
        _as_4d(hebbian_in_storage, batch, N, d, d),
        _as_4d(hebbian_out_storage, batch, N, d, d),
        _as_2d(u_0_storage, batch, d),
        Float32(8.0),
    )

    assert_true(_all_finite(new_slots_storage, batch * N * d))
    assert_true(_all_finite(hebbian_out_storage, batch * N * d * d))
    assert_true(_all_finite(u_0_storage, batch * d))

    v_0_storage.free()
    slots_storage.free()
    new_slots_storage.free()
    hebbian_in_storage.free()
    hebbian_out_storage.free()
    u_0_storage.free()


def main() raises:
    var suite = TestSuite()
    suite.test[test_forward_with_pc_runs]()
    suite.test[test_pc_differs_from_default]()
    suite.test[test_pc_plus_hebbian_composes]()
    suite^.run()
