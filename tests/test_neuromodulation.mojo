"""Mojo TestSuite for Neuromodulation (HIRPA[P, G=NeuromodGate, ...])."""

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
from src.model.brain.neuromodulation import NeuromodGate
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


fn _all_in_unit_interval(storage: FloatStorage, count: Int) -> Bool:
    for i in range(count):
        var value = storage[i]
        if value < Float32(0.0) or value > Float32(1.0):
            return False
    return True


fn _l2_squared(left: FloatStorage, right: FloatStorage, count: Int) -> Float32:
    var accumulator: Float32 = 0.0
    for i in range(count):
        var difference = left[i] - right[i]
        accumulator = accumulator + difference * difference
    return accumulator


def test_forward_with_neuromod_runs() raises:
    var batch = 2
    var N = 4
    var d = 16
    seed(0)
    var model = HIRPA[P=PredictivePath, G=NeuromodGate](
        d, N, Float32(8.0), Float32(0.02), batch,
        PredictivePath(batch, N, d, Float32(0.02)),
        NeuromodGate(batch, N, d, Float32(0.02)),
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


def test_neuromod_differs_from_default_gate() raises:
    """NeuromodGate produces m != 1 for almost any input, so the gated slot
    update diverges from DefaultGate (which uses m = 1)."""
    var batch = 2
    var N = 4
    var d = 16

    var v_0_storage = _allocate(batch * d)
    var slots_storage = _allocate(batch * N * d)
    var new_slots_default = _allocate(batch * N * d)
    var new_slots_neuromod = _allocate(batch * N * d)
    var hebbian_dummy = _allocate(1)
    var u_0_default = _allocate(batch * d)
    var u_0_neuromod = _allocate(batch * d)

    seed(30)
    _fill_random(v_0_storage, batch * d)
    _fill_random(slots_storage, batch * N * d)

    # Re-seed so both models share base + PC params; only the gate differs.
    seed(31)
    var default_model = HIRPA[P=PredictivePath](
        d, N, Float32(8.0), Float32(0.02), batch,
        PredictivePath(batch, N, d, Float32(0.02)),
        DefaultGate(),
        DefaultRead(),
        NoOpPlasticity(),
    )
    seed(31)
    var neuromod_model = HIRPA[P=PredictivePath, G=NeuromodGate](
        d, N, Float32(8.0), Float32(0.02), batch,
        PredictivePath(batch, N, d, Float32(0.02)),
        NeuromodGate(batch, N, d, Float32(0.02)),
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
    neuromod_model.forward(
        _as_2d(v_0_storage, batch, d),
        _as_3d(slots_storage, batch, N, d),
        _as_3d(new_slots_neuromod, batch, N, d),
        _as_4d(hebbian_dummy, 1, 1, 1, 1),
        _as_4d(hebbian_dummy, 1, 1, 1, 1),
        _as_2d(u_0_neuromod, batch, d),
        Float32(8.0),
    )

    var slots_divergence = _l2_squared(
        new_slots_default, new_slots_neuromod, batch * N * d
    )
    var read_divergence = _l2_squared(u_0_default, u_0_neuromod, batch * d)
    assert_true(slots_divergence > Float32(1e-6))
    assert_true(read_divergence > Float32(1e-4))

    v_0_storage.free()
    slots_storage.free()
    new_slots_default.free()
    new_slots_neuromod.free()
    hebbian_dummy.free()
    u_0_default.free()
    u_0_neuromod.free()


def test_neuromod_modulation_in_unit_interval() raises:
    """NeuromodGate.compute outputs σ(...) ∈ [0, 1]."""
    var batch = 4
    var N = 4
    var d = 16
    seed(40)
    var model = HIRPA[P=PredictivePath, G=NeuromodGate](
        d, N, Float32(8.0), Float32(0.02), batch,
        PredictivePath(batch, N, d, Float32(0.02)),
        NeuromodGate(batch, N, d, Float32(0.02)),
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

    var modulation = model.scratch.modulation()
    var modulation_storage = _allocate(batch)
    for b in range(batch):
        modulation_storage[b] = modulation[b][0]
    assert_true(_all_in_unit_interval(modulation_storage, batch))

    modulation_storage.free()
    v_0_storage.free()
    slots_storage.free()
    new_slots_storage.free()
    hebbian_dummy.free()
    u_0_storage.free()


def test_neuromod_plus_hebbian_composes() raises:
    """Full 4-way composition: HIRPA[PC, Neuromod, Hebbian read, Hebbian update]."""
    var batch = 2
    var N = 4
    var d = 8
    seed(50)
    var model = HIRPA[
        P=PredictivePath, G=NeuromodGate,
        R=HebbianRead, U=HebbianPlasticity,
    ](
        d, N, Float32(8.0), Float32(0.02), batch,
        PredictivePath(batch, N, d, Float32(0.02)),
        NeuromodGate(batch, N, d, Float32(0.02)),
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
    suite.test[test_forward_with_neuromod_runs]()
    suite.test[test_neuromod_differs_from_default_gate]()
    suite.test[test_neuromod_modulation_in_unit_interval]()
    suite.test[test_neuromod_plus_hebbian_composes]()
    suite^.run()
