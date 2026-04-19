"""Mojo TestSuite for Hebbian fast weights (HIRPA[R=HebbianRead, U=HebbianPlasticity])."""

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


fn _maximum_absolute_difference(
    left: FloatStorage, right: FloatStorage, count: Int,
) -> Float32:
    var largest: Float32 = 0.0
    for i in range(count):
        var difference = left[i] - right[i]
        var magnitude = difference if difference >= Float32(0.0) else -difference
        if magnitude > largest:
            largest = magnitude
    return largest


fn _l2_squared(left: FloatStorage, right: FloatStorage, count: Int) -> Float32:
    var accumulator: Float32 = 0.0
    for i in range(count):
        var difference = left[i] - right[i]
        accumulator = accumulator + difference * difference
    return accumulator


def test_forward_with_hebbian_runs() raises:
    var batch = 2
    var N = 4
    var d = 16
    seed(0)
    var model = HIRPA[R=HebbianRead, U=HebbianPlasticity](
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), HebbianRead(), HebbianPlasticity(N),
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


def test_hebbian_read_matches_base_when_H_is_zero() raises:
    """With H=0 the Hebbian read should match the Default read numerically."""
    var batch = 2
    var N = 4
    var d = 16

    var v_0_storage = _allocate(batch * d)
    var slots_storage = _allocate(batch * N * d)
    var new_slots_base = _allocate(batch * N * d)
    var new_slots_hebbian = _allocate(batch * N * d)
    var hebbian_in_storage = _allocate(batch * N * d * d)
    var hebbian_out_storage = _allocate(batch * N * d * d)
    var hebbian_dummy = _allocate(1)
    var u_0_base = _allocate(batch * d)
    var u_0_hebbian = _allocate(batch * d)

    seed(1)
    _fill_random(v_0_storage, batch * d)
    _fill_random(slots_storage, batch * N * d)
    _fill_zero(hebbian_in_storage, batch * N * d * d)

    # Re-seed before each model so their MemoryArrayBase init draws identical params.
    seed(2)
    var base_model = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )
    seed(2)
    var hebbian_model = HIRPA[R=HebbianRead, U=HebbianPlasticity](
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), HebbianRead(), HebbianPlasticity(N),
    )

    base_model.forward(
        _as_2d(v_0_storage, batch, d),
        _as_3d(slots_storage, batch, N, d),
        _as_3d(new_slots_base, batch, N, d),
        _as_4d(hebbian_dummy, 1, 1, 1, 1),
        _as_4d(hebbian_dummy, 1, 1, 1, 1),
        _as_2d(u_0_base, batch, d),
        Float32(8.0),
    )
    hebbian_model.forward(
        _as_2d(v_0_storage, batch, d),
        _as_3d(slots_storage, batch, N, d),
        _as_3d(new_slots_hebbian, batch, N, d),
        _as_4d(hebbian_in_storage, batch, N, d, d),
        _as_4d(hebbian_out_storage, batch, N, d, d),
        _as_2d(u_0_hebbian, batch, d),
        Float32(8.0),
    )

    var slots_difference = _maximum_absolute_difference(
        new_slots_base, new_slots_hebbian, batch * N * d
    )
    var read_difference = _maximum_absolute_difference(
        u_0_base, u_0_hebbian, batch * d
    )
    assert_true(slots_difference < Float32(1e-5))
    assert_true(read_difference < Float32(1e-4))

    v_0_storage.free()
    slots_storage.free()
    new_slots_base.free()
    new_slots_hebbian.free()
    hebbian_in_storage.free()
    hebbian_out_storage.free()
    hebbian_dummy.free()
    u_0_base.free()
    u_0_hebbian.free()


def test_hebbian_read_differs_when_H_is_nonzero() raises:
    var batch = 2
    var N = 4
    var d = 16

    var v_0_storage = _allocate(batch * d)
    var slots_storage = _allocate(batch * N * d)
    var new_slots_base = _allocate(batch * N * d)
    var new_slots_hebbian = _allocate(batch * N * d)
    var hebbian_in_storage = _allocate(batch * N * d * d)
    var hebbian_out_storage = _allocate(batch * N * d * d)
    var hebbian_dummy = _allocate(1)
    var u_0_base = _allocate(batch * d)
    var u_0_hebbian = _allocate(batch * d)

    seed(3)
    _fill_random(v_0_storage, batch * d)
    _fill_random(slots_storage, batch * N * d)
    _fill_random(hebbian_in_storage, batch * N * d * d)

    seed(4)
    var base_model = HIRPA(
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )
    seed(4)
    var hebbian_model = HIRPA[R=HebbianRead, U=HebbianPlasticity](
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), HebbianRead(), HebbianPlasticity(N),
    )

    base_model.forward(
        _as_2d(v_0_storage, batch, d),
        _as_3d(slots_storage, batch, N, d),
        _as_3d(new_slots_base, batch, N, d),
        _as_4d(hebbian_dummy, 1, 1, 1, 1),
        _as_4d(hebbian_dummy, 1, 1, 1, 1),
        _as_2d(u_0_base, batch, d),
        Float32(8.0),
    )
    hebbian_model.forward(
        _as_2d(v_0_storage, batch, d),
        _as_3d(slots_storage, batch, N, d),
        _as_3d(new_slots_hebbian, batch, N, d),
        _as_4d(hebbian_in_storage, batch, N, d, d),
        _as_4d(hebbian_out_storage, batch, N, d, d),
        _as_2d(u_0_hebbian, batch, d),
        Float32(8.0),
    )

    var read_difference = _l2_squared(u_0_base, u_0_hebbian, batch * d)
    assert_true(read_difference > Float32(1e-3))

    v_0_storage.free()
    slots_storage.free()
    new_slots_base.free()
    new_slots_hebbian.free()
    hebbian_in_storage.free()
    hebbian_out_storage.free()
    hebbian_dummy.free()
    u_0_base.free()
    u_0_hebbian.free()


def test_hebbian_update_produces_rank_one_increment() raises:
    """From H=0, one Hebbian step must produce a non-zero H_out."""
    var batch = 1
    var N = 2
    var d = 8
    seed(5)
    var model = HIRPA[R=HebbianRead, U=HebbianPlasticity](
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), HebbianRead(), HebbianPlasticity(N),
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

    var any_nonzero = False
    for i in range(batch * N * d * d):
        if hebbian_out_storage[i] != Float32(0.0):
            any_nonzero = True
            break
    assert_true(any_nonzero)
    assert_true(_all_finite(hebbian_out_storage, batch * N * d * d))

    v_0_storage.free()
    slots_storage.free()
    new_slots_storage.free()
    hebbian_in_storage.free()
    hebbian_out_storage.free()
    u_0_storage.free()


def main() raises:
    var suite = TestSuite()
    suite.test[test_forward_with_hebbian_runs]()
    suite.test[test_hebbian_read_matches_base_when_H_is_zero]()
    suite.test[test_hebbian_read_differs_when_H_is_nonzero]()
    suite.test[test_hebbian_update_produces_rank_one_increment]()
    suite^.run()
