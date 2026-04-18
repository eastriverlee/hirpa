"""Mojo TestSuite for HIRPA memory array primitive."""

from std.algorithm.functional import IndexList
from std.math import isnan, isinf
from std.memory import alloc
from std.random import random_float64, seed
from std.testing import TestSuite, assert_true

from layout import Layout, LayoutTensor, UNKNOWN_VALUE
from layout.runtime_layout import RuntimeLayout

from src.model.memory_array import (
    Float2D,
    Float3D,
    FloatStorage,
    Layout2D,
    Layout3D,
    MemoryArrayScratch,
    MemoryArrayState,
    Runtime2D,
    Runtime3D,
    forward,
)


fn _allocate_tensor(count: Int) -> FloatStorage:
    return alloc[Scalar[DType.float32]](count)


fn _randomize(storage: FloatStorage, count: Int):
    for i in range(count):
        storage[i] = Float32(random_float64(-1.0, 1.0))


fn _as_2d_view(storage: FloatStorage, rows: Int, cols: Int) -> Float2D:
    return Float2D(storage, Runtime2D.row_major(IndexList[2](rows, cols)))


fn _as_3d_view(
    storage: FloatStorage, depth: Int, rows: Int, cols: Int
) -> Float3D:
    return Float3D(storage, Runtime3D.row_major(IndexList[3](depth, rows, cols)))


fn _all_finite(storage: FloatStorage, count: Int) -> Bool:
    for i in range(count):
        var value = storage[i]
        if isnan(value) or isinf(value):
            return False
    return True


fn _l2_squared(a: FloatStorage, b: FloatStorage, count: Int) -> Float32:
    var accumulator: Float32 = 0.0
    for i in range(count):
        var diff = a[i] - b[i]
        accumulator = accumulator + diff * diff
    return accumulator


def test_forward_runs() raises:
    var batch = 3
    var slot_count = 4
    var dimension = 16
    seed(0)
    var state = MemoryArrayState(dimension, slot_count, Float32(8.0), Float32(0.02))
    var scratch = MemoryArrayScratch(batch, slot_count, dimension)

    var v_0_storage = _allocate_tensor(batch * dimension)
    var slots_storage = _allocate_tensor(batch * slot_count * dimension)
    var new_slots_storage = _allocate_tensor(batch * slot_count * dimension)
    var u_0_storage = _allocate_tensor(batch * dimension)

    _randomize(v_0_storage, batch * dimension)
    _randomize(slots_storage, batch * slot_count * dimension)

    forward(
        _as_2d_view(v_0_storage, batch, dimension),
        _as_3d_view(slots_storage, batch, slot_count, dimension),
        _as_3d_view(new_slots_storage, batch, slot_count, dimension),
        _as_2d_view(u_0_storage, batch, dimension),
        state,
        scratch,
        Float32(8.0),
    )

    assert_true(_all_finite(new_slots_storage, batch * slot_count * dimension))
    assert_true(_all_finite(u_0_storage, batch * dimension))

    v_0_storage.free()
    slots_storage.free()
    new_slots_storage.free()
    u_0_storage.free()


def test_gate_zero_preserves_slots() raises:
    var batch = 2
    var slot_count = 4
    var dimension = 16
    seed(1)
    var state = MemoryArrayState(dimension, slot_count, Float32(8.0), Float32(0.02))
    var scratch = MemoryArrayScratch(batch, slot_count, dimension)

    var v_0_storage = _allocate_tensor(batch * dimension)
    var slots_storage = _allocate_tensor(batch * slot_count * dimension)
    var new_slots_storage = _allocate_tensor(batch * slot_count * dimension)
    var u_0_storage = _allocate_tensor(batch * dimension)

    _randomize(v_0_storage, batch * dimension)
    _randomize(slots_storage, batch * slot_count * dimension)

    forward(
        _as_2d_view(v_0_storage, batch, dimension),
        _as_3d_view(slots_storage, batch, slot_count, dimension),
        _as_3d_view(new_slots_storage, batch, slot_count, dimension),
        _as_2d_view(u_0_storage, batch, dimension),
        state,
        scratch,
        Float32(0.0),
    )

    var drift = _l2_squared(
        new_slots_storage, slots_storage, batch * slot_count * dimension
    )
    assert_true(drift < Float32(1e-6))

    v_0_storage.free()
    slots_storage.free()
    new_slots_storage.free()
    u_0_storage.free()


def test_longer_turn_updates_more() raises:
    var batch = 4
    var slot_count = 4
    var dimension = 16
    seed(2)
    var state = MemoryArrayState(dimension, slot_count, Float32(8.0), Float32(0.02))
    var scratch = MemoryArrayScratch(batch, slot_count, dimension)

    var v_0_storage = _allocate_tensor(batch * dimension)
    var slots_storage = _allocate_tensor(batch * slot_count * dimension)
    var new_short_storage = _allocate_tensor(batch * slot_count * dimension)
    var new_long_storage = _allocate_tensor(batch * slot_count * dimension)
    var u_0_storage = _allocate_tensor(batch * dimension)

    _randomize(v_0_storage, batch * dimension)
    _randomize(slots_storage, batch * slot_count * dimension)

    forward(
        _as_2d_view(v_0_storage, batch, dimension),
        _as_3d_view(slots_storage, batch, slot_count, dimension),
        _as_3d_view(new_short_storage, batch, slot_count, dimension),
        _as_2d_view(u_0_storage, batch, dimension),
        state,
        scratch,
        Float32(8.0),
    )
    forward(
        _as_2d_view(v_0_storage, batch, dimension),
        _as_3d_view(slots_storage, batch, slot_count, dimension),
        _as_3d_view(new_long_storage, batch, slot_count, dimension),
        _as_2d_view(u_0_storage, batch, dimension),
        state,
        scratch,
        Float32(64.0),
    )

    var short_drift = _l2_squared(
        new_short_storage, slots_storage, batch * slot_count * dimension
    )
    var long_drift = _l2_squared(
        new_long_storage, slots_storage, batch * slot_count * dimension
    )
    assert_true(long_drift > short_drift)

    v_0_storage.free()
    slots_storage.free()
    new_short_storage.free()
    new_long_storage.free()
    u_0_storage.free()


def test_configurable_dims() raises:
    var batch = 2
    var slot_count = 3
    var dimension = 8
    seed(3)
    var state = MemoryArrayState(dimension, slot_count, Float32(4.0), Float32(0.02))
    var scratch = MemoryArrayScratch(batch, slot_count, dimension)

    var v_0_storage = _allocate_tensor(batch * dimension)
    var slots_storage = _allocate_tensor(batch * slot_count * dimension)
    var new_slots_storage = _allocate_tensor(batch * slot_count * dimension)
    var u_0_storage = _allocate_tensor(batch * dimension)

    _randomize(v_0_storage, batch * dimension)
    _randomize(slots_storage, batch * slot_count * dimension)

    forward(
        _as_2d_view(v_0_storage, batch, dimension),
        _as_3d_view(slots_storage, batch, slot_count, dimension),
        _as_3d_view(new_slots_storage, batch, slot_count, dimension),
        _as_2d_view(u_0_storage, batch, dimension),
        state,
        scratch,
        Float32(2.0),
    )

    assert_true(_all_finite(new_slots_storage, batch * slot_count * dimension))
    assert_true(_all_finite(u_0_storage, batch * dimension))

    v_0_storage.free()
    slots_storage.free()
    new_slots_storage.free()
    u_0_storage.free()


def main() raises:
    var suite = TestSuite()
    suite.test[test_forward_runs]()
    suite.test[test_gate_zero_preserves_slots]()
    suite.test[test_longer_turn_updates_more]()
    suite.test[test_configurable_dims]()
    suite^.run()
