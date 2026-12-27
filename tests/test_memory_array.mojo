"""Mojo TestSuite for HIRPA memory-array base (default strategies)."""

from std.math import isnan, isinf
from std.random import random_float64, seed
from std.testing import TestSuite, assert_true

from src.tensor import (
    Float2D,
    Float3D,
    Float4D,
    FloatStorage,
    _as_2d,
    _as_3d,
    _as_4d,
)
from src.model.memory_array import (
    DefaultGate,
    DefaultPath,
    DefaultRead,
    HIRPA,
    NoOpPlasticity,
)


def _allocate(count: Int) -> FloatStorage:
    return FloatStorage(count)


def _fill_random(mut storage: FloatStorage, count: Int):
    for i in range(count):
        storage[i] = Float32(random_float64(-1.0, 1.0))


def _fill_zero(mut storage: FloatStorage, count: Int):
    for i in range(count):
        storage[i] = Float32(0.0)





def _all_finite(storage: FloatStorage, count: Int) -> Bool:
    for i in range(count):
        var value = storage[i]
        if isnan(value) or isinf(value):
            return False
    return True


def _l2_squared(a: FloatStorage, b: FloatStorage, count: Int) -> Float32:
    var accumulator: Float32 = 0.0
    for i in range(count):
        var diff = a[i] - b[i]
        accumulator = accumulator + diff * diff
    return accumulator


def test_forward_runs() raises:
    var batch = 3
    var N = 4
    var d = 16
    seed(0)
    var model = HIRPA(d, N, Float32(8.0), Float32(0.02), batch, DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity())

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


def test_gate_zero_preserves_slots() raises:
    var batch = 2
    var N = 4
    var d = 16
    seed(1)
    var model = HIRPA(d, N, Float32(8.0), Float32(0.02), batch, DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity())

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
        Float32(0.0),
    )

    var drift = _l2_squared(
        new_slots_storage, slots_storage, batch * N * d
    )
    assert_true(drift < Float32(1e-6))

    v_0_storage.free()
    slots_storage.free()
    new_slots_storage.free()
    hebbian_dummy.free()
    u_0_storage.free()


def test_longer_turn_updates_more() raises:
    var batch = 4
    var N = 4
    var d = 16
    seed(2)
    var model = HIRPA(d, N, Float32(8.0), Float32(0.02), batch, DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity())

    var v_0_storage = _allocate(batch * d)
    var slots_storage = _allocate(batch * N * d)
    var new_short_storage = _allocate(batch * N * d)
    var new_long_storage = _allocate(batch * N * d)
    var hebbian_dummy = _allocate(1)
    var u_0_storage = _allocate(batch * d)

    _fill_random(v_0_storage, batch * d)
    _fill_random(slots_storage, batch * N * d)

    model.forward(
        _as_2d(v_0_storage, batch, d),
        _as_3d(slots_storage, batch, N, d),
        _as_3d(new_short_storage, batch, N, d),
        _as_4d(hebbian_dummy, 1, 1, 1, 1),
        _as_4d(hebbian_dummy, 1, 1, 1, 1),
        _as_2d(u_0_storage, batch, d),
        Float32(8.0),
    )
    model.forward(
        _as_2d(v_0_storage, batch, d),
        _as_3d(slots_storage, batch, N, d),
        _as_3d(new_long_storage, batch, N, d),
        _as_4d(hebbian_dummy, 1, 1, 1, 1),
        _as_4d(hebbian_dummy, 1, 1, 1, 1),
        _as_2d(u_0_storage, batch, d),
        Float32(64.0),
    )

    var short_drift = _l2_squared(
        new_short_storage, slots_storage, batch * N * d
    )
    var long_drift = _l2_squared(
        new_long_storage, slots_storage, batch * N * d
    )
    assert_true(long_drift > short_drift)

    v_0_storage.free()
    slots_storage.free()
    new_short_storage.free()
    new_long_storage.free()
    hebbian_dummy.free()
    u_0_storage.free()


def test_configurable_dims() raises:
    var batch = 2
    var N = 3
    var d = 8
    seed(3)
    var model = HIRPA(d, N, Float32(4.0), Float32(0.02), batch, DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity())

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
        Float32(2.0),
    )

    assert_true(_all_finite(new_slots_storage, batch * N * d))
    assert_true(_all_finite(u_0_storage, batch * d))

    v_0_storage.free()
    slots_storage.free()
    new_slots_storage.free()
    hebbian_dummy.free()
    u_0_storage.free()


def main() raises:
    var suite = TestSuite()
    suite.test[test_forward_runs]()
    suite.test[test_gate_zero_preserves_slots]()
    suite.test[test_longer_turn_updates_more]()
    suite.test[test_configurable_dims]()
    suite^.run()
