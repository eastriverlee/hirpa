"""Mojo TestSuite for Sleep / consolidation (architecture §2.6)."""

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
from src.model.brain.sleep import (
    decay_hebbian,
    distill_hebbian_into_slow,
    reset_shallow_slots,
)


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


def test_decay_hebbian_shrinks_by_retention() raises:
    """H_out = (1 - β)·H_in should hold exactly everywhere."""
    var batch = 2
    var N = 3
    var d = 4
    var beta = Float32(0.1)

    var H_in = _allocate(batch * N * d * d)
    var H_out = _allocate(batch * N * d * d)
    seed(0)
    _fill_random(H_in, batch * N * d * d)

    decay_hebbian(
        _as_4d(H_out, batch, N, d, d),
        _as_4d(H_in, batch, N, d, d),
        beta, batch, N, d,
    )

    var retention = Float32(1.0) - beta
    var maximum_error: Float32 = 0.0
    for i in range(batch * N * d * d):
        var expected = retention * H_in[i]
        var actual = H_out[i]
        var err = actual - expected
        var magnitude = err if err >= Float32(0.0) else -err
        if magnitude > maximum_error:
            maximum_error = magnitude
    assert_true(maximum_error < Float32(1e-6))

    H_in.free()
    H_out.free()


def test_reset_shallow_slots_zeros_first_k() raises:
    """With reset_factor=0 and shallow_count=2, slots[:, 0..2, :] = 0; others unchanged."""
    var batch = 2
    var N = 4
    var d = 5

    var slots_storage = _allocate(batch * N * d)
    var original_deep = _allocate(batch * (N - 2) * d)
    seed(1)
    _fill_random(slots_storage, batch * N * d)

    # snapshot deep slots for later comparison
    for b in range(batch):
        for slot_index in range(2, N):
            for k in range(d):
                original_deep[b * (N - 2) * d + (slot_index - 2) * d + k] = (
                    slots_storage[b * N * d + slot_index * d + k]
                )

    reset_shallow_slots(
        _as_3d(slots_storage, batch, N, d),
        shallow_count=2, reset_factor=Float32(0.0),
        batch=batch, d=d,
    )

    # shallow slots (0, 1) should be zero
    for b in range(batch):
        for slot_index in range(2):
            for k in range(d):
                assert_true(
                    slots_storage[b * N * d + slot_index * d + k] == Float32(0.0)
                )

    # deep slots (2, 3) should be unchanged
    for b in range(batch):
        for slot_index in range(2, N):
            for k in range(d):
                var idx_after = b * N * d + slot_index * d + k
                var idx_before = b * (N - 2) * d + (slot_index - 2) * d + k
                assert_true(slots_storage[idx_after] == original_deep[idx_before])

    slots_storage.free()
    original_deep.free()


def test_distill_shifts_W_v_toward_H_mean() raises:
    """With W_v=0 and alpha=1, W_v becomes exactly mean(H) across batch+slots."""
    var batch = 2
    var N = 3
    var d = 4

    var W_v_storage = _allocate(d * d)
    var H_storage = _allocate(batch * N * d * d)
    _fill_zero(W_v_storage, d * d)
    seed(2)
    _fill_random(H_storage, batch * N * d * d)

    distill_hebbian_into_slow(
        _as_2d(W_v_storage, d, d),
        _as_4d(H_storage, batch, N, d, d),
        alpha=Float32(1.0),
        batch=batch, N=N, d=d,
    )

    # verify W_v[row, col] == mean_over_batch_and_slot(H[b, slot, row, col])
    var normalizer = Float32(batch * N)
    var maximum_error: Float32 = 0.0
    for row in range(d):
        for col in range(d):
            var accumulator: Float32 = 0.0
            for b in range(batch):
                for slot_index in range(N):
                    accumulator = accumulator + H_storage[
                        b * N * d * d + slot_index * d * d + row * d + col
                    ]
            var expected = accumulator / normalizer
            var actual = W_v_storage[row * d + col]
            var err = actual - expected
            var magnitude = err if err >= Float32(0.0) else -err
            if magnitude > maximum_error:
                maximum_error = magnitude
    assert_true(maximum_error < Float32(1e-6))

    W_v_storage.free()
    H_storage.free()


def test_full_sleep_step_runs() raises:
    """HIRPA.sleep_step composes all three primitives without error."""
    var batch = 2
    var N = 4
    var d = 8
    seed(3)
    var model = HIRPA[R=HebbianRead, U=HebbianPlasticity](
        d, N, Float32(8.0), Float32(0.02), batch,
        DefaultPath(), DefaultGate(), HebbianRead(), HebbianPlasticity(N),
    )

    var slots_storage = _allocate(batch * N * d)
    var H_in_storage = _allocate(batch * N * d * d)
    var H_out_storage = _allocate(batch * N * d * d)
    _fill_random(slots_storage, batch * N * d)
    _fill_random(H_in_storage, batch * N * d * d)

    model.sleep_step(
        _as_3d(slots_storage, batch, N, d),
        _as_4d(H_in_storage, batch, N, d, d),
        _as_4d(H_out_storage, batch, N, d, d),
        alpha=Float32(0.05),
        beta=Float32(0.1),
        shallow_count=3,
        reset_factor=Float32(0.0),
    )

    assert_true(_all_finite(slots_storage, batch * N * d))
    assert_true(_all_finite(H_out_storage, batch * N * d * d))

    # shallow slots (0..3) should be zero after reset
    for b in range(batch):
        for slot_index in range(3):
            for k in range(d):
                assert_true(
                    slots_storage[b * N * d + slot_index * d + k] == Float32(0.0)
                )

    slots_storage.free()
    H_in_storage.free()
    H_out_storage.free()


def main() raises:
    var suite = TestSuite()
    suite.test[test_decay_hebbian_shrinks_by_retention]()
    suite.test[test_reset_shallow_slots_zeros_first_k]()
    suite.test[test_distill_shifts_W_v_toward_H_mean]()
    suite.test[test_full_sleep_step_runs]()
    suite^.run()
