"""Mojo TestSuite for pure-Mojo Layer 1 wake-sleep consolidation engine."""

from std.math import abs
from std.random import random_float64, seed
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from src.tensor import FloatStorage, _allocate_zeros, _as_2d, _as_3d, _as_4d
from src.training.parent_infant import CanarySnapshot
from src.training.wake_sleep_engine import (
    commit_or_rollback_sleep,
    make_brain_hirpa,
    prepare_sleep_consolidation,
    run_wake_turn,
)


def _fill_random(mut storage: FloatStorage, count: Int):
    for i in range(count):
        storage[i] = Float32(random_float64(-0.5, 0.5))


def test_rejected_turn_blocks_fast_weight_and_slot_poisoning() raises:
    seed(42)
    var d = 8
    var N = 4
    var batch = 1
    var model = make_brain_hirpa(d, N, Float32(10.0), Float32(0.1), batch)

    var v_0 = FloatStorage(batch * d)
    _fill_random(v_0, batch * d)
    var slots = FloatStorage(batch * N * d)
    _fill_random(slots, batch * N * d)
    var slots_before = FloatStorage(batch * N * d)
    for i in range(batch * N * d):
        slots_before[i] = slots[i]
    var new_slots = _allocate_zeros(batch * N * d)
    var hebbian_in = _allocate_zeros(batch * N * d * d)
    var hebbian_out = _allocate_zeros(batch * N * d * d)
    var u_0 = _allocate_zeros(batch * d)

    var result = run_wake_turn(
        model,
        _as_2d(v_0, batch, d),
        _as_3d(slots, batch, N, d),
        _as_3d(new_slots, batch, N, d),
        _as_4d(hebbian_in, batch, N, d, d),
        _as_4d(hebbian_out, batch, N, d, d),
        _as_2d(u_0, batch, d),
        Float32(5.0),
        False,
    )
    assert_false(result.committed_plasticity)
    assert_true(result.modulation >= Float32(0.0) and result.modulation <= Float32(1.0))
    for i in range(batch * N * d * d):
        assert_equal(hebbian_in[i], Float32(0.0))
    for i in range(batch * N * d):
        assert_equal(slots[i], slots_before[i])


def test_accepted_turn_updates_hebbian_and_sleep_consolidates() raises:
    seed(7)
    var d = 8
    var N = 4
    var batch = 1
    var model = make_brain_hirpa(d, N, Float32(10.0), Float32(0.1), batch)

    var v_0 = FloatStorage(batch * d)
    _fill_random(v_0, batch * d)
    var slots = FloatStorage(batch * N * d)
    _fill_random(slots, batch * N * d)
    var deep_before = slots[2 * d]
    var new_slots = _allocate_zeros(batch * N * d)
    var hebbian_in = _allocate_zeros(batch * N * d * d)
    var hebbian_out = _allocate_zeros(batch * N * d * d)
    var u_0 = _allocate_zeros(batch * d)

    var wake = run_wake_turn(
        model,
        _as_2d(v_0, batch, d),
        _as_3d(slots, batch, N, d),
        _as_3d(new_slots, batch, N, d),
        _as_4d(hebbian_in, batch, N, d, d),
        _as_4d(hebbian_out, batch, N, d, d),
        _as_2d(u_0, batch, d),
        Float32(5.0),
        True,
    )
    assert_true(wake.committed_plasticity)
    assert_true(wake.mean_error_norm > Float32(0.0))
    var deep_after_wake = slots[2 * d]

    var state = prepare_sleep_consolidation(
        model,
        _as_3d(slots, batch, N, d),
        _as_4d(hebbian_in, batch, N, d, d),
        _as_4d(hebbian_out, batch, N, d, d),
        Float32(0.5),
        Float32(0.5),
        2,
        Float32(0.0),
    )
    var baseline = CanarySnapshot(Float32(0.70), Float32(0.58), Float32(0.75), Float32(0.90))
    var candidate = CanarySnapshot(Float32(0.71), Float32(0.59), Float32(0.75), Float32(0.91))
    var report = commit_or_rollback_sleep(
        model,
        _as_3d(slots, batch, N, d),
        _as_4d(hebbian_in, batch, N, d, d),
        _as_4d(hebbian_out, batch, N, d, d),
        state,
        baseline,
        candidate,
        Float32(0.02),
    )
    assert_true(report.promoted)
    assert_true(report.fast_weight_norm_before > Float32(0.0))
    assert_true(report.slow_weight_delta_norm > Float32(0.0))
    assert_true(
        abs(report.fast_weight_norm_after - Float32(0.5) * report.fast_weight_norm_before)
        < Float32(1e-4)
    )
    assert_equal(slots[0], Float32(0.0))
    assert_equal(slots[d], Float32(0.0))
    assert_equal(slots[2 * d], deep_after_wake)
    assert_true(deep_after_wake != deep_before)


def test_failed_canary_rolls_back_all_state_exactly() raises:
    seed(13)
    var d = 8
    var N = 4
    var batch = 1
    var model = make_brain_hirpa(d, N, Float32(10.0), Float32(0.1), batch)

    var v_0 = FloatStorage(batch * d)
    _fill_random(v_0, batch * d)
    var slots = FloatStorage(batch * N * d)
    _fill_random(slots, batch * N * d)
    var new_slots = _allocate_zeros(batch * N * d)
    var hebbian_in = _allocate_zeros(batch * N * d * d)
    var hebbian_out = _allocate_zeros(batch * N * d * d)
    var u_0 = _allocate_zeros(batch * d)

    _ = run_wake_turn(
        model,
        _as_2d(v_0, batch, d),
        _as_3d(slots, batch, N, d),
        _as_3d(new_slots, batch, N, d),
        _as_4d(hebbian_in, batch, N, d, d),
        _as_4d(hebbian_out, batch, N, d, d),
        _as_2d(u_0, batch, d),
        Float32(5.0),
        True,
    )

    var w_v_before = FloatStorage(d * d)
    var w_v = model.base.W_v()
    for row in range(d):
        for col in range(d):
            w_v_before[row * d + col] = w_v[row, col][0]
    var shallow_before = slots[0]
    var hebbian_out_before = hebbian_out[0]

    var state = prepare_sleep_consolidation(
        model,
        _as_3d(slots, batch, N, d),
        _as_4d(hebbian_in, batch, N, d, d),
        _as_4d(hebbian_out, batch, N, d, d),
        Float32(0.5),
        Float32(0.5),
        2,
        Float32(0.0),
    )
    var baseline = CanarySnapshot(Float32(0.70), Float32(0.58), Float32(0.75), Float32(0.90))
    var regressed = CanarySnapshot(Float32(0.65), Float32(0.58), Float32(0.75), Float32(0.90))
    var report = commit_or_rollback_sleep(
        model,
        _as_3d(slots, batch, N, d),
        _as_4d(hebbian_in, batch, N, d, d),
        _as_4d(hebbian_out, batch, N, d, d),
        state,
        baseline,
        regressed,
        Float32(0.02),
    )
    assert_false(report.promoted)
    assert_equal(report.failed_metric, "eval_ood_accuracy")
    assert_equal(report.slow_weight_delta_norm, Float32(0.0))
    assert_equal(report.fast_weight_norm_after, report.fast_weight_norm_before)
    assert_equal(slots[0], shallow_before)
    assert_equal(hebbian_out[0], hebbian_out_before)
    for row in range(d):
        for col in range(d):
            assert_equal(w_v[row, col][0], w_v_before[row * d + col])


def main() raises:
    var suite = TestSuite()
    suite.test[test_rejected_turn_blocks_fast_weight_and_slot_poisoning]()
    suite.test[test_accepted_turn_updates_hebbian_and_sleep_consolidates]()
    suite.test[test_failed_canary_rolls_back_all_state_exactly]()
    suite^.run()