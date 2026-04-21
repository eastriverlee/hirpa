"""Numerical equivalence test — Mojo HIRPA.forward vs PyTorch forward.

Depends on fixture at `/tmp/hirpa_forward_fixture/` built by
`scripts/fixture_forward_equivalence.py` (PyTorch side). This test
loads the same weights into Mojo, runs one forward turn with the same
input, and compares `u_0` against the expected tensor written by
PyTorch.

**Tolerance**: 2e-2 absolute (≈ 3% relative on our init-scale 0.3
fixture). Tighter bit-level equivalence would require matched matmul
kernels / accumulation orders across the two implementations; the
purpose of this test is spec-drift detection, not kernel parity. If
drift exceeds a few percent, one side has diverged from
`architecture.md` §2.3–§2.4.
"""

from std.testing import TestSuite, assert_true

from src.tensor import _allocate_zeros, _as_2d, _as_3d, _as_4d
from src.model.memory_array import (
    DefaultGate,
    DefaultPath,
    DefaultRead,
    HIRPA,
    MemoryArrayBase,
    NoOpPlasticity,
)
from src.model.weight_loader import (
    allocate_and_load_float32_blob,
    apply_trained_weights_to_base,
)


comptime FixtureRoot = "/tmp/hirpa_forward_fixture"
comptime SlotDim = 8
comptime SlotCount = 4
comptime ReferenceTurn = Float32(4.0)


def test_mojo_forward_matches_pytorch_u0() raises:
    var storage_v_0 = allocate_and_load_float32_blob(
        String(FixtureRoot) + String("/sample.f32"), SlotDim
    )
    var storage_slots = allocate_and_load_float32_blob(
        String(FixtureRoot) + String("/slots.f32"), SlotCount * SlotDim
    )
    var expected_u_0 = allocate_and_load_float32_blob(
        String(FixtureRoot) + String("/u0_expected.f32"), SlotDim
    )

    var batch = 1
    var model = HIRPA(
        SlotDim, SlotCount, ReferenceTurn, Float32(0.3), batch,
        DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
    )

    apply_trained_weights_to_base(
        model.base, String(FixtureRoot) + String("/converted")
    )

    var slots_storage = _allocate_zeros(batch * SlotCount * SlotDim)
    for i in range(batch * SlotCount * SlotDim):
        slots_storage[i] = storage_slots[i]
    var new_slots_storage = _allocate_zeros(batch * SlotCount * SlotDim)
    var hebbian_in_storage = _allocate_zeros(batch * SlotCount * SlotDim * SlotDim)
    var hebbian_out_storage = _allocate_zeros(batch * SlotCount * SlotDim * SlotDim)
    var u_0_storage = _allocate_zeros(batch * SlotDim)

    model.forward(
        _as_2d(storage_v_0, batch, SlotDim),
        _as_3d(slots_storage, batch, SlotCount, SlotDim),
        _as_3d(new_slots_storage, batch, SlotCount, SlotDim),
        _as_4d(hebbian_in_storage, batch, SlotCount, SlotDim, SlotDim),
        _as_4d(hebbian_out_storage, batch, SlotCount, SlotDim, SlotDim),
        _as_2d(u_0_storage, batch, SlotDim),
        Float32(1.0),
    )

    var max_absolute_difference = Float32(0.0)
    for feature_index in range(SlotDim):
        var mojo_value = u_0_storage[feature_index]
        var pytorch_value = expected_u_0[feature_index]
        var difference = mojo_value - pytorch_value
        var absolute = (
            difference if difference >= Float32(0.0) else -difference
        )
        if absolute > max_absolute_difference:
            max_absolute_difference = absolute

    # Print for debugging in case of failure
    print("max absolute difference:", max_absolute_difference)
    print("mojo u_0[0..4]:", u_0_storage[0], u_0_storage[1], u_0_storage[2], u_0_storage[3])
    print("pytorch u_0[0..4]:", expected_u_0[0], expected_u_0[1], expected_u_0[2], expected_u_0[3])

    assert_true(max_absolute_difference < Float32(2e-2))

    storage_v_0.free()
    storage_slots.free()
    expected_u_0.free()
    slots_storage.free()
    new_slots_storage.free()
    hebbian_in_storage.free()
    hebbian_out_storage.free()
    u_0_storage.free()


def main() raises:
    var suite = TestSuite()
    suite.test[test_mojo_forward_matches_pytorch_u0]()
    suite^.run()
