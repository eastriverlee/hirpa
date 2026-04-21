"""End-to-end Mojo test: PyTorch-trained weights → raw files → Mojo storage.

Depends on the fixture at `/tmp/hirpa_weight_fixture/` — created by
`scripts/fixture_weights_for_mojo.py` in the `train` pixi env.
"""

from std.testing import TestSuite, assert_true

from src.model.weight_loader import (
    allocate_and_load_float32_blob,
    find_entry_by_name,
    load_manifest,
)


comptime FixtureRoot = "/tmp/hirpa_weight_fixture/converted"


def test_manifest_lists_expected_tensors() raises:
    var entries = load_manifest(String(FixtureRoot) + String("/manifest.tsv"))
    # BaseHIRPA has: w_in, w_out, w_gate, gate_bias_raw, read_bias_raw,
    # w_q, w_k, w_v, w_halt + embedding.table = 10 tensors
    assert_true(len(entries) == 10)


def test_w_v_loads_as_constant_half() raises:
    var entries = load_manifest(String(FixtureRoot) + String("/manifest.tsv"))
    var entry = find_entry_by_name(entries, String("model.w_v"))
    var blob_path = String(FixtureRoot) + String("/") + entry.filename
    var storage = allocate_and_load_float32_blob(
        blob_path, entry.element_count()
    )
    # Fixture fills w_v with 0.5 at every cell
    for index in range(entry.element_count()):
        var value = storage[index]
        var difference = value - Float32(0.5)
        var absolute_difference = (
            difference if difference >= Float32(0.0) else -difference
        )
        assert_true(absolute_difference < Float32(1e-6))
    storage.free()


def test_embedding_table_cells_load_correctly() raises:
    var entries = load_manifest(String(FixtureRoot) + String("/manifest.tsv"))
    var entry = find_entry_by_name(entries, String("embedding.table"))
    var blob_path = String(FixtureRoot) + String("/") + entry.filename
    var storage = allocate_and_load_float32_blob(
        blob_path, entry.element_count()
    )
    # Fixture: row-major 8 × 4 with [0, 0] = 3.14 and [1, 1] = 2.71
    # Linear indices: [0, 0] = 0*4 + 0 = 0; [1, 1] = 1*4 + 1 = 5
    var cell_0_0 = storage[0]
    var difference_pi = cell_0_0 - Float32(3.14)
    var absolute_pi = (
        difference_pi if difference_pi >= Float32(0.0) else -difference_pi
    )
    assert_true(absolute_pi < Float32(1e-5))

    var cell_1_1 = storage[5]
    var difference_e = cell_1_1 - Float32(2.71)
    var absolute_e = (
        difference_e if difference_e >= Float32(0.0) else -difference_e
    )
    assert_true(absolute_e < Float32(1e-5))

    # Other cells should be zero per fixture
    var cell_2_2 = storage[10]
    assert_true(cell_2_2 == Float32(0.0))
    storage.free()


def test_all_tensor_sizes_load() raises:
    var entries = load_manifest(String(FixtureRoot) + String("/manifest.tsv"))
    for entry_index in range(len(entries)):
        var entry = entries[entry_index].copy()
        var blob_path = String(FixtureRoot) + String("/") + entry.filename
        var storage = allocate_and_load_float32_blob(
            blob_path, entry.element_count()
        )
        assert_true(entry.element_count() > 0)
        storage.free()


def main() raises:
    var suite = TestSuite()
    suite.test[test_manifest_lists_expected_tensors]()
    suite.test[test_w_v_loads_as_constant_half]()
    suite.test[test_embedding_table_cells_load_correctly]()
    suite.test[test_all_tensor_sizes_load]()
    suite^.run()
