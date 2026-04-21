"""Mojo TestSuite for PyTorch weight loader."""

from std.testing import TestSuite, assert_true

from src.tensor import _allocate_zeros
from src.model.weight_loader import (
    WeightManifestEntry,
    allocate_and_load_float32_blob,
    find_entry_by_name,
    load_manifest,
    load_float32_blob_into_storage,
)


def _write_float32_blob_via_python(
    path: String, values: List[Float32]
) raises:
    from std.python import Python
    var numpy = Python.import_module("numpy")
    var builtins = Python.import_module("builtins")
    var python_list = builtins.list()
    for index in range(len(values)):
        python_list.append(Float64(values[index]))
    var array = numpy.array(python_list, dtype=numpy.float32)
    var raw_bytes = array.tobytes()
    var file_handle = builtins.open(path, "wb")
    file_handle.write(raw_bytes)
    file_handle.close()


def test_load_known_blob_values() raises:
    var values = List[Float32]()
    values.append(Float32(1.5))
    values.append(Float32(-2.25))
    values.append(Float32(3.75))
    values.append(Float32(0.0))
    _write_float32_blob_via_python(String("/tmp/test_weight_blob.f32"), values)

    var storage = allocate_and_load_float32_blob(
        String("/tmp/test_weight_blob.f32"), 4
    )
    assert_true(storage[0] == Float32(1.5))
    assert_true(storage[1] == Float32(-2.25))
    assert_true(storage[2] == Float32(3.75))
    assert_true(storage[3] == Float32(0.0))
    storage.free()


def test_load_blob_size_mismatch_raises() raises:
    var values = List[Float32]()
    values.append(Float32(1.0))
    values.append(Float32(2.0))
    _write_float32_blob_via_python(String("/tmp/test_weight_blob_mismatch.f32"), values)

    var raised = False
    try:
        var _s = allocate_and_load_float32_blob(
            String("/tmp/test_weight_blob_mismatch.f32"), 10
        )
    except Error:
        raised = True
    assert_true(raised)


def test_load_blob_into_existing_storage() raises:
    var values = List[Float32]()
    values.append(Float32(7.5))
    values.append(Float32(-1.25))
    _write_float32_blob_via_python(
        String("/tmp/test_weight_blob_inplace.f32"), values
    )
    var storage = _allocate_zeros(2)
    load_float32_blob_into_storage(
        String("/tmp/test_weight_blob_inplace.f32"), 2, storage
    )
    assert_true(storage[0] == Float32(7.5))
    assert_true(storage[1] == Float32(-1.25))
    storage.free()


def test_manifest_parses_expected_rows() raises:
    var manifest_path = String("/tmp/test_weight_manifest.tsv")
    with open(manifest_path, "w") as file_handle:
        file_handle.write("# header\n")
        file_handle.write("model.w_in_per_slot\tf32\t4,16,16\tmodel__w_in_per_slot.f32\n")
        file_handle.write("embedding.table\tf32\t32,8\tembedding__table.f32\n")
    var entries = load_manifest(manifest_path)
    assert_true(len(entries) == 2)
    assert_true(entries[0].tensor_name == String("model.w_in_per_slot"))
    assert_true(entries[0].dtype == String("f32"))
    assert_true(len(entries[0].shape) == 3)
    assert_true(entries[0].shape[0] == 4)
    assert_true(entries[0].shape[1] == 16)
    assert_true(entries[0].shape[2] == 16)
    assert_true(entries[0].element_count() == 4 * 16 * 16)
    assert_true(entries[1].tensor_name == String("embedding.table"))
    assert_true(entries[1].element_count() == 32 * 8)


def test_find_entry_by_name_returns_match() raises:
    var entries = List[WeightManifestEntry]()
    var shape_a = List[Int]()
    shape_a.append(2)
    shape_a.append(3)
    entries.append(WeightManifestEntry(
        String("alpha"), String("f32"), shape_a^, String("alpha.f32")
    ))
    var shape_b = List[Int]()
    shape_b.append(5)
    entries.append(WeightManifestEntry(
        String("beta"), String("f32"), shape_b^, String("beta.f32")
    ))
    var found = find_entry_by_name(entries, String("beta"))
    assert_true(found.tensor_name == String("beta"))
    assert_true(found.filename == String("beta.f32"))


def test_find_entry_missing_raises() raises:
    var entries = List[WeightManifestEntry]()
    var raised = False
    try:
        var _e = find_entry_by_name(entries, String("nonexistent"))
    except Error:
        raised = True
    assert_true(raised)


def main() raises:
    var suite = TestSuite()
    suite.test[test_load_known_blob_values]()
    suite.test[test_load_blob_size_mismatch_raises]()
    suite.test[test_load_blob_into_existing_storage]()
    suite.test[test_manifest_parses_expected_rows]()
    suite.test[test_find_entry_by_name_returns_match]()
    suite.test[test_find_entry_missing_raises]()
    suite^.run()
