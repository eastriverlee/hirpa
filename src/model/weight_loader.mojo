"""PyTorch → Mojo weight loader via raw Float32 manifest.

The hybrid training stack writes weights as safetensors on the
PyTorch side; `scripts/convert_safetensors_to_raw.py` peels them
into per-tensor Float32 binary blobs + a TSV manifest. This module
reads that manifest and copies blobs into the Mojo `MemoryArrayBase`
and `TextEncoder` storages.

Format:
- `manifest.tsv` — one line per tensor, `name\\tdtype\\tshape\\tfilename`.
- `<filename>.f32` — native little-endian Float32, row-major flattening.

Both PyTorch-side writes and Mojo-side reads use Float32. Higher
precision (fp64) or lower (bf16 / fp8) land as separate manifest dtypes
when we need them; for now f32 only.
"""

from std.python import Python

from src.tensor import F32, FloatStorage, _allocate_zeros
from src.model.memory_array import MemoryArrayBase


struct WeightManifestEntry(Copyable, Movable):
    var tensor_name: String
    var dtype: String
    var shape: List[Int]
    var filename: String

    def __init__(
        out self,
        var tensor_name: String,
        var dtype: String,
        var shape: List[Int],
        var filename: String,
    ):
        self.tensor_name = tensor_name^
        self.dtype = dtype^
        self.shape = shape^
        self.filename = filename^

    def __init__(out self, *, copy: Self):
        self.tensor_name = String(copy.tensor_name)
        self.dtype = String(copy.dtype)
        self.shape = copy.shape.copy()
        self.filename = String(copy.filename)

    def __init__(out self, *, deinit move: Self):
        self.tensor_name = move.tensor_name^
        self.dtype = move.dtype^
        self.shape = move.shape^
        self.filename = move.filename^

    def element_count(self) -> Int:
        var total = 1
        for dimension_index in range(len(self.shape)):
            total *= self.shape[dimension_index]
        return total


def _parse_shape(shape_text: String) raises -> List[Int]:
    var dimensions = List[Int]()
    var parts = shape_text.split(String(","))
    for part_index in range(len(parts)):
        var part = String(parts[part_index])
        if len(part.as_bytes()) == 0:
            continue
        dimensions.append(atol(part))
    return dimensions^


def _line_is_comment_or_empty(line: String) -> Bool:
    var bytes = line.as_bytes()
    if len(bytes) == 0:
        return True
    return bytes[0] == UInt8(ord("#"))


def load_manifest(manifest_path: String) raises -> List[WeightManifestEntry]:
    var entries = List[WeightManifestEntry]()
    with open(manifest_path, "r") as file_handle:
        var content = file_handle.read()
        var lines = content.split(String("\n"))
        for line_index in range(len(lines)):
            var line = String(lines[line_index])
            if _line_is_comment_or_empty(line):
                continue
            var parts = line.split(String("\t"))
            if len(parts) != 4:
                continue
            entries.append(WeightManifestEntry(
                String(parts[0]),
                String(parts[1]),
                _parse_shape(String(parts[2])),
                String(parts[3]),
            ))
    return entries^


def load_float32_blob_into_storage(
    file_path: String,
    expected_element_count: Int,
    mut storage: FloatStorage,
) raises:
    var python_builtins = Python.import_module("builtins")
    var numpy = Python.import_module("numpy")

    var file_handle = python_builtins.open(file_path, "rb")
    var raw_bytes = file_handle.read()
    file_handle.close()

    var float_array = numpy.frombuffer(raw_bytes, dtype=numpy.float32)
    var actual_count = Int(py=float_array.shape[0])
    if actual_count != expected_element_count:
        raise Error("load_float32_blob_into_storage: element count mismatch")

    for index in range(expected_element_count):
        storage[index] = Float32(Float64(py=float_array[index]))


def allocate_and_load_float32_blob(
    file_path: String,
    expected_element_count: Int,
) raises -> FloatStorage:
    var storage = _allocate_zeros(expected_element_count)
    load_float32_blob_into_storage(file_path, expected_element_count, storage)
    return storage^


def find_entry_by_name(
    entries: List[WeightManifestEntry],
    tensor_name: String,
) raises -> WeightManifestEntry:
    for entry_index in range(len(entries)):
        if entries[entry_index].tensor_name == tensor_name:
            return entries[entry_index].copy()
    raise Error("find_entry_by_name: tensor not present in manifest")


def _load_into_storage_by_name(
    entries: List[WeightManifestEntry],
    directory_path: String,
    tensor_name: String,
    mut storage: FloatStorage,
    expected_element_count: Int,
) raises:
    var entry = find_entry_by_name(entries, tensor_name)
    if entry.element_count() != expected_element_count:
        raise Error("_load_into_storage_by_name: element count mismatch")
    var file_path = directory_path + String("/") + entry.filename
    load_float32_blob_into_storage(file_path, expected_element_count, storage)


def apply_trained_weights_to_base(
    mut base: MemoryArrayBase,
    directory_path: String,
) raises:
    """Load raw Float32 blobs into a freshly-constructed `MemoryArrayBase`.

    Maps PyTorch `BaseHIRPA` tensor names to the corresponding FloatStorage
    fields inside `MemoryArrayBase`. Names are the ones emitted by
    `src/torch_hirpa/checkpoint.py` and passed through
    `scripts/convert_safetensors_to_raw.py`.
    """
    var manifest_path = directory_path + String("/manifest.tsv")
    var entries = load_manifest(manifest_path)

    var d = base.d
    var N = base.N
    var two_d = 2 * d

    _load_into_storage_by_name(
        entries, directory_path, String("model.w_in_per_slot"),
        base._W_in_storage, N * two_d * two_d,
    )
    _load_into_storage_by_name(
        entries, directory_path, String("model.w_out_per_slot"),
        base._W_out_storage, N * two_d * d,
    )
    _load_into_storage_by_name(
        entries, directory_path, String("model.w_gate_per_slot"),
        base._w_gate_storage, N * two_d,
    )
    _load_into_storage_by_name(
        entries, directory_path, String("model.gate_bias_raw"),
        base._gate_bias_storage, N,
    )
    _load_into_storage_by_name(
        entries, directory_path, String("model.read_bias_raw"),
        base._read_bias_storage, N,
    )
    _load_into_storage_by_name(
        entries, directory_path, String("model.w_q"),
        base._W_q_storage, d * d,
    )
    _load_into_storage_by_name(
        entries, directory_path, String("model.w_k"),
        base._W_k_storage, d * d,
    )
    _load_into_storage_by_name(
        entries, directory_path, String("model.w_v"),
        base._W_v_storage, d * d,
    )
    _load_into_storage_by_name(
        entries, directory_path, String("model.w_halt"),
        base._halt_weight_storage, d,
    )
