"""Shared tensor scaffolding for HIRPA.

Foundation-level Mojo tensor primitives. Any numerical code in this project
(model, training, data pipeline) imports from here. Nothing here is
HIRPA-specific — it is a generic `LayoutTensor`-based toolkit.
"""

from std.algorithm.functional import IndexList
from std.math import exp, log, sqrt
from std.memory import alloc
from std.random import random_float64

from layout import Layout, LayoutTensor, UNKNOWN_VALUE
from layout.runtime_layout import RuntimeLayout
from linalg.matmul import matmul as _linalg_matmul


comptime F32 = DType.float32

comptime Layout1D = Layout.row_major(UNKNOWN_VALUE)
comptime Layout2D = Layout.row_major(UNKNOWN_VALUE, UNKNOWN_VALUE)
comptime Layout3D = Layout.row_major(UNKNOWN_VALUE, UNKNOWN_VALUE, UNKNOWN_VALUE)
comptime Layout4D = Layout.row_major(
    UNKNOWN_VALUE, UNKNOWN_VALUE, UNKNOWN_VALUE, UNKNOWN_VALUE
)

comptime Runtime1D = RuntimeLayout[Layout1D]
comptime Runtime2D = RuntimeLayout[Layout2D]
comptime Runtime3D = RuntimeLayout[Layout3D]
comptime Runtime4D = RuntimeLayout[Layout4D]

comptime Float1D = LayoutTensor[F32, Layout1D, MutExternalOrigin]
comptime Float2D = LayoutTensor[F32, Layout2D, MutExternalOrigin]
comptime Float3D = LayoutTensor[F32, Layout3D, MutExternalOrigin]
comptime Float4D = LayoutTensor[F32, Layout4D, MutExternalOrigin]
comptime FloatStorage = UnsafePointer[Scalar[F32], MutExternalOrigin]


fn _as_1d(storage: FloatStorage, length: Int) -> Float1D:
    return Float1D(storage, Runtime1D.row_major(IndexList[1](length)))


fn _as_2d(storage: FloatStorage, rows: Int, cols: Int) -> Float2D:
    return Float2D(storage, Runtime2D.row_major(IndexList[2](rows, cols)))


fn _as_3d(storage: FloatStorage, depth: Int, rows: Int, cols: Int) -> Float3D:
    return Float3D(storage, Runtime3D.row_major(IndexList[3](depth, rows, cols)))


fn _as_4d(
    storage: FloatStorage, a: Int, b: Int, c: Int, d: Int,
) -> Float4D:
    return Float4D(storage, Runtime4D.row_major(IndexList[4](a, b, c, d)))


fn _offset_1d(storage: FloatStorage, index: Int, length: Int) -> Float1D:
    return _as_1d(storage + index * length, length)


fn _offset_2d(
    storage: FloatStorage, index: Int, rows: Int, cols: Int
) -> Float2D:
    return _as_2d(storage + index * rows * cols, rows, cols)


fn _allocate_zeros(count: Int) -> FloatStorage:
    var storage = alloc[Scalar[F32]](count)
    for index in range(count):
        storage[index] = Float32(0.0)
    return storage


fn _allocate_normal(count: Int, scale: Float32) -> FloatStorage:
    var storage = alloc[Scalar[F32]](count)
    for index in range(count):
        var uniform = Float32(random_float64(0.0, 1.0))
        var centered = uniform * Float32(2.0) - Float32(1.0)
        storage[index] = centered * scale
    return storage


fn _allocate_filled(count: Int, value: Float32) -> FloatStorage:
    var storage = alloc[Scalar[F32]](count)
    for index in range(count):
        storage[index] = value
    return storage


fn _softplus(x: Float32) -> Float32:
    if x > Float32(20.0):
        return x
    return log(Float32(1.0) + exp(x))


fn _cumulative_softplus(output: Float1D, source: Float1D, count: Int):
    var running: Float32 = 0.0
    for index in range(count):
        running = running + _softplus(source[index][0])
        output[index] = running


fn _sigmoid(x: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + exp(-x))


fn _matmul(output: Float2D, left: Float2D, right: Float2D) raises:
    _linalg_matmul[target="cpu", single_thread_blocking_override=True](
        output, left, right, None,
    )


fn _matvec(
    output: Float1D, matrix: Float2D, vector: Float1D, rows: Int, cols: Int,
):
    for row in range(rows):
        var accumulator: Float32 = 0.0
        for col in range(cols):
            accumulator = accumulator + matrix[row, col][0] * vector[col][0]
        output[row] = accumulator


fn _silu_inplace(tensor: Float2D, rows: Int, cols: Int):
    for row in range(rows):
        for col in range(cols):
            var x = tensor[row, col][0]
            tensor[row, col] = x / (Float32(1.0) + exp(-x))


fn _rmsnorm_rows(
    output: Float2D,
    source: Float2D,
    scale: Float1D,
    batch: Int,
    width: Int,
):
    """Per-row RMSNorm with learnable per-dim scale.

    Matches `src/torch_hirpa/model.py::_rmsnorm`:
      rms = sqrt(mean(x²) + 1e-6)
      output[b, k] = source[b, k] / rms * scale[k]
    """
    for b in range(batch):
        var sum_of_squares: Float32 = 0.0
        for k in range(width):
            var x = source[b, k][0]
            sum_of_squares = sum_of_squares + x * x
        var rms = sqrt(sum_of_squares / Float32(width) + Float32(1e-6))
        var inverse_rms = Float32(1.0) / rms
        for k in range(width):
            output[b, k] = source[b, k][0] * inverse_rms * scale[k][0]


fn _rmsnorm_slot_rows(
    output: Float3D,
    source: Float3D,
    scale: Float1D,
    batch: Int,
    slot_count: Int,
    width: Int,
):
    """Per-slot RMSNorm across a [batch, slot_count, width] tensor.

    Applied to slot state before Q/K/V projections in the fractal
    HIRPA forward so each slot's readout carries bounded magnitude
    regardless of how large its storage vector has grown."""
    for b in range(batch):
        for slot_index in range(slot_count):
            var sum_of_squares: Float32 = 0.0
            for k in range(width):
                var x = source[b, slot_index, k][0]
                sum_of_squares = sum_of_squares + x * x
            var rms = sqrt(sum_of_squares / Float32(width) + Float32(1e-6))
            var inverse_rms = Float32(1.0) / rms
            for k in range(width):
                output[b, slot_index, k] = (
                    source[b, slot_index, k][0] * inverse_rms * scale[k][0]
                )


fn _softmax_rows(output: Float2D, source: Float2D, batch: Int, length: Int):
    for b in range(batch):
        var row_max = source[b, 0][0]
        for index in range(1, length):
            var value = source[b, index][0]
            if value > row_max:
                row_max = value
        var total: Float32 = 0.0
        for index in range(length):
            var shifted = exp(source[b, index][0] - row_max)
            output[b, index] = shifted
            total = total + shifted
        var inverse_total = Float32(1.0) / total
        for index in range(length):
            output[b, index] = output[b, index][0] * inverse_total


fn _extract_slot(
    destination: Float2D, source: Float3D, slot_index: Int,
    batch: Int, width: Int,
):
    for b in range(batch):
        for k in range(width):
            destination[b, k] = source[b, slot_index, k]


fn _place_slot(
    destination: Float3D, source: Float2D, slot_index: Int,
    batch: Int, width: Int,
):
    for b in range(batch):
        for k in range(width):
            destination[b, slot_index, k] = source[b, k]
