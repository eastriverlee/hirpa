"""Shared tensor scaffolding for HIRPA.

Foundation-level Mojo 1.3 tensor primitives built on `TileTensor` and
RAII-backed `FloatStorage`. Nothing here is HIRPA-specific.
"""

from std.math import exp, log, sqrt
from std.memory import Pointer
from std.random import random_float64

from layout import TileTensor, row_major
from linalg.matmul import matmul as _linalg_matmul


comptime F32 = DType.float32

comptime Layout1D = type_of(row_major(0))
comptime Layout2D = type_of(row_major(0, 0))
comptime Layout3D = type_of(row_major(0, 0, 0))
comptime Layout4D = type_of(row_major(0, 0, 0, 0))

comptime FloatPtr = Pointer[Scalar[F32], MutAnyOrigin]
comptime Float1D = TileTensor[F32, Layout1D, MutAnyOrigin]
comptime Float2D = TileTensor[F32, Layout2D, MutAnyOrigin]
comptime Float3D = TileTensor[F32, Layout3D, MutAnyOrigin]
comptime Float4D = TileTensor[F32, Layout4D, MutAnyOrigin]


struct FloatStorage(Movable, Copyable):
    var _data: List[Scalar[F32]]

    def __init__(out self, count: Int):
        self._data = List[Scalar[F32]](length=count, fill=Float32(0.0))

    def __init__(out self, *, copy: Self):
        self._data = copy._data.copy()

    def __init__(out self, *, deinit move: Self):
        self._data = move._data^

    def _ptr(self, offset: Int = 0) -> FloatPtr:
        var base = self._data.unsafe_ptr().unsafe_offset(offset)
        return rebind[FloatPtr](base)

    def __getitem__(self, index: Int) -> Scalar[F32]:
        return self._data[index]

    def __setitem__(mut self, index: Int, value: Scalar[F32]):
        self._data[index] = value

    def free(mut self):
        self._data.clear()


def _as_1d(storage: FloatStorage, length: Int) -> Float1D:
    return Float1D(storage._ptr(), row_major(length))


def _as_2d(storage: FloatStorage, rows: Int, cols: Int) -> Float2D:
    return Float2D(storage._ptr(), row_major(rows, cols))


def _as_2d_at(storage: FloatStorage, offset: Int, rows: Int, cols: Int) -> Float2D:
    return Float2D(storage._ptr(offset), row_major(rows, cols))


def _as_3d(storage: FloatStorage, depth: Int, rows: Int, cols: Int) -> Float3D:
    return Float3D(storage._ptr(), row_major(depth, rows, cols))


def _as_4d(
    storage: FloatStorage, a: Int, b: Int, c: Int, d: Int,
) -> Float4D:
    return Float4D(storage._ptr(), row_major(a, b, c, d))


def _offset_1d(storage: FloatStorage, index: Int, length: Int) -> Float1D:
    return Float1D(storage._ptr(index * length), row_major(length))


def _offset_2d(
    storage: FloatStorage, index: Int, rows: Int, cols: Int
) -> Float2D:
    return Float2D(storage._ptr(index * rows * cols), row_major(rows, cols))


def _allocate_zeros(count: Int) -> FloatStorage:
    return FloatStorage(count)


def _allocate_normal(count: Int, scale: Float32) -> FloatStorage:
    var storage = FloatStorage(count)
    for index in range(count):
        var uniform = Float32(random_float64(0.0, 1.0))
        var centered = uniform * Float32(2.0) - Float32(1.0)
        storage[index] = centered * scale
    return storage^


def _allocate_filled(count: Int, value: Float32) -> FloatStorage:
    var storage = FloatStorage(count)
    for index in range(count):
        storage[index] = value
    return storage^


def _softplus(x: Float32) -> Float32:
    if x > Float32(20.0):
        return x
    return log(Float32(1.0) + exp(x))


def _cumulative_softplus(output: Float1D, source: Float1D, count: Int):
    var running: Float32 = 0.0
    for index in range(count):
        running = running + _softplus(rebind[Scalar[F32]](source[index]))
        output[index] = rebind[output.ElementType](running)


def _sigmoid(x: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + exp(-x))


def _matmul(output: Float2D, left: Float2D, right: Float2D) raises:
    _linalg_matmul(output, left, right)


def _matvec(
    output: Float1D, matrix: Float2D, vector: Float1D, rows: Int, cols: Int,
):
    for row in range(rows):
        var accumulator: Float32 = 0.0
        for col in range(cols):
            var weight = rebind[Scalar[F32]](matrix[row, col])
            var item = rebind[Scalar[F32]](vector[col])
            accumulator = accumulator + weight * item
        output[row] = rebind[output.ElementType](accumulator)


def _silu_inplace(tensor: Float2D, rows: Int, cols: Int):
    for row in range(rows):
        for col in range(cols):
            var x = rebind[Scalar[F32]](tensor[row, col])
            tensor[row, col] = rebind[tensor.ElementType](x / (Float32(1.0) + exp(-x)))


def _rmsnorm_rows(
    output: Float2D,
    source: Float2D,
    scale: Float1D,
    batch: Int,
    width: Int,
):
    for b in range(batch):
        var sum_of_squares: Float32 = 0.0
        for k in range(width):
            var x = rebind[Scalar[F32]](source[b, k])
            sum_of_squares = sum_of_squares + x * x
        var rms = sqrt(sum_of_squares / Float32(width) + Float32(1e-6))
        var inverse_rms = Float32(1.0) / rms
        for k in range(width):
            var value = rebind[Scalar[F32]](source[b, k])
            var weight = rebind[Scalar[F32]](scale[k])
            output[b, k] = rebind[output.ElementType](value * inverse_rms * weight)


def _rmsnorm_slot_rows(
    output: Float3D,
    source: Float3D,
    scale: Float1D,
    batch: Int,
    slot_count: Int,
    width: Int,
):
    for b in range(batch):
        for slot_index in range(slot_count):
            var sum_of_squares: Float32 = 0.0
            for k in range(width):
                var x = rebind[Scalar[F32]](source[b, slot_index, k])
                sum_of_squares = sum_of_squares + x * x
            var rms = sqrt(sum_of_squares / Float32(width) + Float32(1e-6))
            var inverse_rms = Float32(1.0) / rms
            for k in range(width):
                var value = rebind[Scalar[F32]](source[b, slot_index, k])
                var weight = rebind[Scalar[F32]](scale[k])
                output[b, slot_index, k] = rebind[output.ElementType](
                    value * inverse_rms * weight
                )


def _softmax_rows(output: Float2D, source: Float2D, batch: Int, length: Int):
    for b in range(batch):
        var row_max = rebind[Scalar[F32]](source[b, 0])
        for index in range(1, length):
            var value = rebind[Scalar[F32]](source[b, index])
            if value > row_max:
                row_max = value
        var total: Float32 = 0.0
        for index in range(length):
            var shifted = exp(rebind[Scalar[F32]](source[b, index]) - row_max)
            output[b, index] = rebind[output.ElementType](shifted)
            total = total + shifted
        var inverse_total = Float32(1.0) / total
        for index in range(length):
            var current = rebind[Scalar[F32]](output[b, index])
            output[b, index] = rebind[output.ElementType](current * inverse_total)


def _extract_slot(
    destination: Float2D, source: Float3D, slot_index: Int,
    batch: Int, width: Int,
):
    for b in range(batch):
        for k in range(width):
            destination[b, k] = rebind[destination.ElementType](source[b, slot_index, k])


def _place_slot(
    destination: Float3D, source: Float2D, slot_index: Int,
    batch: Int, width: Int,
):
    for b in range(batch):
        for k in range(width):
            destination[b, slot_index, k] = rebind[destination.ElementType](source[b, k])
