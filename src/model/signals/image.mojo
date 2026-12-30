"""Image modality plugin (architecture §5.4, built-in V1 conv-patch encoder).

Implements `ImageSignal` (raw RGBA pixel bytes + dimensions) and a pure-Mojo
`ImageEncoder` that groups `patch_size x patch_size` RGBA neighborhoods into
visual tokens, projects them into `d`, and adds 2D sinusoidal coordinates.
"""

from std.math import cos, exp, pi, sin

from src.tensor import F32, Float2D, FloatStorage
from src.model.contracts import KindData, NoSubject, Signal


comptime DefaultPatchSize = 16


struct ImageSignal(Signal):
    var _kind: Int
    var _subject_id: Int
    var _width: Int
    var _height: Int
    var _pixels: FloatStorage

    def __init__(
        out self,
        kind: Int,
        subject_id: Int,
        width: Int,
        height: Int,
        var pixels: FloatStorage,
    ):
        self._kind = kind
        self._subject_id = subject_id
        self._width = width
        self._height = height
        self._pixels = pixels^

    def __init__(out self, *, copy: Self):
        self._kind = copy._kind
        self._subject_id = copy._subject_id
        self._width = copy._width
        self._height = copy._height
        self._pixels = copy._pixels

    def kind(self) -> Int:
        return self._kind

    def subject_id(self) -> Int:
        return self._subject_id

    def width(self) -> Int:
        return self._width

    def height(self) -> Int:
        return self._height

    def pixels(self) -> FloatStorage:
        return self._pixels


def _grid_extent(length: Int, patch_size: Int) -> Int:
    if length <= 0:
        return 0
    return (length + patch_size - 1) // patch_size


def _position_2d_component(
    row_fraction: Float32, col_fraction: Float32, feature_index: Int, d: Int
) -> Float32:
    var half = d // 2
    if half <= 0:
        return Float32(0.0)
    var is_col = feature_index >= half
    var local_index = feature_index - half if is_col else feature_index
    var pair_index = local_index // 2
    var frequency = Float32(1.0) / exp(
        Float32(pair_index) * Float32(9.2103404) / Float32(max(1, half // 2))
    )
    var coordinate = col_fraction if is_col else row_fraction
    var angle = coordinate * Float32(2.0 * pi) * frequency
    return sin(angle) if (local_index % 2 == 0) else cos(angle)


struct ImageEncoder(Copyable, Movable):
    var d: Int
    var patch_size: Int
    var patch_channels: Int
    var _weights: List[Float32]

    def __init__(out self, d: Int = 64, patch_size: Int = DefaultPatchSize):
        self.d = d
        self.patch_size = patch_size
        self.patch_channels = 4
        var total = self.patch_channels * d
        self._weights = List[Float32](length=total, fill=Float32(0.0))
        var scale = Float32(0.25)
        for channel in range(self.patch_channels):
            for dim in range(d):
                var phase = Float32((channel * 31 + dim * 17) % 97) / Float32(97.0)
                self._weights[channel * d + dim] = (phase - Float32(0.5)) * scale

    def __init__(out self, *, copy: Self):
        self.d = copy.d
        self.patch_size = copy.patch_size
        self.patch_channels = copy.patch_channels
        self._weights = copy._weights.copy()

    def token_count(self, width: Int, height: Int) -> Int:
        var rows = _grid_extent(height, self.patch_size)
        var cols = _grid_extent(width, self.patch_size)
        return 1 + rows * cols

    def encode(
        self,
        width: Int,
        height: Int,
        pixels: FloatStorage,
        mut output_storage: FloatStorage,
    ) raises:
        if width <= 0 or height <= 0:
            raise Error("ImageEncoder: width and height must be positive")
        var rows = _grid_extent(height, self.patch_size)
        var cols = _grid_extent(width, self.patch_size)
        var width_norm = Float32(width) / Float32(1024.0)
        var height_norm = Float32(height) / Float32(1024.0)
        for dim in range(self.d):
            var meta_value = width_norm if (dim % 2 == 0) else height_norm
            output_storage[dim] = meta_value

        var token_index = 1
        for grid_row in range(rows):
            var y_start = grid_row * self.patch_size
            var y_end = min(height, y_start + self.patch_size)
            var row_fraction = (Float32(grid_row) + Float32(0.5)) / Float32(rows)
            for grid_col in range(cols):
                var x_start = grid_col * self.patch_size
                var x_end = min(width, x_start + self.patch_size)
                var col_fraction = (Float32(grid_col) + Float32(0.5)) / Float32(cols)

                var mean_r: Float32 = 0.0
                var mean_g: Float32 = 0.0
                var mean_b: Float32 = 0.0
                var mean_a: Float32 = 0.0
                var pixel_count = 0
                for y in range(y_start, y_end):
                    for x in range(x_start, x_end):
                        var base = (y * width + x) * 4
                        mean_r += pixels[base + 0]
                        mean_g += pixels[base + 1]
                        mean_b += pixels[base + 2]
                        mean_a += pixels[base + 3]
                        pixel_count += 1
                var inv = Float32(1.0) / Float32(max(1, pixel_count))
                mean_r *= inv
                mean_g *= inv
                mean_b *= inv
                mean_a *= inv

                var out_offset = token_index * self.d
                for dim in range(self.d):
                    var projected = (
                        mean_r * self._weights[0 * self.d + dim]
                        + mean_g * self._weights[1 * self.d + dim]
                        + mean_b * self._weights[2 * self.d + dim]
                        + mean_a * self._weights[3 * self.d + dim]
                    )
                    output_storage[out_offset + dim] = projected + _position_2d_component(
                        row_fraction, col_fraction, dim, self.d
                    )
                token_index += 1
