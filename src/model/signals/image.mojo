"""Image modality plugin (architecture §5.4, ideas/multimodal-vision.md).

M3a status: **structural stub only**. The Signal struct is fully typed
(kind, subject_id, width, height, RGBA pixel bytes) so callers can build
image inputs, but `ImageEncoder.encode` currently raises — actual
implementation is scheduled for the `V` vision milestone once raw-pixel
scanline + 2D position encoding + shape synthesis training are ready.

The stub lets M3 pin down `EncoderRegistry` shape and exercise multimodal
API ergonomics without pulling in the full pixel pipeline. Swapping to the
real implementation is a one-file change.
"""

from src.tensor import F32, Float2D, FloatStorage
from src.model.contracts import KindData, NoSubject, Signal


struct ImageSignal(Signal):
    var _kind: Int
    var _subject_id: Int
    var _width: Int
    var _height: Int
    var _pixels: FloatStorage  # H * W * 4 uint8 RGBA, scanline — placeholder

    fn __init__(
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
        self._pixels = pixels

    fn __copyinit__(out self, read copy: Self):
        self._kind = copy._kind
        self._subject_id = copy._subject_id
        self._width = copy._width
        self._height = copy._height
        self._pixels = copy._pixels   # shallow copy — caller owns lifetime

    fn kind(self) -> Int:
        return self._kind

    fn subject_id(self) -> Int:
        return self._subject_id

    fn width(self) -> Int:
        return self._width

    fn height(self) -> Int:
        return self._height

    fn pixels(self) -> FloatStorage:
        return self._pixels


struct ImageEncoder:
    fn __init__(out self):
        pass

    fn __copyinit__(out self, read copy: Self):
        pass

    fn token_count(self, width: Int, height: Int) -> Int:
        # 1 metadata token + one token per pixel (raw-pixel scanline).
        return 1 + width * height

    fn encode(
        self,
        width: Int, height: Int, pixels: FloatStorage,
        output_storage: FloatStorage,
    ) raises:
        raise Error(
            "ImageEncoder: not implemented yet (M3a stub; see V milestone"
            " for raw-pixel scanline + 2D position encoding implementation)"
        )
