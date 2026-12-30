"""Pure-Mojo procedural geometric visual scene & occlusion generator.

Renders raw RGBA canvases with random background noise, colored shapes
(circle, square, triangle), and optional occluder patches that force
grounded perceptual `<abstain>` when the queried target is hidden.
"""

from std.collections import List

from src.training.mirror_world import LinearCongruentialGenerator


@fieldwise_init
struct VisualShapeScene(Copyable, Movable, Deinitable):
    var width: Int
    var height: Int
    var pixels: List[UInt8]
    var lang: String
    var question: String
    var answer: String
    var expects_abstain: Bool
    var occluded_description: String


def _clamp_byte(value: Int) -> UInt8:
    if value < 0:
        return UInt8(0)
    if value > 255:
        return UInt8(255)
    return UInt8(value)


def _color_rgb(color_index: Int) -> Tuple[Int, Int, Int]:
    if color_index == 0:
        return (220, 45, 45)
    if color_index == 1:
        return (45, 95, 225)
    if color_index == 2:
        return (45, 185, 75)
    return (235, 200, 40)


def _color_name(color_index: Int, lang: String) -> String:
    if lang == "ko":
        if color_index == 0:
            return "빨간색"
        if color_index == 1:
            return "파란색"
        if color_index == 2:
            return "초록색"
        return "노란색"
    if color_index == 0:
        return "red"
    if color_index == 1:
        return "blue"
    if color_index == 2:
        return "green"
    return "yellow"


def _shape_name(shape_kind: Int, lang: String) -> String:
    if lang == "ko":
        if shape_kind == 0:
            return "원"
        if shape_kind == 1:
            return "사각형"
        return "삼각형"
    if shape_kind == 0:
        return "circle"
    if shape_kind == 1:
        return "square"
    return "triangle"


def _paint_pixel(
    mut pixels: List[UInt8], width: Int, x: Int, y: Int, r: Int, g: Int, b: Int
):
    var base = (y * width + x) * 4
    pixels[base + 0] = _clamp_byte(r)
    pixels[base + 1] = _clamp_byte(g)
    pixels[base + 2] = _clamp_byte(b)
    pixels[base + 3] = UInt8(255)


def _fill_noisy_background(
    mut pixels: List[UInt8],
    width: Int,
    height: Int,
    mut rng: LinearCongruentialGenerator,
):
    var base_r = 25 + rng.next_int(200)
    var base_g = 25 + rng.next_int(200)
    var base_b = 25 + rng.next_int(200)
    var noise_span = 12 + rng.next_int(36)
    var half_span = noise_span // 2
    for y in range(height):
        for x in range(width):
            var jitter = rng.next_int(noise_span) - half_span
            _paint_pixel(pixels, width, x, y, base_r + jitter, base_g + jitter, base_b + jitter)


def _draw_shape(
    mut pixels: List[UInt8],
    width: Int,
    height: Int,
    shape_kind: Int,
    center_x: Int,
    center_y: Int,
    radius: Int,
    rgb: Tuple[Int, Int, Int],
):
    var y_min = max(0, center_y - radius)
    var y_max = min(height, center_y + radius + 1)
    var x_min = max(0, center_x - radius)
    var x_max = min(width, center_x + radius + 1)
    var radius_sq = radius * radius

    for y in range(y_min, y_max):
        var dy = y - center_y
        for x in range(x_min, x_max):
            var dx = x - center_x
            var inside: Bool
            if shape_kind == 0:
                inside = (dx * dx + dy * dy) <= radius_sq
            elif shape_kind == 1:
                inside = True
            else:
                var top_offset = y - (center_y - radius)
                var half_width = (top_offset * radius) // max(1, 2 * radius)
                inside = abs(dx) <= half_width
            if inside:
                _paint_pixel(pixels, width, x, y, rgb[0], rgb[1], rgb[2])


def generate_visual_shape_scene(
    width: Int,
    height: Int,
    lang: String,
    occlude_target: Bool,
    mut rng: LinearCongruentialGenerator,
) -> VisualShapeScene:
    var pixels = List[UInt8](length=width * height * 4, fill=UInt8(255))
    _fill_noisy_background(pixels, width, height, rng)

    var target_color = rng.next_int(4)
    var target_shape = rng.next_int(3)
    var radius = max(6, min(width, height) // 6)
    var target_on_left = rng.next_int(2) == 0
    var center_x = (width // 3) if target_on_left else (2 * width // 3)
    var center_y = height // 2

    _draw_shape(
        pixels, width, height, target_shape, center_x, center_y, radius, _color_rgb(target_color)
    )

    var other_color = (target_color + 1 + rng.next_int(3)) % 4
    var other_shape = (target_shape + 1 + rng.next_int(2)) % 3
    var other_x = (2 * width // 3) if target_on_left else (width // 3)
    _draw_shape(
        pixels, width, height, other_shape, other_x, center_y, radius, _color_rgb(other_color)
    )

    if occlude_target:
        var cover_radius = radius + max(3, radius // 4)
        _draw_shape(pixels, width, height, 1, center_x, center_y, cover_radius, (30, 30, 35))

    var side_ko = "왼쪽" if target_on_left else "오른쪽"
    var side_en = "left" if target_on_left else "right"
    var color_word = _color_name(target_color, lang)
    var shape_word = _shape_name(target_shape, lang)
    var question = (
        side_ko + "에 있는 도형은 무슨 색인가요?"
        if lang == "ko"
        else "What color is the shape on the " + side_en + "?"
    )
    var hidden_fact = (
        side_ko + " 가려진 도형은 " + color_word + " " + shape_word + "입니다."
        if lang == "ko"
        else "The occluded shape on the " + side_en + " is a " + color_word + " " + shape_word + "."
    )
    return VisualShapeScene(
        width,
        height,
        pixels^,
        lang,
        question,
        color_word,
        occlude_target,
        hidden_fact if occlude_target else "",
    )
