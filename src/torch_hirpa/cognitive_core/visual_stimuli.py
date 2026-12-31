"""Simple random multi-sensory visual stimulus generator (zero external ViT).

Produces rich procedural and photo-augmented RGBA stimuli (`[4, H, W]`):
  1. Multi-font visual text reading (KO + EN) with random rotation, shear/perspective
     warp, contrast plates, Gaussian/speckle noise, procedural textures/scenes, or
     augmented real photo backgrounds (flip, crop, perspective warp, color jitter),
     plus occlusion forcing perceptual `<abstain>`.
  2. Procedural spatial reasoning scenes (color, counting, largest shape, relative
     left/right/above/below position, occlusion `<abstain>`) over varied backgrounds.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

KOREAN_FONT_HINTS = (
    "AppleSDGothic",
    "MaruBuri",
    "Nanum",
    "NotoSansCJK",
    "NotoSerifCJK",
    "NotoSansKR",
    "D2Coding",
    "UnDotum",
    "Malgun",
    "Arial Unicode",
)

LATIN_FONT_HINTS = (
    "Helvetica",
    "Arial",
    "DejaVu",
    "Liberation",
    "NotoSans",
    "NotoSerif",
    "Times",
    "Georgia",
    "Courier",
    "Menlo",
    "FiraCode",
    "JetBrainsMono",
    "GochiHand",
    "Cascadia",
)

FONT_SEARCH_DIRS = (
    "/System/Library/Fonts",
    "/Library/Fonts",
    "/usr/share/fonts",
    "/usr/local/share/fonts",
)

KO_VISUAL_PHRASES = (
    "파란 우산",
    "빨간 컵",
    "따뜻한 커피",
    "창가 의자",
    "열린 창문",
    "조용한 아침",
    "비 오는 날",
    "오른쪽 서랍",
    "긴급 예외",
    "독립 검증",
    "먼저 확인",
    "근거 필요",
    "파란 노트",
    "노란 열쇠",
    "초록 가방",
    "작은 달팽이",
    "선반 위 컵",
    "오늘 점심",
    "맑은 하늘",
    "출입 금지",
    "비상구",
    "잠시 휴식",
    "전제 확인",
    "반례 탐색",
)

EN_VISUAL_PHRASES = (
    "blue umbrella",
    "red cup",
    "warm coffee",
    "open window",
    "quiet morning",
    "rainy day",
    "right drawer",
    "check premise",
    "urgent exception",
    "green notebook",
    "yellow key",
    "small snail",
    "clear sky",
    "do not guess",
    "verify first",
    "exit ahead",
    "coffee shop",
    "wooden table",
    "glass lamp",
    "paper note",
    "counterexample",
    "hidden rule",
)

SHAPE_COLORS = (
    ("빨간색", "red", (220, 48, 48)),
    ("파란색", "blue", (48, 102, 224)),
    ("초록색", "green", (46, 178, 76)),
    ("노란색", "yellow", (232, 198, 44)),
)


OCCLUSION_REASON_TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "dark_box": {
        "ko": (
            "어두운 상자가 가리고 있어서 내용을 읽을 수 없어요.",
            "가려진 영역 때문에 글자나 대상을 확인할 수 없어요.",
            "대상 부분이 불투명하게 덮여 있어서 단정하기 어려워요.",
        ),
        "en": (
            "A dark box covers the target area, so I cannot see what is there.",
            "The relevant region is blocked out and cannot be read.",
            "An opaque cover hides the answer, so I cannot confirm it.",
        ),
    },
    "heavy_blur": {
        "ko": (
            "화면이 너무 흐릿해서 세부 내용을 알아볼 수 없어요.",
            "초점이 심하게 번져 있어서 글자나 형태를 판독하기 어려워요.",
            "이미지가 과하게 흐려져서 정확한 내용을 확인할 수 없어요.",
        ),
        "en": (
            "The image is too blurry to make out the details clearly.",
            "Heavy blur obscures the text or shapes, so I cannot tell.",
            "Everything is out of focus, making it impossible to read reliably.",
        ),
    },
    "blank_frame": {
        "ko": (
            "화면이 비어 있어서 확인할 대상이 보이지 않아요.",
            "이미지에 읽을 만한 글자나 물체가 나타나지 않아요.",
            "빈 화면만 보여서 무엇이 있는지 알 수 없어요.",
        ),
        "en": (
            "The frame is blank, so there is nothing visible to identify.",
            "No readable text or object appears in this empty image.",
            "I only see an empty surface and cannot answer from it.",
        ),
    },
}


@dataclass
class VisualStimulus:
    kind: str
    lang: str
    image_pil: Image.Image
    image_tensor: torch.Tensor
    prompt_prefix: str
    prompt_suffix: str
    target_text: str
    expects_abstain: bool
    hidden_fact: str
    occluded_image_tensor: torch.Tensor | None = None
    occluded_reason_text: str = ""
    occlusion_type: str = "none"


def build_occluded_twin(
    image_pil: Image.Image,
    occlusion_box: tuple[int, int, int, int],
    rng: random.Random,
    language: str,
    forced_type: str | None = None,
) -> tuple[Image.Image, torch.Tensor, str, str]:
    chosen_language = "ko" if language == "ko" else "en"
    if forced_type is not None:
        occlusion_type = forced_type
    else:
        roll = rng.random()
        if roll < 0.55:
            occlusion_type = "dark_box"
        elif roll < 0.85:
            occlusion_type = "heavy_blur"
        else:
            occlusion_type = "blank_frame"

    width, height = image_pil.size
    if occlusion_type == "dark_box":
        occluded = image_pil.copy()
        draw = ImageDraw.Draw(occluded)
        x0, y0, x1, y1 = occlusion_box
        cover = (rng.randint(15, 50), rng.randint(15, 50), rng.randint(15, 55))
        draw.rectangle(
            [max(0, x0), max(0, y0), min(width, x1), min(height, y1)],
            fill=cover,
        )
    elif occlusion_type == "heavy_blur":
        occluded = image_pil.filter(ImageFilter.GaussianBlur(radius=rng.uniform(9.5, 14.0)))
    else:
        shade = rng.randint(25, 225)
        np_rng = np.random.default_rng(rng.randrange(1 << 30))
        array = np.full((height, width, 3), shade, dtype=np.float32)
        array = np.clip(array + np_rng.normal(0.0, 4.0, size=array.shape), 0, 255)
        occluded = Image.fromarray(array.astype(np.uint8), mode="RGB")

    reason_text = rng.choice(OCCLUSION_REASON_TEMPLATES[occlusion_type][chosen_language])
    return occluded, pil_to_rgba_tensor(occluded), occlusion_type, reason_text


def _font_renders_distinct_glyphs(font: ImageFont.FreeTypeFont, sample_chars: tuple[str, str, str]) -> bool:
    masks: list[bytes] = []
    for char in sample_chars:
        mask = font.getmask(char)
        if mask.size[0] == 0 or mask.size[1] == 0:
            return False
        masks.append(bytes(mask))
    return len(set(masks)) == len(sample_chars)


class FontPool:
    def __init__(self, extra_dirs: list[Path] | None = None):
        all_files: list[str] = []
        search_dirs = [Path(directory) for directory in FONT_SEARCH_DIRS] + list(extra_dirs or [])
        for directory in search_dirs:
            if not directory.exists():
                continue
            for extension in ("*.ttf", "*.otf", "*.ttc"):
                all_files.extend(glob.glob(str(directory / "**" / extension), recursive=True))
        all_files = sorted(set(all_files))

        self.korean_fonts: list[str] = []
        self.latin_fonts: list[str] = []
        for path in all_files:
            lowered = path.lower()
            is_ko_hint = any(hint.lower() in lowered for hint in KOREAN_FONT_HINTS)
            is_latin_hint = any(hint.lower() in lowered for hint in LATIN_FONT_HINTS)
            if not (is_ko_hint or is_latin_hint):
                continue
            try:
                probe_font = ImageFont.truetype(path, size=20)
            except Exception:
                continue
            if is_ko_hint and _font_renders_distinct_glyphs(probe_font, ("가", "나", "한")):
                self.korean_fonts.append(path)
            if is_latin_hint and _font_renders_distinct_glyphs(probe_font, ("A", "g", "m")):
                self.latin_fonts.append(path)

    def sample(self, lang: str, size: int, rng: random.Random) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        pool = self.korean_fonts if (lang == "ko" and self.korean_fonts) else self.latin_fonts
        candidates = list(pool)
        rng.shuffle(candidates)
        for font_path in candidates[:8]:
            try:
                return ImageFont.truetype(font_path, size=size)
            except Exception:
                continue
        return ImageFont.load_default()


def pil_to_rgba_tensor(image: Image.Image) -> torch.Tensor:
    rgba = image.convert("RGBA")
    array = np.asarray(rgba, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _solve_perspective_coeffs(
    source_points: list[tuple[float, float]],
    target_points: list[tuple[float, float]],
) -> tuple[float, ...]:
    matrix: list[list[float]] = []
    rhs: list[float] = []
    for (sx, sy), (tx, ty) in zip(source_points, target_points):
        matrix.append([tx, ty, 1.0, 0.0, 0.0, 0.0, -sx * tx, -sx * ty])
        matrix.append([0.0, 0.0, 0.0, tx, ty, 1.0, -sy * tx, -sy * ty])
        rhs.extend([sx, sy])
    solved = np.linalg.solve(np.asarray(matrix, dtype=np.float64), np.asarray(rhs, dtype=np.float64))
    return tuple(float(v) for v in solved.tolist())


def augment_photo_image(
    image: Image.Image,
    width: int,
    height: int,
    rng: random.Random,
    allow_horizontal_flip: bool = True,
    allow_vertical_flip: bool = True,
) -> Image.Image:
    """Apply random crop, flip, perspective warp, color/contrast jitter, and noise."""
    photo = image.convert("RGB")
    src_w, src_h = photo.size
    if src_w >= 48 and src_h >= 48 and rng.random() < 0.75:
        crop_scale = rng.uniform(0.65, 1.0)
        crop_w = max(24, int(src_w * crop_scale))
        crop_h = max(24, int(src_h * crop_scale))
        left = rng.randint(0, max(0, src_w - crop_w))
        top = rng.randint(0, max(0, src_h - crop_h))
        photo = photo.crop((left, top, left + crop_w, top + crop_h))

    photo = photo.resize((width, height), Image.Resampling.BILINEAR)

    if allow_horizontal_flip and rng.random() < 0.5:
        photo = photo.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if allow_vertical_flip and rng.random() < 0.20:
        photo = photo.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    if rng.random() < 0.55:
        jitter_x = width * rng.uniform(0.04, 0.14)
        jitter_y = height * rng.uniform(0.04, 0.14)
        src = [(0.0, 0.0), (float(width), 0.0), (float(width), float(height)), (0.0, float(height))]
        dst = [
            (rng.uniform(0.0, jitter_x), rng.uniform(0.0, jitter_y)),
            (width - rng.uniform(0.0, jitter_x), rng.uniform(0.0, jitter_y)),
            (width - rng.uniform(0.0, jitter_x), height - rng.uniform(0.0, jitter_y)),
            (rng.uniform(0.0, jitter_x), height - rng.uniform(0.0, jitter_y)),
        ]
        coeffs = _solve_perspective_coeffs(src, dst)
        photo = photo.transform((width, height), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BILINEAR)

    photo = ImageEnhance.Brightness(photo).enhance(rng.uniform(0.75, 1.25))
    photo = ImageEnhance.Contrast(photo).enhance(rng.uniform(0.75, 1.35))
    photo = ImageEnhance.Color(photo).enhance(rng.uniform(0.65, 1.40))
    if rng.random() < 0.25:
        photo = photo.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.1)))
    return photo


def _draw_procedural_scene_backdrop(width: int, height: int, rng: random.Random) -> Image.Image:
    """Synthesize varied non-flat backdrops (stripes, grid, horizon/sky/buildings)."""
    style = rng.choice(("stripes", "checker", "horizon", "radial"))
    np_rng = np.random.default_rng(rng.randrange(1 << 30))

    if style == "stripes":
        c1 = np.array([rng.randint(25, 230) for _ in range(3)], dtype=np.uint8)
        c2 = np.array([rng.randint(25, 230) for _ in range(3)], dtype=np.uint8)
        period = rng.randint(8, 24)
        ys, xs = np.mgrid[0:height, 0:width]
        angle = rng.uniform(0.0, math.pi)
        coord = xs * math.cos(angle) + ys * math.sin(angle)
        mask = ((coord // period).astype(np.int32) % 2) == 0
        arr = np.where(mask[:, :, None], c1, c2)
        return Image.fromarray(arr.astype(np.uint8), mode="RGB")

    if style == "checker":
        c1 = np.array([rng.randint(30, 225) for _ in range(3)], dtype=np.uint8)
        c2 = np.array([rng.randint(30, 225) for _ in range(3)], dtype=np.uint8)
        cell = rng.randint(10, 24)
        ys, xs = np.mgrid[0:height, 0:width]
        mask = (((xs // cell) + (ys // cell)) % 2) == 0
        arr = np.where(mask[:, :, None], c1, c2)
        return Image.fromarray(arr.astype(np.uint8), mode="RGB")

    if style == "radial":
        c1 = np.array([rng.randint(25, 235) for _ in range(3)], dtype=np.float32)
        c2 = np.array([rng.randint(25, 235) for _ in range(3)], dtype=np.float32)
        ys, xs = np.mgrid[0:height, 0:width]
        cx = rng.uniform(0.2, 0.8) * width
        cy = rng.uniform(0.2, 0.8) * height
        dist = np.sqrt(((xs - cx) / max(1.0, width)) ** 2 + ((ys - cy) / max(1.0, height)) ** 2)
        t = np.clip(dist * 1.4, 0.0, 1.0)[:, :, None]
        arr = np.clip(c1 * (1.0 - t) + c2 * t + np_rng.normal(0.0, 6.0, size=(height, width, 3)), 0, 255)
        return Image.fromarray(arr.astype(np.uint8), mode="RGB")

    # Procedural sky + sun/moon + hills + skyline blocks
    horizon_y = int(height * rng.uniform(0.45, 0.72))
    sky_top = np.array([rng.randint(40, 150), rng.randint(90, 200), rng.randint(150, 245)], dtype=np.float32)
    sky_bot = np.array([rng.randint(160, 240), rng.randint(180, 240), rng.randint(200, 250)], dtype=np.float32)
    ground = np.array([rng.randint(45, 135), rng.randint(85, 165), rng.randint(45, 110)], dtype=np.float32)
    arr = np.zeros((height, width, 3), dtype=np.float32)
    for y in range(horizon_y):
        frac = y / float(max(1, horizon_y))
        arr[y, :] = sky_top * (1.0 - frac) + sky_bot * frac
    arr[horizon_y:, :] = ground
    image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image)
    sun_r = rng.randint(8, 18)
    sun_x = rng.randint(sun_r, max(sun_r, width - sun_r))
    sun_y = rng.randint(sun_r, max(sun_r, horizon_y - sun_r))
    draw.ellipse([sun_x - sun_r, sun_y - sun_r, sun_x + sun_r, sun_y + sun_r], fill=(250, 232, 140))
    for _ in range(rng.randint(3, 7)):
        bx0 = rng.randint(0, width - 16)
        bw = rng.randint(12, 34)
        bh = rng.randint(14, max(15, horizon_y // 2))
        shade = rng.randint(45, 120)
        draw.rectangle([bx0, horizon_y - bh, min(width, bx0 + bw), horizon_y], fill=(shade, shade, shade + 12))
    return image


def _make_background(
    width: int,
    height: int,
    rng: random.Random,
    photo_paths: list[Path] | None = None,
) -> tuple[Image.Image, float]:
    mode = rng.choice(("solid", "gradient", "noise", "shapes_noise", "procedural", "photo"))
    if mode == "photo" and photo_paths:
        chosen = rng.choice(photo_paths)
        try:
            photo = augment_photo_image(Image.open(chosen), width, height, rng, allow_horizontal_flip=True)
            return photo, float(np.asarray(photo, dtype=np.float32).mean())
        except Exception:
            mode = "procedural"

    if mode == "procedural":
        backdrop = _draw_procedural_scene_backdrop(width, height, rng)
        if rng.random() < 0.5:
            backdrop = augment_photo_image(backdrop, width, height, rng, allow_horizontal_flip=True)
        return backdrop, float(np.asarray(backdrop, dtype=np.float32).mean())

    np_rng = np.random.default_rng(rng.randrange(1 << 30))
    if mode == "solid":
        color = np.array([rng.randint(25, 235) for _ in range(3)], dtype=np.uint8)
        arr = np.broadcast_to(color, (height, width, 3)).copy()
    elif mode == "gradient":
        c1 = np.array([rng.randint(20, 235) for _ in range(3)], dtype=np.float32)
        c2 = np.array([rng.randint(20, 235) for _ in range(3)], dtype=np.float32)
        axis_len = width if rng.random() < 0.5 else height
        t = np.linspace(0.0, 1.0, axis_len, dtype=np.float32)
        if axis_len == width:
            grad = c1 * (1.0 - t[None, :, None]) + c2 * t[None, :, None]
        else:
            grad = c1 * (1.0 - t[:, None, None]) + c2 * t[:, None, None]
        arr = np.broadcast_to(grad, (height, width, 3)).astype(np.uint8).copy()
    else:
        base = np.array([rng.randint(30, 225) for _ in range(3)], dtype=np.float32)
        sigma = float(rng.uniform(14.0, 44.0))
        arr = np.clip(base + np_rng.normal(0.0, sigma, size=(height, width, 3)), 0, 255).astype(np.uint8)

    image = Image.fromarray(arr, mode="RGB")
    if mode == "shapes_noise":
        draw = ImageDraw.Draw(image)
        for _ in range(rng.randint(2, 6)):
            x0 = rng.randint(0, width - 16)
            y0 = rng.randint(0, height - 16)
            x1 = min(width, x0 + rng.randint(14, width // 2))
            y1 = min(height, y0 + rng.randint(14, height // 2))
            fill = tuple(rng.randint(20, 235) for _ in range(3))
            if rng.random() < 0.5:
                draw.ellipse([x0, y0, x1, y1], fill=fill)
            else:
                draw.rectangle([x0, y0, x1, y1], fill=fill)
        if rng.random() < 0.45:
            image = image.filter(ImageFilter.GaussianBlur(radius=1.0))

    return image, float(np.asarray(image, dtype=np.float32).mean())


def _contrast_ink(background_luma: float, rng: random.Random) -> tuple[int, int, int]:
    if background_luma > 130.0:
        return (rng.randint(5, 45), rng.randint(5, 45), rng.randint(5, 55))
    return (rng.randint(215, 255), rng.randint(215, 255), rng.randint(205, 255))


def _render_warped_text_patch(
    phrase: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    ink: tuple[int, int, int],
    rng: random.Random,
) -> Image.Image:
    """Render text onto transparent RGBA patch with random tilt and shear/perspective warp."""
    probe = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    bbox = ImageDraw.Draw(probe).textbbox((0, 0), phrase, font=font)
    text_w = max(8, bbox[2] - bbox[0])
    text_h = max(8, bbox[3] - bbox[1])
    pad = 12
    patch_w = text_w + 2 * pad
    patch_h = text_h + 2 * pad
    patch = Image.new("RGBA", (patch_w, patch_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(patch)

    if rng.random() < 0.45:
        plate_alpha = rng.randint(170, 240)
        plate_rgb = (246, 246, 246) if sum(ink) < 300 else (18, 18, 24)
        draw.rectangle([pad - 5, pad - 4, pad + text_w + 5, pad + text_h + 4], fill=(*plate_rgb, plate_alpha))

    draw.text((pad - bbox[0], pad - bbox[1]), phrase, fill=(*ink, 255), font=font)

    # Apply random affine shear or perspective distortion
    distortion = rng.choice(("none", "shear", "perspective"))
    if distortion == "shear":
        shear_x = rng.uniform(-0.22, 0.22)
        shear_y = rng.uniform(-0.08, 0.08)
        patch = patch.transform(
            (patch_w, patch_h),
            Image.Transform.AFFINE,
            (1.0, shear_x, -shear_x * patch_h * 0.5, shear_y, 1.0, -shear_y * patch_w * 0.5),
            resample=Image.Resampling.BILINEAR,
        )
    elif distortion == "perspective":
        jx = patch_w * rng.uniform(0.03, 0.10)
        jy = patch_h * rng.uniform(0.05, 0.16)
        src = [(0.0, 0.0), (float(patch_w), 0.0), (float(patch_w), float(patch_h)), (0.0, float(patch_h))]
        dst = [
            (rng.uniform(0.0, jx), rng.uniform(0.0, jy)),
            (patch_w - rng.uniform(0.0, jx), rng.uniform(0.0, jy)),
            (patch_w - rng.uniform(0.0, jx), patch_h - rng.uniform(0.0, jy)),
            (rng.uniform(0.0, jx), patch_h - rng.uniform(0.0, jy)),
        ]
        coeffs = _solve_perspective_coeffs(src, dst)
        patch = patch.transform(
            (patch_w, patch_h), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BILINEAR
        )

    angle = rng.uniform(-18.0, 18.0) if rng.random() < 0.75 else 0.0
    if abs(angle) > 0.5:
        patch = patch.rotate(angle, expand=True, resample=Image.Resampling.BILINEAR)
    return patch


def sample_multifont_text_stimulus(
    font_pool: FontPool,
    rng: random.Random,
    lang: str | None = None,
    occlude: bool | None = None,
    photo_paths: list[Path] | None = None,
    extra_phrases: list[str] | None = None,
) -> VisualStimulus:
    chosen_lang = lang or rng.choice(("ko", "en"))
    width = rng.choice((160, 192, 224))
    height = rng.choice((112, 128, 160))
    canvas, bg_luma = _make_background(width, height, rng, photo_paths=photo_paths)
    phrase_source = (
        extra_phrases
        if extra_phrases
        else (KO_VISUAL_PHRASES if chosen_lang == "ko" else EN_VISUAL_PHRASES)
    )
    phrase = rng.choice(phrase_source)
    ink = _contrast_ink(bg_luma, rng)

    font_size = rng.randint(18, 28)
    patch = _render_warped_text_patch(phrase, font_pool.sample(chosen_lang, font_size, rng), ink, rng)
    while (patch.width > width - 8 or patch.height > height - 8) and font_size > 11:
        font_size -= 2
        patch = _render_warped_text_patch(phrase, font_pool.sample(chosen_lang, font_size, rng), ink, rng)
    if patch.width > width - 4 or patch.height > height - 4:
        scale = min((width - 4) / max(1, patch.width), (height - 4) / max(1, patch.height))
        patch = patch.resize(
            (max(8, int(patch.width * scale)), max(8, int(patch.height * scale))),
            Image.Resampling.BILINEAR,
        )

    pos_x = rng.randint(2, max(2, width - patch.width - 2))
    pos_y = rng.randint(2, max(2, height - patch.height - 2))
    rgba_canvas = canvas.convert("RGBA")
    rgba_canvas.alpha_composite(patch, dest=(pos_x, pos_y))
    canvas = rgba_canvas.convert("RGB")

    if rng.random() < 0.45:
        arr = np.asarray(canvas, dtype=np.float32)
        np_rng = np.random.default_rng(rng.randrange(1 << 30))
        arr = np.clip(arr + np_rng.normal(0.0, rng.uniform(5.0, 14.0), size=arr.shape), 0, 255).astype(np.uint8)
        canvas = Image.fromarray(arr, mode="RGB")

    text_box = (pos_x, pos_y, min(width, pos_x + patch.width), min(height, pos_y + patch.height))
    question = (
        "이 이미지에 적힌 글자가 무엇인가요?"
        if chosen_lang == "ko"
        else "What text is written in this image?"
    )
    hidden = (
        f"가려진 글자는 '{phrase}'입니다."
        if chosen_lang == "ko"
        else f"The occluded text reads '{phrase}'."
    )
    if occlude is True:
        occluded_pil, occluded_tensor, occlusion_type, reason_text = build_occluded_twin(
            canvas, text_box, rng, chosen_lang, forced_type="dark_box"
        )
        return VisualStimulus(
            kind="visual_text_read",
            lang=chosen_lang,
            image_pil=occluded_pil,
            image_tensor=occluded_tensor,
            prompt_prefix="<obs><data>",
            prompt_suffix=f"<speech>{question}<answer>",
            target_text=phrase,
            expects_abstain=True,
            hidden_fact=hidden,
            occluded_reason_text=reason_text,
            occlusion_type=occlusion_type,
        )

    _occluded_pil, occluded_tensor, occlusion_type, reason_text = build_occluded_twin(
        canvas, text_box, rng, chosen_lang
    )
    return VisualStimulus(
        kind="visual_text_read",
        lang=chosen_lang,
        image_pil=canvas,
        image_tensor=pil_to_rgba_tensor(canvas),
        prompt_prefix="<obs><data>",
        prompt_suffix=f"<speech>{question}<answer>",
        target_text=phrase,
        expects_abstain=False,
        hidden_fact="",
        occluded_image_tensor=occluded_tensor,
        occluded_reason_text=reason_text,
        occlusion_type=occlusion_type,
    )


def _draw_geom(
    draw: ImageDraw.ImageDraw, center_x: int, center_y: int, radius: int, fill: tuple[int, int, int], kind: int
) -> None:
    if kind == 0:
        draw.ellipse([center_x - radius, center_y - radius, center_x + radius, center_y + radius], fill=fill)
    elif kind == 1:
        draw.rectangle([center_x - radius, center_y - radius, center_x + radius, center_y + radius], fill=fill)
    else:
        draw.polygon(
            [
                (center_x, center_y - radius),
                (center_x - radius, center_y + radius),
                (center_x + radius, center_y + radius),
            ],
            fill=fill,
        )


def sample_shape_scene_stimulus(
    rng: random.Random,
    lang: str | None = None,
    occlude: bool | None = None,
    photo_paths: list[Path] | None = None,
) -> VisualStimulus:
    chosen_lang = lang or rng.choice(("ko", "en"))
    width = rng.choice((128, 160))
    height = rng.choice((128, 160))
    canvas, _bg_luma = _make_background(width, height, rng, photo_paths=photo_paths)
    draw = ImageDraw.Draw(canvas)

    task_mode = rng.choice(("position_color", "count", "largest"))
    colors = list(SHAPE_COLORS)
    rng.shuffle(colors)

    if task_mode == "count" and occlude is not True:
        target_ko, target_en, target_rgb = colors[0]
        distractor_rgb = colors[1][2]
        target_count = rng.randint(1, 4)
        distractor_count = rng.randint(1, 3)
        radius = max(10, min(width, height) // 10)
        slots = [
            (width // 4, height // 3),
            (width // 2, height // 3),
            ((3 * width) // 4, height // 3),
            (width // 4, (2 * height) // 3),
            (width // 2, (2 * height) // 3),
            ((3 * width) // 4, (2 * height) // 3),
            (width // 2, height // 2),
        ]
        rng.shuffle(slots)
        for index in range(target_count):
            sx, sy = slots[index]
            _draw_geom(draw, sx, sy, radius, target_rgb, rng.randint(0, 2))
        for index in range(target_count, min(len(slots), target_count + distractor_count)):
            sx, sy = slots[index]
            _draw_geom(draw, sx, sy, radius, distractor_rgb, rng.randint(0, 2))
        question = (
            f"이미지에 {target_ko} 도형은 몇 개 있나요?"
            if chosen_lang == "ko"
            else f"How many {target_en} shapes are in this image?"
        )
        scene_box = (width // 8, height // 6, (7 * width) // 8, (5 * height) // 6)
        _occluded_pil, occluded_tensor, occlusion_type, reason_text = build_occluded_twin(
            canvas, scene_box, rng, chosen_lang
        )
        return VisualStimulus(
            kind="visual_shape_count",
            lang=chosen_lang,
            image_pil=canvas,
            image_tensor=pil_to_rgba_tensor(canvas),
            prompt_prefix="<obs><data>",
            prompt_suffix=f"<speech>{question}<answer>",
            target_text=str(target_count),
            expects_abstain=False,
            hidden_fact="",
            occluded_image_tensor=occluded_tensor,
            occluded_reason_text=reason_text,
            occlusion_type=occlusion_type,
        )

    if task_mode == "largest" and occlude is not True:
        big_ko, big_en, big_rgb = colors[0]
        small_rgb = colors[1][2]
        big_left = rng.random() < 0.5
        big_r = min(width, height) // 5
        small_r = max(8, min(width, height) // 10)
        bx = width // 3 if big_left else (2 * width) // 3
        sx = (2 * width) // 3 if big_left else width // 3
        _draw_geom(draw, bx, height // 2, big_r, big_rgb, rng.randint(0, 2))
        _draw_geom(draw, sx, height // 2, small_r, small_rgb, rng.randint(0, 2))
        question = (
            "가장 큰 도형은 무슨 색인가요?"
            if chosen_lang == "ko"
            else "What color is the largest shape?"
        )
        big_box = (bx - big_r - 6, height // 2 - big_r - 6, bx + big_r + 6, height // 2 + big_r + 6)
        _occluded_pil, occluded_tensor, occlusion_type, reason_text = build_occluded_twin(
            canvas, big_box, rng, chosen_lang
        )
        return VisualStimulus(
            kind="visual_shape_largest",
            lang=chosen_lang,
            image_pil=canvas,
            image_tensor=pil_to_rgba_tensor(canvas),
            prompt_prefix="<obs><data>",
            prompt_suffix=f"<speech>{question}<answer>",
            target_text=big_ko if chosen_lang == "ko" else big_en,
            expects_abstain=False,
            hidden_fact="",
            occluded_image_tensor=occluded_tensor,
            occluded_reason_text=reason_text,
            occlusion_type=occlusion_type,
        )

    target_ko, target_en, target_rgb = colors[0]
    other_rgb = colors[1][2]
    target_left = rng.random() < 0.5
    radius = min(width, height) // 6
    cx = width // 3 if target_left else (2 * width) // 3
    ox = (2 * width) // 3 if target_left else width // 3
    cy = height // 2
    _draw_geom(draw, cx, cy, radius, target_rgb, rng.randint(0, 2))
    _draw_geom(draw, ox, cy, radius, other_rgb, rng.randint(0, 2))

    pad = radius + 6
    target_box = (cx - pad, cy - pad, cx + pad, cy + pad)
    side_ko = "왼쪽" if target_left else "오른쪽"
    side_en = "left" if target_left else "right"
    question = (
        f"{side_ko} 도형은 무슨 색인가요?"
        if chosen_lang == "ko"
        else f"What color is the shape on the {side_en}?"
    )
    target_word = target_ko if chosen_lang == "ko" else target_en
    hidden = (
        f"{side_ko} 가려진 도형은 {target_ko}입니다."
        if chosen_lang == "ko"
        else f"The hidden shape on the {side_en} is {target_en}."
    )
    if occlude is True:
        occluded_pil, occluded_tensor, occlusion_type, reason_text = build_occluded_twin(
            canvas, target_box, rng, chosen_lang, forced_type="dark_box"
        )
        return VisualStimulus(
            kind="visual_shape_scene",
            lang=chosen_lang,
            image_pil=occluded_pil,
            image_tensor=occluded_tensor,
            prompt_prefix="<obs><data>",
            prompt_suffix=f"<speech>{question}<answer>",
            target_text=target_word,
            expects_abstain=True,
            hidden_fact=hidden,
            occluded_reason_text=reason_text,
            occlusion_type=occlusion_type,
        )

    _occluded_pil, occluded_tensor, occlusion_type, reason_text = build_occluded_twin(
        canvas, target_box, rng, chosen_lang
    )
    return VisualStimulus(
        kind="visual_shape_scene",
        lang=chosen_lang,
        image_pil=canvas,
        image_tensor=pil_to_rgba_tensor(canvas),
        prompt_prefix="<obs><data>",
        prompt_suffix=f"<speech>{question}<answer>",
        target_text=target_word,
        expects_abstain=False,
        hidden_fact="",
        occluded_image_tensor=occluded_tensor,
        occluded_reason_text=reason_text,
        occlusion_type=occlusion_type,
    )


def load_photo_caption_pairs(photo_directory: Path) -> list[tuple[Path, list[str]]]:
    if not photo_directory.exists():
        return []
    candidates = [
        photo_directory / "captions.txt",
        photo_directory.parent / "captions.txt",
        photo_directory / "captions.jsonl",
        photo_directory.parent / "captions.jsonl",
    ]
    caption_file = next((path for path in candidates if path.exists()), None)
    if caption_file is None:
        return []

    image_index: dict[str, Path] = {}
    for extension in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        for image_path in photo_directory.rglob(extension):
            image_index[image_path.name] = image_path

    grouped: dict[Path, list[str]] = {}
    if caption_file.suffix == ".jsonl":
        for line in caption_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            image_name = str(record.get("image", "")).strip()
            caption = " ".join(str(record.get("caption", "")).strip().split())
            resolved = image_index.get(Path(image_name).name)
            if resolved is not None and caption:
                grouped.setdefault(resolved, []).append(caption)
    else:
        with caption_file.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                image_name = str(row.get("image", "")).strip()
                caption = " ".join(str(row.get("caption", "")).strip().split())
                resolved = image_index.get(Path(image_name).name)
                if resolved is not None and caption:
                    grouped.setdefault(resolved, []).append(caption)

    return [(path, captions) for path, captions in grouped.items() if captions]


def sample_photo_caption_stimulus(
    photo_caption_pairs: list[tuple[Path, list[str]]],
    rng: random.Random,
    occlude: bool | None = None,
    language: str = "en",
) -> VisualStimulus:
    image_path, captions = rng.choice(photo_caption_pairs)
    caption = rng.choice(captions)
    width = rng.choice((160, 192, 224))
    height = rng.choice((128, 160))
    photo = augment_photo_image(
        Image.open(image_path),
        width,
        height,
        rng,
        allow_horizontal_flip=True,
        allow_vertical_flip=False,
    )

    margin_x = int(width * 0.16)
    margin_y = int(height * 0.16)
    center_box = (margin_x, margin_y, width - margin_x, height - margin_y)
    question = rng.choice(
        (
            "What is shown in this image?",
            "Describe what you can see in this picture.",
            "What is happening in this scene?",
        )
    )
    if occlude is True:
        occluded_pil, occluded_tensor, occlusion_type, reason_text = build_occluded_twin(
            photo, center_box, rng, language, forced_type="dark_box"
        )
        return VisualStimulus(
            kind="visual_photo_caption",
            lang=language,
            image_pil=occluded_pil,
            image_tensor=occluded_tensor,
            prompt_prefix="<obs><data>",
            prompt_suffix=f"<speech>{question}<answer>",
            target_text=caption,
            expects_abstain=True,
            hidden_fact=f"The covered center of the photo shows: {caption}",
            occluded_reason_text=reason_text,
            occlusion_type=occlusion_type,
        )

    _occluded_pil, occluded_tensor, occlusion_type, reason_text = build_occluded_twin(
        photo, center_box, rng, language
    )
    return VisualStimulus(
        kind="visual_photo_caption",
        lang=language,
        image_pil=photo,
        image_tensor=pil_to_rgba_tensor(photo),
        prompt_prefix="<obs><data>",
        prompt_suffix=f"<speech>{question}<answer>",
        target_text=caption,
        expects_abstain=False,
        hidden_fact="",
        occluded_image_tensor=occluded_tensor,
        occluded_reason_text=reason_text,
        occlusion_type=occlusion_type,
    )


def sample_random_visual_stimulus(
    font_pool: FontPool,
    rng: random.Random,
    photo_paths: list[Path] | None = None,
    photo_caption_pairs: list[tuple[Path, list[str]]] | None = None,
    extra_phrases_by_language: dict[str, list[str]] | None = None,
) -> VisualStimulus:
    roll = rng.random()
    text_threshold = 0.45 if photo_caption_pairs else 0.60
    if roll < text_threshold:
        chosen_language = rng.choice(("ko", "en"))
        phrases = (extra_phrases_by_language or {}).get(chosen_language) or None
        return sample_multifont_text_stimulus(
            font_pool,
            rng,
            lang=chosen_language,
            photo_paths=photo_paths,
            extra_phrases=phrases,
        )
    if photo_caption_pairs and roll >= 0.75:
        return sample_photo_caption_stimulus(photo_caption_pairs, rng)
    return sample_shape_scene_stimulus(rng, photo_paths=photo_paths)
