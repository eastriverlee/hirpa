"""Built-in from-scratch visual cortex stems (Clifford geometric and Conv2d, zero external ViT)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core.layers import RMSNorm


def build_2d_sinusoidal_positions(
    grid_height: int,
    grid_width: int,
    dimension: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    half = dimension // 2
    quarter = max(1, half // 2)
    row_coords = (torch.arange(grid_height, device=device, dtype=torch.float32) + 0.5) / max(1, grid_height)
    col_coords = (torch.arange(grid_width, device=device, dtype=torch.float32) + 0.5) / max(1, grid_width)
    grid_y, grid_x = torch.meshgrid(row_coords, col_coords, indexing="ij")
    flat_y = grid_y.reshape(-1, 1)
    flat_x = grid_x.reshape(-1, 1)

    frequencies = torch.exp(
        -math.log(10000.0) * torch.arange(quarter, device=device, dtype=torch.float32) / float(quarter)
    ).unsqueeze(0)
    angles_y = flat_y * (2.0 * math.pi) * frequencies
    angles_x = flat_x * (2.0 * math.pi) * frequencies
    encoded = torch.cat(
        [torch.sin(angles_y), torch.cos(angles_y), torch.sin(angles_x), torch.cos(angles_x)],
        dim=-1,
    )
    if encoded.shape[-1] < dimension:
        pad = torch.zeros(
            encoded.shape[0], dimension - encoded.shape[-1], device=device, dtype=torch.float32
        )
        encoded = torch.cat([encoded, pad], dim=-1)
    return encoded[:, :dimension].to(dtype)


class VisualCortexStem(nn.Module):
    """Lightweight 4-stage stride-2 Conv2d V1 stem (`~1.8M` params at d=768, stride=16)."""

    def __init__(self, model_dimension: int, input_channels: int = 4, rms_norm_epsilon: float = 1e-6):
        super().__init__()
        self.model_dimension = model_dimension
        self.input_channels = input_channels
        self.patch_stride = 16
        c1 = max(32, model_dimension // 12)
        c2 = max(64, model_dimension // 6)
        c3 = max(128, model_dimension // 3)
        c4 = max(256, (model_dimension * 2) // 3)

        self.conv_stage1 = nn.Conv2d(input_channels, c1, kernel_size=3, stride=2, padding=1)
        self.conv_stage2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.conv_stage3 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)
        self.conv_stage4 = nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1)
        self.token_norm = RMSNorm(c4, epsilon=rms_norm_epsilon)
        self.to_model = nn.Linear(c4, model_dimension, bias=False)
        self.size_token_proj = nn.Linear(2, model_dimension, bias=True)
        self.output_norm = RMSNorm(model_dimension, epsilon=rms_norm_epsilon)
        self.reset_projection_scale()

    def reset_projection_scale(self) -> None:
        nn.init.kaiming_normal_(self.to_model.weight, nonlinearity="linear")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim == 3:
            images = images.unsqueeze(0)
        batch_size, channels, height, width = images.shape
        if channels == 3 and self.input_channels == 4:
            alpha = torch.ones(
                (batch_size, 1, height, width), device=images.device, dtype=images.dtype
            )
            images = torch.cat([images, alpha], dim=1)

        centered = images * 2.0 - 1.0
        features = F.silu(self.conv_stage1(centered))
        features = F.silu(self.conv_stage2(features))
        features = F.silu(self.conv_stage3(features))
        features = F.silu(self.conv_stage4(features))

        _, feature_channels, grid_height, grid_width = features.shape
        patch_tokens = features.permute(0, 2, 3, 1).reshape(
            batch_size, grid_height * grid_width, feature_channels
        )
        patch_tokens = self.to_model(self.token_norm(patch_tokens))
        positions = build_2d_sinusoidal_positions(
            grid_height, grid_width, self.model_dimension, images.device, patch_tokens.dtype
        )
        patch_tokens = patch_tokens + 0.25 * positions.unsqueeze(0)

        size_vector = torch.tensor(
            [[float(height) / 1024.0, float(width) / 1024.0]],
            device=images.device,
            dtype=patch_tokens.dtype,
        ).expand(batch_size, -1)
        size_token = self.size_token_proj(size_vector).unsqueeze(1)
        return self.output_norm(torch.cat([size_token, patch_tokens], dim=1))


class CliffordBlock2D(nn.Module):
    """Sparse-rolling Clifford geometric interaction block (Delta-H, Inner+Wedge, gFFN-G, GGR)."""

    def __init__(
        self,
        channels: int,
        shifts: tuple[int, ...] = (1, 2, 4),
        use_global_context: bool = True,
        rms_norm_epsilon: float = 1e-6,
    ):
        super().__init__()
        self.shifts = shifts
        self.use_global_context = use_global_context
        self.norm = RMSNorm(channels, epsilon=rms_norm_epsilon)
        self.detail_proj = nn.Linear(channels, channels, bias=False)
        self.dw_conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.dw_conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        interaction_channels = channels * 2 * len(shifts)
        self.local_proj = nn.Linear(interaction_channels, channels, bias=False)
        self.global_proj = (
            nn.Linear(interaction_channels, channels, bias=False) if use_global_context else None
        )
        self.gate_proj = nn.Linear(channels * 2, channels, bias=True)
        self.layer_scale = nn.Parameter(torch.full((channels,), 0.25))

    def _clifford_interact(self, detail: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for shift in self.shifts:
            rolled_detail = torch.roll(detail, shifts=shift, dims=-1)
            rolled_context = torch.roll(context, shifts=shift, dims=-1)
            inner = F.silu(detail * rolled_context)
            wedge = detail * rolled_context - context * rolled_detail
            parts.append(inner)
            parts.append(wedge)
        return torch.cat(parts, dim=-1)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        normed = self.norm(grid)
        detail = self.detail_proj(normed)

        channel_first = normed.permute(0, 3, 1, 2)
        context_map = F.silu(self.dw_conv2(F.silu(self.dw_conv1(channel_first))))
        local_context = context_map.permute(0, 2, 3, 1) - detail
        geometric_feature = self.local_proj(self._clifford_interact(detail, local_context))

        if self.global_proj is not None:
            global_mean = detail.mean(dim=(1, 2), keepdim=True).expand_as(detail)
            global_context = global_mean - detail
            geometric_feature = geometric_feature + self.global_proj(
                self._clifford_interact(detail, global_context)
            )

        gate = torch.sigmoid(self.gate_proj(torch.cat([normed, geometric_feature], dim=-1)))
        mixed = F.silu(normed) + gate * geometric_feature
        return grid + self.layer_scale * mixed


class CliffordVisualStem(nn.Module):
    """Overlapping stride-16 conv pyramid + 2D Clifford geometric blocks (~2.6M at d=768)."""

    def __init__(
        self,
        model_dimension: int,
        input_channels: int = 4,
        rms_norm_epsilon: float = 1e-6,
        block_count: int = 2,
    ):
        super().__init__()
        self.model_dimension = model_dimension
        self.input_channels = input_channels
        self.patch_stride = 16

        grid_channels = min(256, max(64, model_dimension // 2))
        c1 = max(32, grid_channels // 4)
        c2 = max(48, grid_channels // 2)
        c3 = max(64, (grid_channels * 3) // 4)

        self.down_stage1 = nn.Conv2d(input_channels, c1, kernel_size=3, stride=2, padding=1)
        self.down_stage2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.down_stage3 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)
        self.down_stage4 = nn.Conv2d(c3, grid_channels, kernel_size=3, stride=2, padding=1)
        self.clifford_blocks = nn.ModuleList(
            [
                CliffordBlock2D(
                    grid_channels,
                    shifts=(1, 2, 4),
                    use_global_context=True,
                    rms_norm_epsilon=rms_norm_epsilon,
                )
                for _ in range(block_count)
            ]
        )
        self.token_norm = RMSNorm(grid_channels, epsilon=rms_norm_epsilon)
        self.to_model = nn.Linear(grid_channels, model_dimension, bias=False)
        self.size_token_proj = nn.Linear(2, model_dimension, bias=True)
        self.output_norm = RMSNorm(model_dimension, epsilon=rms_norm_epsilon)
        self.reset_projection_scale()

    def reset_projection_scale(self) -> None:
        nn.init.kaiming_normal_(self.to_model.weight, nonlinearity="linear")
        for block in self.clifford_blocks:
            nn.init.kaiming_normal_(block.detail_proj.weight, nonlinearity="linear")
            nn.init.kaiming_normal_(block.local_proj.weight, nonlinearity="linear")
            if block.global_proj is not None:
                nn.init.kaiming_normal_(block.global_proj.weight, nonlinearity="linear")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim == 3:
            images = images.unsqueeze(0)
        batch_size, channels, height, width = images.shape
        if channels == 3 and self.input_channels == 4:
            alpha = torch.ones(
                (batch_size, 1, height, width), device=images.device, dtype=images.dtype
            )
            images = torch.cat([images, alpha], dim=1)

        centered = images * 2.0 - 1.0
        features = F.silu(self.down_stage1(centered))
        features = F.silu(self.down_stage2(features))
        features = F.silu(self.down_stage3(features))
        features = F.silu(self.down_stage4(features))

        grid = features.permute(0, 2, 3, 1)
        for block in self.clifford_blocks:
            grid = block(grid)

        _, grid_height, grid_width, feature_channels = grid.shape
        patch_tokens = grid.reshape(batch_size, grid_height * grid_width, feature_channels)
        patch_tokens = self.to_model(self.token_norm(patch_tokens))
        positions = build_2d_sinusoidal_positions(
            grid_height, grid_width, self.model_dimension, images.device, patch_tokens.dtype
        )
        patch_tokens = patch_tokens + 0.25 * positions.unsqueeze(0)

        size_vector = torch.tensor(
            [[float(height) / 1024.0, float(width) / 1024.0]],
            device=images.device,
            dtype=patch_tokens.dtype,
        ).expand(batch_size, -1)
        size_token = self.size_token_proj(size_vector).unsqueeze(1)
        return self.output_norm(torch.cat([size_token, patch_tokens], dim=1))


def build_visual_cortex(
    model_dimension: int,
    stem_kind: str = "clifford",
    input_channels: int = 4,
    rms_norm_epsilon: float = 1e-6,
) -> nn.Module:
    if stem_kind == "conv":
        return VisualCortexStem(
            model_dimension,
            input_channels=input_channels,
            rms_norm_epsilon=rms_norm_epsilon,
        )
    if stem_kind == "clifford":
        return CliffordVisualStem(
            model_dimension,
            input_channels=input_channels,
            rms_norm_epsilon=rms_norm_epsilon,
        )
    raise ValueError(f"Unsupported visual stem kind: {stem_kind!r}")


def detect_visual_stem_kind(state_dict: dict[str, torch.Tensor]) -> str | None:
    if any(key.startswith("visual_cortex.clifford_blocks.") for key in state_dict):
        return "clifford"
    if any(key.startswith("visual_cortex.conv_stage1.") for key in state_dict):
        return "conv"
    return None


def load_state_dict_preserving_core(
    model: nn.Module,
    state_dict: dict[str, torch.Tensor],
) -> tuple[bool, str | None]:
    checkpoint_stem = detect_visual_stem_kind(state_dict)
    model_visual = getattr(model, "visual_cortex", None)
    model_stem = (
        "clifford"
        if isinstance(model_visual, CliffordVisualStem)
        else ("conv" if isinstance(model_visual, VisualCortexStem) else None)
    )
    has_checkpoint_elastic = any(key.startswith("elastic_loop.") for key in state_dict)
    has_model_elastic = getattr(model, "elastic_loop", None) is not None
    needs_elastic_warmstart = has_model_elastic and not has_checkpoint_elastic
    swapping_vision = model_stem is not None and checkpoint_stem != model_stem

    if not swapping_vision and not needs_elastic_warmstart:
        model.load_state_dict(state_dict, strict=True)
        return False, checkpoint_stem

    filtered = {
        key: value
        for key, value in state_dict.items()
        if not (swapping_vision and key.startswith("visual_cortex."))
    }
    incompatible = model.load_state_dict(filtered, strict=False)
    allowed_missing_prefixes: tuple[str, ...] = tuple(
        prefix
        for enabled, prefix in (
            (swapping_vision, "visual_cortex."),
            (needs_elastic_warmstart, "elastic_loop."),
        )
        if enabled
    )
    disallowed_missing = [
        key
        for key in incompatible.missing_keys
        if not key.startswith(allowed_missing_prefixes)
    ]
    if disallowed_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Core checkpoint mismatch while adapting stem/loop ({checkpoint_stem} -> {model_stem}): "
            f"missing={disallowed_missing}, unexpected={incompatible.unexpected_keys}"
        )
    return swapping_vision, checkpoint_stem
