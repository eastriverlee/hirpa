"""Built-in from-scratch V1 Conv-Patch visual cortex stem (zero external ViT).

Compresses arbitrary-resolution RGBA `[B, 4, H, W]` images (`[0, 1]`) via a
4-stage hierarchical stride-2 convolutional stem (16x16 receptive patch per
visual token), adds resolution-agnostic 2D sinusoidal coordinates, and projects
into HIRPA's `model_dimension`. Preserves aspect ratio and injects directly into
`ZeroTrustDualDoorHIRPA` with zero external vision models at train or eval time.
"""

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
    """Return `[grid_height * grid_width, dimension]` normalized 2D coordinates."""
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
    """Lightweight hierarchical V1 stem (`~1.8M` params at d=768, stride=16)."""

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
        """Encode `[B, C, H, W]` (`C=3` or `4`, `[0,1]`) into `[B, 1 + Gh*Gw, d]`."""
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
