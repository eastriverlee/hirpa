"""LeJEPA / SIGReg + Cross-Surface Isomorphism + H-JEPA Latent Predictor.

SIGReg follows the official reference implementation in `galilai-group/lejepa`
(`MINIMAL.md`, Balestriero & LeCun, arXiv:2511.08544):
  - Symmetric quadrature on [0, 3] (doubled interior weights, knots=17)
  - 256 random unit slices on the hypersphere
  - Epps-Pulley statistic scaled by batch size N
  - Zero stop-gradients, zero EMA target encoders, single hyperparameter `lamb`

Applied here to language-agnostic logic learning:
  - `inv_loss` pulls latent summaries of isomorphic views
    (e.g., symbolic DSL <-> English <-> Korean) to their shared mean.
  - `SIGReg` keeps those latent vectors isotropically Gaussian (prevents
    collapse of both view alignment and HIRPA's PC `L_surprise`).
  - `SubgoalPredictor` maps `(current_latent) -> (next_trace_latent)` in
    embedding space (H-JEPA / LR-JEPA style latent transition prediction).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularizer (official LeJEPA formulation)."""

    def __init__(self, knots: int = 17, slice_count: int = 256, t_max: float = 3.0):
        super().__init__()
        self.slice_count = slice_count
        t_values = torch.linspace(0.0, t_max, knots, dtype=torch.float32)
        dt = t_max / float(knots - 1)
        weights = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        weights[0] = dt
        weights[-1] = dt
        window = torch.exp(-t_values.square() / 2.0)
        self.register_buffer("t_values", t_values)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, projections: torch.Tensor) -> torch.Tensor:
        """Compute SIGReg statistic on projections shaped [views, batch, dim].

        Also accepts 2D [batch, dim] (treated as views=1).
        """
        if projections.ndim == 2:
            proj = projections.unsqueeze(0).float()
        elif projections.ndim == 3:
            proj = projections.float()
        else:
            raise ValueError(
                f"SIGReg expects 2D [B, D] or 3D [V, B, D] tensor, got {tuple(projections.shape)}"
            )

        dim = proj.size(-1)
        directions = torch.randn(dim, self.slice_count, device=proj.device, dtype=torch.float32)
        directions = directions.div_(directions.norm(p=2, dim=0, keepdim=True).clamp_min(1e-8))
        x_t = (proj @ directions).unsqueeze(-1) * self.t_values
        error = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (error @ self.weights) * float(proj.size(-2))
        return statistic.mean()


class LeJEPAAlignmentLoss(nn.Module):
    """Multi-view LeJEPA objective aligning isomorphic logic surfaces."""

    def __init__(
        self,
        model_dimension: int,
        projection_dimension: int = 64,
        lamb: float = 0.02,
        knots: int = 17,
        slice_count: int = 256,
    ):
        super().__init__()
        self.lamb = lamb
        self.projector = nn.Sequential(
            nn.Linear(model_dimension, model_dimension),
            nn.SiLU(),
            nn.Linear(model_dimension, projection_dimension),
        )
        self.sigreg = SIGReg(knots=knots, slice_count=slice_count)

    def forward(
        self, view_latents: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Align latent summaries of shape [views, batch, model_dim].

        Returns `(total_lejepa_loss, invariance_loss, sigreg_loss)`.
        """
        view_count, batch_size, _ = view_latents.shape
        projected = self.projector(view_latents.reshape(-1, view_latents.size(-1))).view(
            view_count, batch_size, -1
        )
        invariance_loss = (projected.mean(dim=0, keepdim=True) - projected).square().mean()
        sigreg_loss = self.sigreg(projected)
        total = self.lamb * sigreg_loss + (1.0 - self.lamb) * invariance_loss
        return total, invariance_loss, sigreg_loss


class LatentTransitionPredictor(nn.Module):
    """H-JEPA / LR-JEPA style latent predictor: z_t -> z_{t+1} without tokens."""

    def __init__(self, dimension: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dimension, dimension * 2),
            nn.SiLU(),
            nn.Linear(dimension * 2, dimension),
        )

    def forward(self, current_latent: torch.Tensor) -> torch.Tensor:
        return current_latent + self.net(current_latent)


def pool_last_valid_latent(
    hidden_states: torch.Tensor, pad_mask: torch.Tensor
) -> torch.Tensor:
    """Gather the final non-PAD hidden state [B, T, D] -> [B, D]."""
    lengths = pad_mask.long().sum(dim=1).clamp_min(1) - 1
    batch_indices = torch.arange(hidden_states.size(0), device=hidden_states.device)
    return hidden_states[batch_indices, lengths]
