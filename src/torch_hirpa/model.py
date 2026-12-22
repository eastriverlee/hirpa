"""PyTorch HIRPA training reference with brain-feature strategies.

Forward pass follows `architecture.md` §2.3–§2.4 and the four brain
feature variants from M2a–M2d. The math is identical to the Mojo
implementation under `src/model/memory_array.mojo` plus
`src/model/brain/*.mojo`; this version runs through `torch.nn.Module`
for autograd.

Features (enabled via `HIRPAConfig` flags):
- **Predictive Path** (M2b): replaces `v_{i-1}` with PC error
  `v_{i-1} - W_pred_i · v_i` in the slot MLP input.
- **Neuromodulation Gate** (M2c): per-batch scalar `m^t =
  sigmoid(f_mod(||error_i||, ||v_0||))` from a 2-layer MLP over slot
  error norms + input norm, applied multiplicatively to gate and
  Hebbian write.
- **Hebbian Read** (M2a): read uses `(W_v + H_i) · v_i` instead of
  `W_v · v_i`.
- **Hebbian Plasticity** (M2a): rank-1 outer product write
  `H_i' = (1-β)·H_i + η·m^t·(u_0 ⊗ v_0)`.

`sleep_step` (M2d) is exposed separately since sleep operates offline
(between training steps, not inside forward).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_hirpa.config import HIRPAConfig


def cumulative_softplus(raw: torch.Tensor) -> torch.Tensor:
    """Monotone non-decreasing reparameterization (arch §2.3)."""
    return torch.cumsum(F.softplus(raw), dim=-1)


class BaseHIRPA(nn.Module):
    """HIRPA model with optional brain feature strategies.

    See module docstring for strategy semantics. Parameters allocated
    lazily per config flags so base-only models don't carry unused
    feature weights.
    """

    def __init__(self, config: HIRPAConfig):
        super().__init__()
        self.config = config
        self.slot_dimension = config.slot_dimension
        self.slot_count = config.slot_count
        self.reference_turn_length = config.reference_turn_length

        double_dimension = 2 * config.slot_dimension

        self.w_in_per_slot = nn.Parameter(
            torch.empty(config.slot_count, double_dimension, double_dimension)
        )
        self.w_out_per_slot = nn.Parameter(
            torch.empty(config.slot_count, config.slot_dimension, double_dimension)
        )
        self.w_gate_per_slot = nn.Parameter(
            torch.empty(config.slot_count, double_dimension)
        )
        self.gate_bias_raw = nn.Parameter(torch.zeros(config.slot_count))
        self.read_bias_raw = nn.Parameter(torch.zeros(config.slot_count))

        self.w_q = nn.Parameter(
            torch.empty(config.slot_dimension, config.slot_dimension)
        )
        self.w_k = nn.Parameter(
            torch.empty(config.slot_dimension, config.slot_dimension)
        )
        self.w_v = nn.Parameter(
            torch.empty(config.slot_dimension, config.slot_dimension)
        )

        self.w_halt = nn.Parameter(torch.empty(config.slot_dimension))

        # Pre-norm RMSNorms at compute boundaries (architecture.md §2.3-§2.4).
        # Storage preserves raw magnitude; these normalize read-copies only.
        self.ln_input = nn.Parameter(torch.ones(config.slot_dimension))
        self.ln_slot = nn.Parameter(torch.ones(config.slot_dimension))
        self.ln_output = nn.Parameter(torch.ones(config.slot_dimension))

        if config.use_predictive_path:
            # W_pred_i: d × d per slot — predicts v_{i-1} from v_i
            self.w_pred_per_slot = nn.Parameter(
                torch.empty(config.slot_count, config.slot_dimension, config.slot_dimension)
            )

        if config.use_neuromodulation_gate:
            # f_mod: 2-layer MLP over [error_norms (N), v_0_norm (1)] → scalar
            self.f_mod_layer_1 = nn.Linear(config.slot_count + 1, config.slot_count + 1)
            self.f_mod_layer_2 = nn.Linear(config.slot_count + 1, 1)

        if config.use_hebbian_plasticity:
            # Per-slot learning rate (reparameterized via softplus for positivity)
            self.hebbian_eta_raw_per_slot = nn.Parameter(
                torch.zeros(config.slot_count)
            )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        initialization_scale = self.config.initialization_scale
        with torch.no_grad():
            for parameter in [
                self.w_in_per_slot,
                self.w_out_per_slot,
                self.w_gate_per_slot,
                self.w_q,
                self.w_k,
                self.w_v,
                self.w_halt,
            ]:
                parameter.uniform_(-initialization_scale, initialization_scale)
            nn.init.zeros_(self.gate_bias_raw)
            nn.init.zeros_(self.read_bias_raw)
            if self.config.use_predictive_path:
                self.w_pred_per_slot.uniform_(
                    -initialization_scale, initialization_scale
                )
            if self.config.use_neuromodulation_gate:
                nn.init.uniform_(
                    self.f_mod_layer_1.weight, -initialization_scale, initialization_scale
                )
                nn.init.zeros_(self.f_mod_layer_1.bias)
                nn.init.uniform_(
                    self.f_mod_layer_2.weight, -initialization_scale, initialization_scale
                )
                nn.init.zeros_(self.f_mod_layer_2.bias)
            if self.config.use_hebbian_plasticity:
                nn.init.zeros_(self.hebbian_eta_raw_per_slot)

    def _default_path_inputs(
        self, v_0: torch.Tensor, slots: torch.Tensor
    ) -> torch.Tensor:
        """DefaultPath: concatenate `[v_{i-1}, v_i]` per slot."""
        previous_slots = torch.cat(
            [v_0.unsqueeze(1), slots[:, :-1, :]], dim=1
        )
        return torch.cat([previous_slots, slots], dim=-1)

    def _predictive_path_inputs_and_errors(
        self, v_0: torch.Tensor, slots: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """PC path: replace `v_{i-1}` with `error_{i-1} = v_{i-1} - W_pred_i · v_i`."""
        previous_slots = torch.cat(
            [v_0.unsqueeze(1), slots[:, :-1, :]], dim=1
        )  # [B, N, d]
        predicted_previous = torch.einsum(
            "ndk,bnk->bnd", self.w_pred_per_slot, slots
        )  # [B, N, d]
        errors = previous_slots - predicted_previous  # [B, N, d]
        mlp_inputs = torch.cat([errors, slots], dim=-1)  # [B, N, 2d]
        return mlp_inputs, errors

    def _apply_slot_mlps(
        self, mlp_inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_pre = torch.einsum("nhj,bnj->bnh", self.w_in_per_slot, mlp_inputs)
        hidden = F.silu(hidden_pre)
        candidates = torch.einsum("ndh,bnh->bnd", self.w_out_per_slot, hidden)
        gate_scores = torch.einsum("nh,bnh->bn", self.w_gate_per_slot, hidden)
        return candidates, hidden, gate_scores

    def _rmsnorm(self, tensor: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """RMSNorm along the last dim with a learnable per-dim scale."""
        rms = tensor.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        return tensor / rms * scale

    def _neuromod_modulation(
        self, errors: torch.Tensor | None, v_0: torch.Tensor
    ) -> torch.Tensor:
        """f_mod: [||errors per slot||, ||v_0||] → sigmoid scalar `m^t` per batch."""
        batch_size = v_0.shape[0]
        if errors is None:
            # Neuromod needs errors; PC path must be enabled alongside.
            error_norms = torch.zeros(
                batch_size, self.slot_count, device=v_0.device, dtype=v_0.dtype
            )
        else:
            error_norms = errors.norm(dim=-1)  # [B, N]
        v_0_norm = v_0.norm(dim=-1, keepdim=True)  # [B, 1]
        f_mod_input = torch.cat([error_norms, v_0_norm], dim=-1)  # [B, N+1]
        hidden = F.silu(self.f_mod_layer_1(f_mod_input))
        scalar = torch.sigmoid(self.f_mod_layer_2(hidden))  # [B, 1]
        return scalar.expand(-1, self.slot_count)  # [B, N]

    def _compute_gate(
        self,
        gate_scores: torch.Tensor,
        modulation: torch.Tensor,
        turn_length: float,
    ) -> torch.Tensor:
        gate_bias = cumulative_softplus(self.gate_bias_raw)
        raw_gate = torch.sigmoid(gate_scores - gate_bias) * modulation
        length_factor = turn_length / self.reference_turn_length
        # Clamp the base of the pow away from 0: when `raw_gate` saturates
        # to 1.0 (float precision after sigmoid of a large logit), the
        # forward is finite but d(x^a)/dx = a·x^(a-1) diverges at x→0
        # with a<1. That infinite gradient was the root cause of the
        # Phase 1 NaN ceiling — it poisoned clip_grad_norm's total_norm,
        # which then multiplied every other grad by NaN, after which
        # AdamW's optimizer.step committed NaN to every parameter.
        one_minus_raw_gate = torch.clamp(1.0 - raw_gate, min=1e-6)
        return 1.0 - torch.pow(one_minus_raw_gate, length_factor)

    def _compute_attention(
        self, v_0: torch.Tensor, new_slots: torch.Tensor
    ) -> torch.Tensor:
        read_bias = cumulative_softplus(self.read_bias_raw)
        query = v_0 @ self.w_q
        keys = new_slots @ self.w_k
        logits = torch.einsum("bd,bnd->bn", query, keys)
        logits = logits / math.sqrt(self.slot_dimension) + read_bias
        # Attention soft-cap (Gemma 2 style). Bounds logit magnitude to
        # ±soft_cap so softmax can't saturate with inf·inf-like inputs
        # even under adversarial slot magnitudes. Values below the cap
        # pass through nearly unchanged (tanh(x/C)·C ≈ x when |x| ≪ C),
        # so §2.8 belief-magnitude signaling is preserved up to C.
        cap = self.config.attention_soft_cap
        if cap > 0.0:
            logits = cap * torch.tanh(logits / cap)
        return F.softmax(logits, dim=-1)

    def _hebbian_read(
        self, new_slots: torch.Tensor, hebbian: torch.Tensor
    ) -> torch.Tensor:
        """Read uses `(W_v + H_i) · v_i` — values are per-slot, not shared."""
        base_values = new_slots @ self.w_v  # [B, N, d]
        # hebbian @ slot: [B, N, d, d] × [B, N, d] → [B, N, d]
        hebbian_values = torch.einsum("bnde,bne->bnd", hebbian, new_slots)
        return base_values + hebbian_values

    def _hebbian_update(
        self,
        hebbian: torch.Tensor,
        u_0: torch.Tensor,
        v_0: torch.Tensor,
        modulation: torch.Tensor,
    ) -> torch.Tensor:
        """H_i' = (1-β)·H_i + η_i·m^t · (u_0 ⊗ v_0) per slot."""
        eta_per_slot = F.softplus(self.hebbian_eta_raw_per_slot)  # [N]
        # Rank-1 outer product: u_0 ⊗ v_0 → [B, d, d], broadcast over N slots
        outer_product = torch.einsum("bd,be->bde", u_0, v_0)  # [B, d, d]
        # Scale per slot by eta_i * modulation[b, i]
        per_slot_scale = eta_per_slot.view(1, -1, 1, 1) * modulation.view(
            modulation.shape[0], modulation.shape[1], 1, 1
        )  # [B, N, 1, 1]
        scaled_outer = per_slot_scale * outer_product.unsqueeze(1)  # [B, N, d, d]
        # Decay: constant β from config (could be made learnable)
        decay = 0.01
        return (1.0 - decay) * hebbian + scaled_outer

    def forward(
        self,
        v_0: torch.Tensor,
        slots: torch.Tensor,
        hebbian: torch.Tensor | None = None,
        turn_length: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run one HIRPA turn with configured brain features.

        Args:
            v_0: [B, d] external input.
            slots: [B, N, d] current slot state.
            hebbian: [B, N, d, d] Hebbian fast weights (required if Hebbian
                read or plasticity is enabled; None otherwise).
            turn_length: T_t in the gate formula.

        Returns:
            (new_slots, u_0, p_halt, new_hebbian)
            new_hebbian is the same tensor as input when plasticity is
            disabled; updated when enabled; None if Hebbian disabled
            entirely.
        """
        # Pre-norm at compute boundaries (architecture.md §2.3–§2.4).
        # Storage (slots, v_0) keeps raw magnitude; normed copies go
        # into every matmul so activation variance stays bounded across
        # long autoregressive unrolls.
        v_0_normed = self._rmsnorm(v_0, self.ln_input)
        slots_normed = self._rmsnorm(slots, self.ln_slot)

        # Path
        if self.config.use_predictive_path:
            mlp_inputs, errors = self._predictive_path_inputs_and_errors(
                v_0_normed, slots_normed
            )
        else:
            mlp_inputs = self._default_path_inputs(v_0_normed, slots_normed)
            errors = None

        candidates, _hidden, gate_scores = self._apply_slot_mlps(mlp_inputs)

        # Modulation — uses raw v_0 / errors so ||·|| surprise signal
        # keeps its magnitude semantics (§2.3 Free-Energy objective).
        if self.config.use_neuromodulation_gate:
            modulation = self._neuromod_modulation(errors, v_0)
        else:
            modulation = torch.ones(
                slots.shape[0], self.slot_count,
                device=slots.device, dtype=slots.dtype,
            )

        gate = self._compute_gate(gate_scores, modulation, turn_length)
        gate_expanded = gate.unsqueeze(-1)
        # Slot storage update keeps raw magnitude — §2.8 belief strength.
        new_slots = gate_expanded * candidates + (1.0 - gate_expanded) * slots

        # Read uses a fresh normed copy of the updated slots so the Q/K/V
        # projections see bounded inputs.
        new_slots_normed = self._rmsnorm(new_slots, self.ln_slot)
        attention_weights = self._compute_attention(v_0_normed, new_slots_normed)

        if self.config.use_hebbian_read and hebbian is not None:
            values_per_slot = self._hebbian_read(new_slots_normed, hebbian)
            u_0_raw = torch.einsum("bn,bnd->bd", attention_weights, values_per_slot)
        else:
            values = new_slots_normed @ self.w_v
            u_0_raw = torch.einsum("bn,bnd->bd", attention_weights, values)

        u_0 = self._rmsnorm(u_0_raw, self.ln_output)

        # Hebbian write uses raw v_0 and raw cand per §2.3 (outer product
        # on magnitude-carrying storage, not normed copies).
        new_hebbian: torch.Tensor | None
        if self.config.use_hebbian_plasticity and hebbian is not None:
            new_hebbian = self._hebbian_update(hebbian, u_0, v_0, modulation)
        else:
            new_hebbian = hebbian

        mean_modulation = modulation.mean(dim=-1)
        p_halt = torch.sigmoid(
            u_0 @ self.w_halt
            + self.config.halt_alpha * (1.0 - mean_modulation)
        )

        return new_slots, u_0, p_halt, new_hebbian


def sleep_step(
    model: BaseHIRPA,
    slots: torch.Tensor,
    hebbian: torch.Tensor | None,
    distill_alpha: float = 0.1,
    hebbian_decay: float = 0.1,
    shallow_slot_count: int = 0,
    shallow_reset_factor: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Offline consolidation (M2d). Called between training steps.

    - **distill**: `W_v += distill_alpha · mean_over_batch(H_i)` (fast → slow).
    - **decay**: `H ← (1 - hebbian_decay) · H`.
    - **shallow reset**: first `shallow_slot_count` slots scaled by
      `shallow_reset_factor` (0.0 = full reset, 1.0 = no-op).

    Updates `model.w_v` in place under `torch.no_grad()` (sleep is
    parameter maintenance, not a gradient step).
    """
    if hebbian is None:
        return slots, hebbian

    with torch.no_grad():
        # Distill: average Hebbian across batch and slots, transpose [out, in]
        # to match w_v's [in, out] layout (`new_slots @ self.w_v`).
        mean_hebbian = hebbian.mean(dim=(0, 1)).transpose(-1, -2)  # [d, d]
        model.w_v.add_(mean_hebbian, alpha=distill_alpha)

        # Decay Hebbian
        hebbian = hebbian * (1.0 - hebbian_decay)

        # Shallow-slot reset
        if shallow_slot_count > 0:
            slots = slots.clone()
            slots[:, :shallow_slot_count, :] *= shallow_reset_factor

    return slots, hebbian


# Alias preserved for existing imports.
HIRPA = BaseHIRPA
