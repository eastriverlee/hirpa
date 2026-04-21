"""PyTorch HIRPA training reference implementation.

Forward pass follows `architecture.md` §2.3–§2.4 exactly. The math is
identical to the Mojo implementation under `src/model/memory_array.mojo`;
this version just runs through `torch.nn.Module` so autograd + Adam /
SGD / any PyTorch optimizer can backprop through it.

Scope of this module:
- `BaseHIRPA` — §2.3 slot update + §2.4 attention read + halt head.
  No brain features (DefaultPath, DefaultGate, DefaultRead, NoOp
  plasticity).
- `HIRPA` — alias for `BaseHIRPA` for now. Brain features (PC path,
  Hebbian read, Hebbian plasticity, NeuromodGate) land in a follow-up
  commit as opt-in sub-modules per the Mojo trait layout.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_hirpa.config import HIRPAConfig


def cumulative_softplus(raw: torch.Tensor) -> torch.Tensor:
    """Monotone non-decreasing reparameterization (arch §2.3).

    `raw` is a scalar-per-slot vector. The returned tensor has the same
    shape, with entry i equal to the cumulative sum of softplus(raw[0..i]).
    This guarantees the resulting bias is monotone non-decreasing
    regardless of the raw parameter values.
    """
    return torch.cumsum(F.softplus(raw), dim=-1)


class BaseHIRPA(nn.Module):
    """HIRPA base model without brain-feature strategies.

    The forward pass implements:
        h_i = silu(W_in_i · (v_prev ⊕ v_i))          (2d hidden)
        cand_i = W_out_i · h_i                         (d)
        s_i = w_gate_i · h_i                           (scalar)
        g = 1 - (1 - sigmoid(s - b_gate)·m)^(T/T_ref)  (arch §2.3)
        new_slots_i = g·cand_i + (1-g)·slots_i
        q = W_q · v_0                                  (d)
        k_i = W_k · new_slots_i                        (d)
        attn_i = softmax((q·k_i)/√d + b_read_i)
        u_0 = Σ_i attn_i · (W_v · new_slots_i)        (d)
        p_halt = sigmoid(w_halt · u_0 + α(1-m))

    Slot dimensions follow the Mojo implementation: per-slot `W_in`,
    `W_out`, `w_gate` are **independent** parameters — §2.2 fractal
    primitive at slot granularity. `W_q`, `W_k`, `W_v` are shared across
    slots (canonical attention).
    """

    def __init__(self, config: HIRPAConfig):
        super().__init__()
        self.config = config
        self.slot_dimension = config.slot_dimension
        self.slot_count = config.slot_count
        self.reference_turn_length = config.reference_turn_length

        double_dimension = 2 * config.slot_dimension

        # Per-slot parameters (slot_count × <per-slot shape>)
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

        # Attention parameters (shared across slots)
        self.w_q = nn.Parameter(
            torch.empty(config.slot_dimension, config.slot_dimension)
        )
        self.w_k = nn.Parameter(
            torch.empty(config.slot_dimension, config.slot_dimension)
        )
        self.w_v = nn.Parameter(
            torch.empty(config.slot_dimension, config.slot_dimension)
        )

        # Halt head
        self.w_halt = nn.Parameter(torch.empty(config.slot_dimension))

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

    def _apply_slot_mlps(
        self,
        v_0: torch.Tensor,
        slots: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run per-slot MLPs over `(v_prev ⊕ v_i)` inputs.

        For `DefaultPath` (architecture.md §2.3), `v_prev` for slot 0 is
        the external input `v_0`; for slot i > 0 it is `slots[:, i-1, :]`.
        Returns (candidate, hidden, gate_score) per slot.
        """
        batch_size = slots.shape[0]
        slot_count = self.slot_count
        slot_dimension = self.slot_dimension
        double_dimension = 2 * slot_dimension

        # Build per-slot inputs: v_prev ⊕ v_i for each slot
        previous_slots = torch.cat(
            [v_0.unsqueeze(1), slots[:, :-1, :]], dim=1
        )  # [B, N, d]
        mlp_inputs = torch.cat(
            [previous_slots, slots], dim=-1
        )  # [B, N, 2d]

        # Per-slot matmul: hidden[b, i] = W_in[i] @ mlp_inputs[b, i]
        hidden_pre_activation = torch.einsum(
            "nhj,bnj->bnh", self.w_in_per_slot, mlp_inputs
        )
        hidden = F.silu(hidden_pre_activation)  # [B, N, 2d]

        # cand[b, i] = W_out[i] @ hidden[b, i]
        candidates = torch.einsum(
            "ndh,bnh->bnd", self.w_out_per_slot, hidden
        )  # [B, N, d]

        # s[b, i] = w_gate[i] · hidden[b, i]
        gate_scores = torch.einsum(
            "nh,bnh->bn", self.w_gate_per_slot, hidden
        )  # [B, N]

        return candidates, hidden, gate_scores

    def _compute_gate(
        self,
        gate_scores: torch.Tensor,
        modulation: torch.Tensor,
        turn_length: float,
    ) -> torch.Tensor:
        gate_bias = cumulative_softplus(self.gate_bias_raw)  # [N]
        raw_gate = torch.sigmoid(gate_scores - gate_bias) * modulation
        length_factor = turn_length / self.reference_turn_length
        return 1.0 - torch.pow(1.0 - raw_gate, length_factor)  # [B, N]

    def _compute_attention(
        self,
        v_0: torch.Tensor,
        new_slots: torch.Tensor,
    ) -> torch.Tensor:
        slot_dimension = self.slot_dimension
        read_bias = cumulative_softplus(self.read_bias_raw)  # [N]
        query = v_0 @ self.w_q  # [B, d]
        keys = new_slots @ self.w_k  # [B, N, d]
        logits = torch.einsum("bd,bnd->bn", query, keys)
        logits = logits / math.sqrt(slot_dimension) + read_bias
        return F.softmax(logits, dim=-1)  # [B, N]

    def forward(
        self,
        v_0: torch.Tensor,
        slots: torch.Tensor,
        turn_length: float = 1.0,
        modulation: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one HIRPA turn.

        Args:
            v_0: [B, d] external input.
            slots: [B, N, d] current slot state.
            turn_length: T_t in the gate formula (scalar).
            modulation: optional [B, N] or [B, 1] neuromodulation m^t;
                defaults to ones (DefaultGate).

        Returns:
            new_slots: [B, N, d] updated slot state.
            u_0: [B, d] read output.
            p_halt: [B] halt probability.
        """
        if modulation is None:
            modulation = torch.ones(
                slots.shape[0], self.slot_count,
                device=slots.device, dtype=slots.dtype,
            )

        candidates, _hidden, gate_scores = self._apply_slot_mlps(v_0, slots)
        gate = self._compute_gate(gate_scores, modulation, turn_length)
        gate_expanded = gate.unsqueeze(-1)  # [B, N, 1]
        new_slots = gate_expanded * candidates + (1.0 - gate_expanded) * slots

        attention_weights = self._compute_attention(v_0, new_slots)  # [B, N]
        values = new_slots @ self.w_v  # [B, N, d]
        u_0 = torch.einsum("bn,bnd->bd", attention_weights, values)  # [B, d]

        mean_modulation = modulation.mean(dim=-1)  # [B]
        p_halt = torch.sigmoid(
            u_0 @ self.w_halt
            + self.config.halt_alpha * (1.0 - mean_modulation)
        )  # [B]

        return new_slots, u_0, p_halt


# Alias — brain features will extend this in a later commit.
HIRPA = BaseHIRPA
