"""Path A — HIRPA v2 (Evolved Slot-Tree Hybrid).

Preserves HIRPA's genuine brain-inspired differentiators while fixing every
structural flaw exposed by the Neon audit and Cale's 7 Laws:
- 3:1 Gated DeltaNet : NoPE GQA FullAttn (replaces additive Hebbian H_i)
- Router-free 4-pole DenseSwiGLU across R shared passes (32 logical rungs)
- Persistent Macro-Slot Bank + narrow control-bus spine modulating DN doors
- Low-rank Predictive Coding surprise error (stop-grad protected)
- Dual-Door Neuromodulator (m_write, m_copy): fixes §2.8 & Cale Q1 override
  by opening m_copy on <data>/<obs> while gating m_write on deep slots
- Byte-Patch frontend (default) or Protected Core-BPE 32K
- Isotropic output + final_logit_softcapping=20.0 + halt head
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core.config import CognitiveCoreConfig
from src.torch_hirpa.cognitive_core.frontend import BytePatchEncoder, infer_kind_ids
from src.torch_hirpa.cognitive_core.layers import (
    GatedDeltaNetLayer,
    HybridBlock,
    RMSNorm,
)


class DualDoorNeuromodulator(nn.Module):
    """Decouples reporting observed facts (m_copy) from overwriting beliefs (m_write)."""

    def __init__(self, slot_count: int, kind_vocab_size: int = 8):
        super().__init__()
        self.kind_embedding = nn.Embedding(kind_vocab_size, 8)
        input_dim = slot_count + 1 + 8
        self.layer_1 = nn.Linear(input_dim, 32)
        self.layer_2 = nn.Linear(32, 2)
        # Mildly open both doors at init; <data>/<obs> (kind 5) easily opens copy.
        nn.init.constant_(self.layer_2.bias, 0.5)

    def forward(
        self,
        slot_error_norms: torch.Tensor,
        input_norm: torch.Tensor,
        kind_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kind_features = self.kind_embedding(kind_ids)
        features = torch.cat([slot_error_norms, input_norm, kind_features], dim=-1)
        hidden = F.silu(self.layer_1(features))
        gates = torch.sigmoid(self.layer_2(hidden))
        return gates[..., 0:1], gates[..., 1:2]


class HIRPAv2(nn.Module):
    def __init__(self, config: CognitiveCoreConfig):
        super().__init__()
        self.config = config
        self.use_byte_patch = config.frontend == "byte_patch"
        self.slot_count = max(1, config.macro_slot_count)
        self.control_dim = max(8, config.control_bus_dimension)
        self.pc_rank = max(8, config.predictive_coding_rank)

        if self.use_byte_patch:
            self.byte_frontend: BytePatchEncoder | None = BytePatchEncoder(
                byte_vocab_size=config.byte_vocab_size,
                byte_dimension=config.byte_dimension,
                byte_ffn_dimension=config.byte_ffn_dimension,
                model_dimension=config.model_dimension,
                rms_norm_epsilon=config.rms_norm_epsilon,
            )
            self.embedding: nn.Embedding | None = None
            self.lm_head: nn.Linear | None = None
        else:
            self.byte_frontend = None
            self.embedding = nn.Embedding(config.vocab_size, config.model_dimension)
            self.lm_head = (
                None
                if config.tie_embeddings
                else nn.Linear(config.model_dimension, config.vocab_size, bias=False)
            )

        # Learned initial persistent macro-slots [N, d] with decoupled timescale decay.
        self.initial_macro_slots = nn.Parameter(
            torch.randn(self.slot_count, config.model_dimension) * config.initializer_std
        )
        # Geometric timescale initialization (fast shallow -> slow deep) without dead freezing.
        log_rates = torch.linspace(-0.2, -3.0, self.slot_count)
        self.slot_rate_logits = nn.Parameter(log_rates)
        self.slot_to_control = nn.Linear(config.model_dimension, self.control_dim, bias=False)
        self.slot_write_proj = nn.Linear(config.model_dimension, config.model_dimension, bias=False)

        # Low-rank Predictive Coding per macro-slot (stop-grad protected in auxiliary loss).
        self.pred_down = nn.Parameter(
            torch.randn(self.slot_count, config.model_dimension, self.pc_rank) * 0.02
        )
        self.pred_up = nn.Parameter(
            torch.randn(self.slot_count, self.pc_rank, config.model_dimension) * 0.02
        )
        self.neuromodulator = DualDoorNeuromodulator(
            self.slot_count, kind_vocab_size=config.kind_vocab_size
        )

        self.blocks = nn.ModuleList(
            [
                HybridBlock(
                    config,
                    is_full_attention=(
                        config.full_attention_interval > 0
                        and (layer_index + 1) % config.full_attention_interval == 0
                    ),
                )
                for layer_index in range(config.physical_layer_count)
            ]
        )
        self.control_to_a = nn.ModuleList(
            [
                nn.Linear(self.control_dim, config.query_head_count, bias=False)
                if isinstance(block.mixer, GatedDeltaNetLayer)
                else nn.Identity()
                for block in self.blocks
            ]
        )
        self.control_to_b = nn.ModuleList(
            [
                nn.Linear(self.control_dim, config.query_head_count, bias=False)
                if isinstance(block.mixer, GatedDeltaNetLayer)
                else nn.Identity()
                for block in self.blocks
            ]
        )

        self.final_norm = RMSNorm(config.model_dimension, epsilon=config.rms_norm_epsilon)
        self.halt_head = nn.Linear(config.model_dimension, 1)
        self.apply(self._init_linear_and_embedding)
        nn.init.constant_(self.neuromodulator.layer_2.bias, 0.5)

    def _init_linear_and_embedding(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _compute_control_and_gates(
        self,
        model_inputs: torch.Tensor,
        kind_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, dimension = model_inputs.shape
        # Causal running summary approximates online macro-slot progression in parallel.
        rates = torch.sigmoid(self.slot_rate_logits).view(1, 1, self.slot_count, 1)
        summary_state = torch.cumsum(model_inputs, dim=1) / torch.arange(
            1, sequence_length + 1, device=model_inputs.device, dtype=model_inputs.dtype
        ).view(1, sequence_length, 1)
        base_slots = self.initial_macro_slots.view(1, 1, self.slot_count, dimension)
        written = self.slot_write_proj(summary_state).unsqueeze(2)
        slots = (1.0 - rates) * base_slots + rates * written

        # Stop-grad on slots avoids trivial collapse of slots to match predictor.
        slots_detached = slots.detach()
        low_rank = torch.einsum("btnk,nkr->btnr", slots_detached, self.pred_down)
        predicted = torch.einsum("btnr,nrd->btnd", low_rank, self.pred_up)
        errors = model_inputs.unsqueeze(2) - predicted
        error_norms = errors.pow(2).mean(dim=-1).add(1e-6).sqrt()
        input_norm = model_inputs.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        surprise_loss = errors.pow(2).mean()

        m_write, m_copy = self.neuromodulator(error_norms, input_norm, kind_ids)
        # Boost copy lane on <data>/<obs> and throttle belief overwrite only,
        # NOT working DeltaNet writes (so observed facts still enter memory).
        is_observation = (kind_ids == 5).to(m_copy.dtype).unsqueeze(-1)
        m_copy = torch.clamp(m_copy + 0.5 * is_observation, 0.0, 1.5)
        m_belief_write = m_write * (1.0 - 0.5 * is_observation)
        m_dn_write = torch.maximum(m_write, is_observation)

        control_vector = self.slot_to_control(slots.mean(dim=2))
        return control_vector, m_belief_write, m_dn_write, m_copy, surprise_loss, slots[:, -1]

    def _encode_inputs(
        self, token_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.use_byte_patch:
            assert self.byte_frontend is not None
            model_inputs, local_states, _boundary = self.byte_frontend.encode_bytes(token_ids)
            return model_inputs, local_states
        assert self.embedding is not None
        return self.embedding(token_ids), None

    def _decode_logits(
        self, hidden: torch.Tensor, local_states: torch.Tensor | None
    ) -> torch.Tensor:
        if self.use_byte_patch:
            assert self.byte_frontend is not None and local_states is not None
            return self.byte_frontend.decode_logits(
                hidden, local_states, final_logit_softcap=self.config.final_logit_softcap
            )
        if self.lm_head is not None:
            logits = self.lm_head(hidden)
        else:
            assert self.embedding is not None
            logits = hidden @ self.embedding.weight.T
        cap = self.config.final_logit_softcap
        if cap > 0.0:
            logits = cap * torch.tanh(logits / cap)
        return logits

    def forward_trunk(
        self,
        hidden: torch.Tensor,
        kind_ids: torch.Tensor,
        return_mid_hidden: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        control_vector, m_belief_write, m_dn_write, m_copy, surprise_loss, final_slots = (
            self._compute_control_and_gates(hidden, kind_ids)
        )

        mid_hidden: torch.Tensor | None = None
        mid_pass_index = max(0, (self.config.repeat_passes // 2) - 1)
        for pass_index in range(self.config.repeat_passes):
            for layer_index, block in enumerate(self.blocks):
                if isinstance(block.mixer, GatedDeltaNetLayer):
                    delta_a = self.control_to_a[layer_index](control_vector)
                    delta_b = self.control_to_b[layer_index](control_vector)
                    hidden = block(
                        hidden,
                        pass_index=pass_index,
                        write_modulation=m_dn_write,
                        control_delta_a=delta_a,
                        control_delta_b=delta_b,
                    )
                else:
                    hidden = block(
                        hidden,
                        pass_index=pass_index,
                        copy_modulation=m_copy,
                    )
            if return_mid_hidden and pass_index == mid_pass_index and mid_hidden is None:
                mid_hidden = hidden

        hidden = self.final_norm(hidden)
        p_halt = torch.sigmoid(
            self.halt_head(hidden).squeeze(-1) + 0.001 * (1.0 - m_belief_write.squeeze(-1))
        )
        aux = {
            "surprise_loss": surprise_loss,
            "m_write_mean": m_belief_write.mean(),
            "m_dn_write_mean": m_dn_write.mean(),
            "m_copy_mean": m_copy.mean(),
            "p_halt": p_halt,
            "final_slots": final_slots,
        }
        if mid_hidden is not None:
            aux["mid_hidden"] = mid_hidden
        return hidden, aux

    def forward_hidden(
        self,
        token_ids: torch.Tensor,
        kind_ids: torch.Tensor | None = None,
        return_mid_hidden: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]]:
        if kind_ids is None:
            kind_ids = infer_kind_ids(token_ids)
        hidden, local_states = self._encode_inputs(token_ids)
        hidden, aux = self.forward_trunk(
            hidden, kind_ids=kind_ids, return_mid_hidden=return_mid_hidden
        )
        return hidden, local_states, aux

    def forward(
        self,
        token_ids: torch.Tensor,
        kind_ids: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        hidden, local_states, aux = self.forward_hidden(token_ids, kind_ids=kind_ids)
        logits = self._decode_logits(hidden, local_states)
        if not return_aux:
            return logits
        return logits, aux

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
