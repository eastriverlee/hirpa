"""H-Net + ATDC tokenizer-free hierarchical byte wrapper around HIRPA v2.

Implements the fractal, surprise-driven dynamic chunking architecture:
- Outer Encoder: single causal GatedDeltaNet block over raw bytes
  (with optional fixed 8-bit binary feature projection for byte internals)
- Dynamic Chunker (H-Net, arXiv:2507.07955): strictly causal adjacent cosine
  dissimilarity boundaries + straight-through confidence scaling
- Inner Core: HIRPAv2 trunk (3:1 GatedDeltaNet : NoPE-FA + Macro-Slots + Dual-Door)
- Causal EMA Smoothing + De-chunk + weak local residual (prevents starving the core)
- ATDC compression ratio loss (curriculum from 1.0 to target compression ratio)
"""

from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core.config import CognitiveCoreConfig
from src.torch_hirpa.cognitive_core.frontend import RoleTokenIDs, infer_kind_ids
from src.torch_hirpa.cognitive_core.hirpa_v2 import HIRPAv2
from src.torch_hirpa.cognitive_core.layers import HybridBlock, RMSNorm


def build_byte_bit_table(vocab_size: int) -> torch.Tensor:
    table = torch.zeros(vocab_size, 8, dtype=torch.float32)
    byte_limit = min(256, vocab_size)
    byte_values = torch.arange(byte_limit, dtype=torch.long)
    for bit_index in range(8):
        bit_value = ((byte_values >> bit_index) & 1).to(torch.float32)
        table[:byte_limit, bit_index] = 2.0 * bit_value - 1.0
    return table


def compute_atdc_ratio_loss(
    boundary_probs: torch.Tensor,
    boundary_mask: torch.Tensor,
    target_ratio: float,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Singularity-free H-Net load-balancing loss with ATDC target ratio >= 1.0."""
    if boundary_probs.shape[1] <= 1:
        return boundary_probs.new_zeros(())
    interior_probs = boundary_probs[:, 1:].float()
    interior_hard = boundary_mask[:, 1:].float()
    if valid_mask is not None:
        weights = valid_mask[:, 1:].float()
    else:
        weights = torch.ones_like(interior_probs)
    denominator = weights.sum().clamp_min(1.0)
    hard_fraction = (interior_hard * weights).sum() / denominator
    soft_fraction = (interior_probs * weights).sum() / denominator
    ratio = max(1.0, float(target_ratio))
    return (ratio - 1.0) * hard_fraction * soft_fraction + (1.0 - hard_fraction) * (
        1.0 - soft_fraction
    )


def _ema_block(
    states: torch.Tensor,
    probs: torch.Tensor,
    carry: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    length = states.shape[1]
    decay = (1.0 - probs).clamp_min(0.0)
    log_decay = torch.log(decay.clamp_min(1e-6))
    log_cumsum = torch.cumsum(log_decay, dim=1)
    log_diff = log_cumsum.unsqueeze(2) - log_cumsum.unsqueeze(1)
    causal_mask = torch.tril(
        torch.ones(length, length, dtype=torch.bool, device=states.device)
    )
    weights = torch.exp(log_diff.masked_fill(~causal_mask.unsqueeze(0), float("-inf")))
    local_out = torch.bmm(weights * probs.unsqueeze(1), states)
    carry_decay = torch.cumprod(decay, dim=1).unsqueeze(-1)
    output = local_out + carry_decay * carry
    return output, output[:, -1:, :]


def parallel_causal_ema(
    chunk_states: torch.Tensor,
    chunk_probs: torch.Tensor,
    block_size: int = 32,
) -> torch.Tensor:
    """Compute z_j = p_j * h_j + (1 - p_j) * z_{j-1} in O(M) memory via block scan."""
    batch_size, chunk_count, dimension = chunk_states.shape
    if chunk_count <= 1:
        return chunk_states * chunk_probs.unsqueeze(-1)
    probs = chunk_probs.float().clamp(0.0, 1.0)
    states_float = chunk_states.float()
    carry = states_float.new_zeros((batch_size, 1, dimension))
    outputs: list[torch.Tensor] = []
    for start in range(0, chunk_count, block_size):
        end = min(chunk_count, start + block_size)
        block_out, carry = _ema_block(
            states_float[:, start:end, :], probs[:, start:end], carry
        )
        outputs.append(block_out)
    return torch.cat(outputs, dim=1).to(chunk_states.dtype)


class HNetHIRPA(nn.Module):
    def __init__(
        self,
        config: CognitiveCoreConfig,
        use_bit_features: bool = False,
        target_ratio: float = 3.0,
    ):
        super().__init__()
        self.config = config
        self.use_bit_features = use_bit_features
        self.target_ratio = float(target_ratio)

        inner_config = replace(config, frontend="subword")
        self.inner_core = HIRPAv2(inner_config)
        assert self.inner_core.embedding is not None
        self.embedding = self.inner_core.embedding
        self.register_buffer(
            "byte_bit_table", build_byte_bit_table(config.vocab_size), persistent=False
        )
        self.bit_proj: nn.Linear | None = (
            nn.Linear(8, config.model_dimension, bias=False) if use_bit_features else None
        )
        # Zero-init gate prevents high-bit correlation from collapsing step-0 boundaries.
        self.bit_gate: nn.Parameter | None = (
            nn.Parameter(torch.zeros(())) if use_bit_features else None
        )

        outer_config = replace(
            config,
            local_mixer="deltanet",
            repeat_passes=1,
            pass_lora_rank=0,
        )
        self.outer_encoder = HybridBlock(outer_config, is_full_attention=False)
        self.outer_decoder = HybridBlock(outer_config, is_full_attention=False)
        self.router_q = nn.Linear(config.model_dimension, config.model_dimension, bias=False)
        self.router_k = nn.Linear(config.model_dimension, config.model_dimension, bias=False)
        self.local_residual_proj = nn.Linear(
            config.model_dimension, config.model_dimension, bias=False
        )
        # Keep local outer-to-decoder skip small so long-range inner core leads decoding.
        self.local_skip_logit = nn.Parameter(torch.tensor(-3.0))

        self.final_norm = RMSNorm(config.model_dimension, epsilon=config.rms_norm_epsilon)

        self._init_outer_modules()

    def _init_outer_modules(self) -> None:
        modules: list[nn.Module] = [
            self.outer_encoder,
            self.outer_decoder,
            self.router_q,
            self.router_k,
            self.local_residual_proj,
        ]
        if self.bit_proj is not None:
            modules.append(self.bit_proj)
        for root in modules:
            for module in root.modules():
                if isinstance(module, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_std)
                    if isinstance(module, nn.Linear) and module.bias is not None:
                        nn.init.zeros_(module.bias)
        nn.init.eye_(self.router_q.weight)
        nn.init.eye_(self.router_k.weight)

    def _embed_bytes(self, token_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(token_ids)
        if self.bit_proj is not None and self.bit_gate is not None:
            bits = self.byte_bit_table[token_ids].to(embedded.dtype)
            embedded = embedded + torch.tanh(self.bit_gate) * self.bit_proj(bits)
        return embedded

    def _compute_boundaries(
        self, outer_encoded: torch.Tensor, valid_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, _ = outer_encoded.shape
        boundary_probs = outer_encoded.new_ones((batch_size, sequence_length))
        if sequence_length > 1:
            queries = self.router_q(outer_encoded[:, 1:])
            keys = self.router_k(outer_encoded[:, :-1])
            similarity = F.cosine_similarity(queries, keys, dim=-1, eps=1e-6)
            boundary_probs = torch.cat(
                [boundary_probs[:, :1], 0.5 * (1.0 - similarity)], dim=1
            )
        boundary_mask = (boundary_probs >= 0.5) & valid_mask
        boundary_mask[:, 0] = True
        return boundary_probs, boundary_mask

    def _pack_chunks(
        self,
        outer_encoded: torch.Tensor,
        kind_ids: torch.Tensor,
        boundary_probs: torch.Tensor,
        boundary_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, _sequence_length, dimension = outer_encoded.shape
        chunk_indices = boundary_mask.long().cumsum(dim=1) - 1
        max_chunks = int(boundary_mask.long().sum(dim=1).max().item())
        batch_positions, time_positions = boundary_mask.nonzero(as_tuple=True)
        packed_positions = chunk_indices[batch_positions, time_positions]

        packed_hidden = outer_encoded.new_zeros((batch_size, max_chunks, dimension))
        packed_hidden[batch_positions, packed_positions] = outer_encoded[
            batch_positions, time_positions
        ]
        packed_probs = boundary_probs.new_zeros((batch_size, max_chunks))
        packed_probs[batch_positions, packed_positions] = boundary_probs[
            batch_positions, time_positions
        ]
        packed_kinds = kind_ids.new_zeros((batch_size, max_chunks))
        packed_kinds[batch_positions, packed_positions] = kind_ids[
            batch_positions, time_positions
        ]
        return packed_hidden, packed_probs, packed_kinds, chunk_indices

    def forward_hidden(
        self,
        token_ids: torch.Tensor,
        kind_ids: torch.Tensor | None = None,
        current_target_ratio: float | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if kind_ids is None:
            kind_ids = infer_kind_ids(token_ids)
        valid_mask = token_ids != RoleTokenIDs.PAD
        embedded = self._embed_bytes(token_ids)
        outer_encoded = self.outer_encoder(embedded)

        boundary_probs, boundary_mask = self._compute_boundaries(outer_encoded, valid_mask)
        packed_hidden, packed_probs, packed_kinds, chunk_indices = self._pack_chunks(
            outer_encoded, kind_ids, boundary_probs, boundary_mask
        )

        inner_out, inner_aux = self.inner_core.forward_trunk(
            packed_hidden, kind_ids=packed_kinds
        )
        smoothed = parallel_causal_ema(inner_out, packed_probs)

        batch_size, sequence_length, dimension = outer_encoded.shape
        gather_indices = chunk_indices.unsqueeze(-1).expand(
            batch_size, sequence_length, dimension
        )
        upsampled = torch.gather(smoothed, dim=1, index=gather_indices)
        confidence = torch.where(boundary_mask, boundary_probs, 1.0 - boundary_probs)
        ste_confidence = confidence + (1.0 - confidence).detach()
        dechunked = upsampled * ste_confidence.unsqueeze(-1)

        local_gate = torch.sigmoid(self.local_skip_logit)
        decoder_input = dechunked + local_gate * self.local_residual_proj(outer_encoded)
        hidden = self.final_norm(self.outer_decoder(decoder_input))

        effective_ratio = (
            self.target_ratio if current_target_ratio is None else float(current_target_ratio)
        )
        ratio_loss = compute_atdc_ratio_loss(
            boundary_probs, boundary_mask, target_ratio=effective_ratio, valid_mask=valid_mask
        )
        if valid_mask[:, 1:].any():
            interior_valid = valid_mask[:, 1:].float()
            compression_observed = interior_valid.sum() / (
                boundary_mask[:, 1:].float() * interior_valid
            ).sum().clamp_min(1.0)
        else:
            compression_observed = boundary_probs.new_ones(())

        aux = {
            **inner_aux,
            "ratio_loss": ratio_loss,
            "compression_ratio": compression_observed,
            "local_skip_gate": local_gate,
            "max_chunks": boundary_probs.new_tensor(float(packed_hidden.shape[1])),
        }
        return hidden, aux

    def _decode_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = hidden @ self.embedding.weight.T
        cap = self.config.final_logit_softcap
        if cap > 0.0:
            logits = cap * torch.tanh(logits / cap)
        return logits

    def forward(
        self,
        token_ids: torch.Tensor,
        kind_ids: torch.Tensor | None = None,
        return_aux: bool = False,
        current_target_ratio: float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        hidden, aux = self.forward_hidden(
            token_ids,
            kind_ids=kind_ids,
            current_target_ratio=current_target_ratio,
        )
        logits = self._decode_logits(hidden)
        if not return_aux:
            return logits
        return logits, aux

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
