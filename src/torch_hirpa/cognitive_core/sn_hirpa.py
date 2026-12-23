"""Surprisal-Native HIRPA (SN-HIRPA): one causal predictive-coding principle does three jobs.

1. Narrow byte predictive-coding shell (d_byte << d_core) predicts the next raw byte
   using tied embeddings -> real non-collapsible CE loss `L_byte` and Shannon surprisal `s_t`.
2. Right-edge causal surprisal patching closes and emits `h_{t-1}^byte` whenever
   `s_t > tau_t` (adaptive causal EMA threshold) or `max_chunk_len` elapses, packing
   into a static `[B, M_max, d_core]` buffer with zero host-device syncs.
3. Deep 3:1 concept core (geometric-timescale GatedDeltaNet : NoPE-FA) receives
   surprisal and learned role kind embeddings as its single unified neuromodulator,
   then feeds parent chunk states back to the narrow byte decoder.
"""

from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core.config import CognitiveCoreConfig
from src.torch_hirpa.cognitive_core.frontend import RoleTokenIDs, infer_kind_ids
from src.torch_hirpa.cognitive_core.hnet import build_byte_bit_table, parallel_causal_ema
from src.torch_hirpa.cognitive_core.layers import (
    GatedDeltaNetLayer,
    HybridBlock,
    RMSNorm,
)


def _softcap(logits: torch.Tensor, cap: float) -> torch.Tensor:
    if cap <= 0.0:
        return logits
    return cap * torch.tanh(logits / cap)


def _build_shell_config(config: CognitiveCoreConfig, byte_dimension: int) -> CognitiveCoreConfig:
    head_dimension = config.head_dimension
    if byte_dimension % head_dimension != 0:
        head_dimension = 32 if byte_dimension % 32 == 0 else byte_dimension
    query_head_count = max(1, byte_dimension // head_dimension)
    return replace(
        config,
        model_dimension=byte_dimension,
        ffn_dimension=byte_dimension * 3,
        query_head_count=query_head_count,
        kv_head_count=1,
        head_dimension=head_dimension,
        deltanet_gate_rank=max(16, byte_dimension // 2),
        local_mixer="deltanet",
        full_attention_interval=0,
        repeat_passes=1,
        pass_lora_rank=0,
    )


class SurprisalNativeHIRPA(nn.Module):
    def __init__(
        self,
        config: CognitiveCoreConfig,
        byte_dimension: int | None = None,
        byte_encoder_layers: int = 2,
        byte_decoder_layers: int = 1,
        max_chunk_len: int = 8,
        surprisal_margin: float = 0.5,
        use_bit_features: bool = False,
        static_buffer: bool = False,
    ):
        super().__init__()
        self.config = config
        self.byte_dimension = (
            config.byte_dimension if byte_dimension is None else int(byte_dimension)
        )
        self.max_chunk_len = max(2, int(max_chunk_len))
        self.surprisal_margin = float(surprisal_margin)
        self.use_bit_features = use_bit_features
        self.static_buffer = static_buffer

        self.byte_embedding = nn.Embedding(config.vocab_size, self.byte_dimension)
        self.register_buffer(
            "byte_bit_table", build_byte_bit_table(config.vocab_size), persistent=False
        )
        self.bit_proj: nn.Linear | None = (
            nn.Linear(8, self.byte_dimension, bias=False) if use_bit_features else None
        )
        # Zero-init gate keeps high-bit correlation neutral until training opens it.
        self.bit_gate: nn.Parameter | None = (
            nn.Parameter(torch.zeros(())) if use_bit_features else None
        )

        shell_config = _build_shell_config(config, self.byte_dimension)
        self.byte_encoder = nn.ModuleList(
            [HybridBlock(shell_config, is_full_attention=False) for _ in range(byte_encoder_layers)]
        )
        self.pc_norm = RMSNorm(self.byte_dimension, epsilon=config.rms_norm_epsilon)

        self.byte_to_core = nn.Linear(self.byte_dimension, config.model_dimension, bias=False)
        self.core_to_byte = nn.Linear(config.model_dimension, self.byte_dimension, bias=False)

        self.kind_embedding = nn.Embedding(config.kind_vocab_size, 8)
        self.write_mod_proj = nn.Linear(9, 1)
        self.copy_mod_proj = nn.Linear(9, 1)

        self.core_blocks = nn.ModuleList(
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
        self.core_norm = RMSNorm(config.model_dimension, epsilon=config.rms_norm_epsilon)

        self.byte_decoder = nn.ModuleList(
            [HybridBlock(shell_config, is_full_attention=False) for _ in range(byte_decoder_layers)]
        )
        self.decoder_norm = RMSNorm(self.byte_dimension, epsilon=config.rms_norm_epsilon)
        # Small initial local skip prevents byte-shell shortcuts from starving the core.
        self.local_skip_logit = nn.Parameter(torch.tensor(-3.0))

        self.apply(self._init_weights)
        nn.init.zeros_(self.write_mod_proj.weight)
        nn.init.zeros_(self.write_mod_proj.bias)
        nn.init.zeros_(self.copy_mod_proj.weight)
        nn.init.zeros_(self.copy_mod_proj.bias)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _embed_bytes(self, token_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.byte_embedding(token_ids)
        if self.bit_proj is not None and self.bit_gate is not None:
            bits = self.byte_bit_table[token_ids].to(embedded.dtype)
            embedded = embedded + torch.tanh(self.bit_gate) * self.bit_proj(bits)
        return embedded

    def _compute_surprisal_and_loss(
        self,
        byte_hidden: torch.Tensor,
        token_ids: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length = token_ids.shape
        surprisal = byte_hidden.new_zeros((batch_size, sequence_length), dtype=torch.float32)
        if sequence_length <= 1:
            return surprisal, byte_hidden.new_zeros(())
        pc_hidden = self.pc_norm(byte_hidden[:, :-1])
        pc_logits = _softcap(
            pc_hidden @ self.byte_embedding.weight.T, self.config.final_logit_softcap
        )
        targets = token_ids[:, 1:]
        per_token = F.cross_entropy(
            pc_logits.reshape(-1, pc_logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        ).view_as(targets)
        mask_float = valid_mask[:, 1:].to(per_token.dtype)
        byte_pc_loss = (per_token * mask_float).sum() / mask_float.sum().clamp_min(1.0)
        surprisal[:, 1:] = per_token.detach().float().clamp(0.0, 12.0) * mask_float.float()
        return surprisal, byte_pc_loss

    def _compute_close_mask(
        self,
        token_ids: torch.Tensor,
        surprisal: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, sequence_length = surprisal.shape
        close_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
        if sequence_length <= 1:
            return close_mask
        # Skip index 0 (dummy zero surprisal) so index 1 compares against (3.0, 1.0).
        interior_surprisal = surprisal[:, 1:]
        ema_prob = surprisal.new_full(interior_surprisal.shape, 0.1)
        mean_ema = parallel_causal_ema(interior_surprisal.unsqueeze(-1), ema_prob).squeeze(-1)
        variance_ema = parallel_causal_ema(
            (interior_surprisal - mean_ema).square().unsqueeze(-1), ema_prob
        ).squeeze(-1)
        prev_mean = torch.cat([surprisal.new_full((batch_size, 1), 3.0), mean_ema[:, :-1]], dim=1)
        prev_std = torch.cat(
            [surprisal.new_full((batch_size, 1), 1.0), variance_ema[:, :-1].clamp_min(1e-4).sqrt()],
            dim=1,
        )
        threshold = prev_mean + self.surprisal_margin * prev_std.clamp_min(0.25)
        positions = torch.arange(1, sequence_length, device=surprisal.device).unsqueeze(0)
        fallback_close = (positions % self.max_chunk_len) == 0
        # Flush the open chunk whenever a new Signal role token arrives so the
        # deep core always sees the completed fact or query before responding.
        is_role_boundary = token_ids[:, 1:] >= RoleTokenIDs.NARRATION
        close_mask[:, 1:] = (
            (interior_surprisal > threshold) | fallback_close | is_role_boundary
        ) & valid_mask[:, 1:]
        return close_mask

    def _pack_closed_chunks(
        self,
        byte_hidden: torch.Tensor,
        kind_ids: torch.Tensor,
        surprisal: torch.Tensor,
        close_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, _ = byte_hidden.shape
        hard_cap = max(1, (sequence_length + 1) // 2)
        if self.static_buffer:
            max_chunk_count = hard_cap
        else:
            # Trim padded chunk slots to the active batch maximum so the deep core
            # actually realizes the FLOP savings of surprisal compression.
            observed_max = int(close_mask.long().sum(dim=1).max().item())
            max_chunk_count = max(1, min(hard_cap, observed_max))
        raw_chunk_ids = close_mask.long().cumsum(dim=1) - 1
        write_mask = close_mask & (raw_chunk_ids < max_chunk_count)
        safe_write_ids = raw_chunk_ids.clamp(0, max_chunk_count - 1)
        write_float = write_mask.to(byte_hidden.dtype).unsqueeze(-1)

        # Shift right by 1 so closing at t emits h_{t-1}^byte (after reading the whole chunk).
        prev_hidden = torch.cat(
            [byte_hidden.new_zeros((batch_size, 1, self.byte_dimension)), byte_hidden[:, :-1]],
            dim=1,
        )
        prev_kinds = torch.cat(
            [kind_ids.new_zeros((batch_size, 1)), kind_ids[:, :-1]],
            dim=1,
        )
        projected = self.byte_to_core(prev_hidden) * write_float
        chunk_hidden = byte_hidden.new_zeros(
            (batch_size, max_chunk_count, self.config.model_dimension)
        ).scatter_add(
            1,
            safe_write_ids.unsqueeze(-1).expand(
                batch_size, sequence_length, self.config.model_dimension
            ),
            projected,
        )
        chunk_kinds = kind_ids.new_zeros((batch_size, max_chunk_count)).scatter_add(
            1, safe_write_ids, prev_kinds * write_mask.long()
        )
        chunk_surprisal = surprisal.new_zeros((batch_size, max_chunk_count)).scatter_add(
            1, safe_write_ids, surprisal * write_mask.float()
        )
        overflow_fraction = (
            (close_mask & (raw_chunk_ids >= max_chunk_count)).float().sum()
            / close_mask.float().sum().clamp_min(1.0)
        )
        return chunk_hidden, chunk_kinds, chunk_surprisal, raw_chunk_ids, overflow_fraction

    def forward_hidden(
        self,
        token_ids: torch.Tensor,
        kind_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if kind_ids is None:
            kind_ids = infer_kind_ids(token_ids)
        valid_mask = token_ids != RoleTokenIDs.PAD

        byte_hidden = self._embed_bytes(token_ids)
        for block in self.byte_encoder:
            byte_hidden = block(byte_hidden)

        surprisal, byte_pc_loss = self._compute_surprisal_and_loss(
            byte_hidden, token_ids, valid_mask
        )
        close_mask = self._compute_close_mask(token_ids, surprisal, valid_mask)
        chunk_hidden, chunk_kinds, chunk_surprisal, raw_chunk_ids, overflow_fraction = (
            self._pack_closed_chunks(byte_hidden, kind_ids, surprisal, close_mask)
        )

        neuromod_features = torch.cat(
            [
                torch.log1p(chunk_surprisal).unsqueeze(-1).to(chunk_hidden.dtype),
                self.kind_embedding(chunk_kinds),
            ],
            dim=-1,
        )
        write_mod = 2.0 * torch.sigmoid(self.write_mod_proj(neuromod_features))
        copy_mod = 2.0 * torch.sigmoid(self.copy_mod_proj(neuromod_features))

        for pass_index in range(self.config.repeat_passes):
            for block in self.core_blocks:
                if isinstance(block.mixer, GatedDeltaNetLayer):
                    chunk_hidden = block(
                        chunk_hidden,
                        pass_index=pass_index,
                        write_modulation=write_mod,
                    )
                else:
                    chunk_hidden = block(
                        chunk_hidden,
                        pass_index=pass_index,
                        copy_modulation=copy_mod,
                    )
        core_out = self.core_norm(chunk_hidden)

        batch_size, sequence_length, _ = byte_hidden.shape
        max_chunk_count = core_out.shape[1]
        parent_ids = raw_chunk_ids.clamp(0, max_chunk_count - 1)
        gathered_core = torch.gather(
            core_out,
            dim=1,
            index=parent_ids.unsqueeze(-1).expand(
                batch_size, sequence_length, self.config.model_dimension
            ),
        )
        has_parent = (raw_chunk_ids >= 0).unsqueeze(-1).to(gathered_core.dtype)
        parent_core = gathered_core * has_parent

        local_gate = torch.sigmoid(self.local_skip_logit)
        decoder_hidden = self.core_to_byte(parent_core) + local_gate * byte_hidden
        for block in self.byte_decoder:
            decoder_hidden = block(decoder_hidden)
        decoder_hidden = self.decoder_norm(decoder_hidden)

        interior_valid = valid_mask[:, 1:].float()
        if interior_valid.any():
            compression_ratio = interior_valid.sum() / (
                close_mask[:, 1:].float() * interior_valid
            ).sum().clamp_min(1.0)
        else:
            compression_ratio = byte_hidden.new_ones(())

        aux = {
            "byte_pc_loss": byte_pc_loss,
            "compression_ratio": compression_ratio,
            "overflow_fraction": overflow_fraction,
            "local_skip_gate": local_gate,
            "mean_surprisal": (
                (surprisal[:, 1:] * interior_valid).sum() / interior_valid.sum().clamp_min(1.0)
                if interior_valid.any()
                else surprisal.new_zeros(())
            ),
        }
        return decoder_hidden, aux

    def forward(
        self,
        token_ids: torch.Tensor,
        kind_ids: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        hidden, aux = self.forward_hidden(token_ids, kind_ids=kind_ids)
        logits = _softcap(
            hidden @ self.byte_embedding.weight.T, self.config.final_logit_softcap
        )
        if not return_aux:
            return logits
        return logits, aux

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
