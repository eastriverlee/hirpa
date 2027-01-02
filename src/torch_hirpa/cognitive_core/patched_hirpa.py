"""HIRPA vNext: Deterministic UTF-8 patched Zero-Trust 3:1 core.

Separates three orthogonal control signals cleanly:
  1. Boundaries: deterministic causal grammar (UTF-8 codepoint safe, pure-role
     patches, isolated 1-byte ASCII digits, bounded patch length).
  2. Depth and replay salience: predictive-coding byte surprisal from the
     lightweight edge encoder (never enters boundaries or trust gates).
  3. Trust: unshared per-kind Zero-Trust Dual-Door parameters on the trunk,
     with strict role/EOS state resets inside the edge encoder.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core.config import CognitiveCoreConfig
from src.torch_hirpa.cognitive_core.frontend import (
    MULTI_PARTY_VOCAB_SIZE,
    SPECIAL_TOKEN_START,
    RoleTokenIDs,
    infer_kind_ids,
)
from src.torch_hirpa.cognitive_core.layers import (
    DenseSwiGLU,
    GatedDeltaNetLayer,
    HybridBlock,
    RMSNorm,
)
from src.torch_hirpa.cognitive_core.vision import build_visual_cortex

SPACELIKE_BYTES: frozenset[int] = frozenset(
    b" \t\n\r.,;:!?()[]{}<>/'\"`~+-*/=\\|@#$%^&_"
)
DIGIT_START = ord("0")
DIGIT_END = ord("9")


def _utf8_continuation_count(byte_value: int) -> int:
    if byte_value < 0x80:
        return 0
    if 0xC0 <= byte_value <= 0xDF:
        return 1
    if 0xE0 <= byte_value <= 0xEF:
        return 2
    if 0xF0 <= byte_value <= 0xF7:
        return 3
    return 0


def _is_utf8_continuation(byte_value: int) -> bool:
    return (byte_value & 0xC0) == 0x80


def _is_ascii_digit(token_id: int) -> bool:
    return DIGIT_START <= token_id <= DIGIT_END


def _is_role_token(token_id: int) -> bool:
    return token_id >= SPECIAL_TOKEN_START


@dataclass(frozen=True)
class DeterministicPatchPlan:
    patch_end_indices: torch.Tensor
    patch_valid_mask: torch.Tensor
    patch_kind_ids: torch.Tensor
    byte_to_patch_index: torch.Tensor
    byte_has_trunk_mask: torch.Tensor
    byte_patch_membership: torch.Tensor


def _segment_single_sequence(
    tokens: list[int],
    kinds: list[int],
    soft_max_bytes: int,
    hard_max_bytes: int,
    isolate_digits: bool,
) -> tuple[list[int], list[int], list[int], list[int]]:
    patch_ends: list[int] = []
    patch_kinds: list[int] = []
    patch_available_at: list[int] = []
    byte_membership: list[int] = [-1] * len(tokens)

    open_start = -1
    open_kind = 0
    remaining_utf8 = 0

    def close_open_patch(end_index: int, available_at: int) -> None:
        nonlocal open_start
        if open_start < 0:
            return
        patch_id = len(patch_ends)
        patch_ends.append(end_index)
        patch_kinds.append(open_kind)
        patch_available_at.append(available_at)
        for position in range(open_start, end_index + 1):
            byte_membership[position] = patch_id
        open_start = -1

    for position, token in enumerate(tokens):
        kind = kinds[position]
        if _is_role_token(token):
            # Flush any open bytes before this role token, marking availability at
            # `position` so predicting `position` from `position - 1` never peeks ahead.
            close_open_patch(position - 1, available_at=position)
            patch_id = len(patch_ends)
            patch_ends.append(position)
            patch_kinds.append(kind)
            patch_available_at.append(position)
            byte_membership[position] = patch_id
            remaining_utf8 = 0
            continue

        if isolate_digits and _is_ascii_digit(token):
            close_open_patch(position - 1, available_at=position)
            patch_id = len(patch_ends)
            patch_ends.append(position)
            patch_kinds.append(kind)
            patch_available_at.append(position)
            byte_membership[position] = patch_id
            remaining_utf8 = 0
            continue

        if open_start < 0:
            open_start = position
            open_kind = kind

        if _is_utf8_continuation(token):
            remaining_utf8 = max(0, remaining_utf8 - 1)
        else:
            remaining_utf8 = _utf8_continuation_count(token)

        patch_length = position - open_start + 1
        codepoint_complete = remaining_utf8 == 0
        should_close = (
            codepoint_complete
            and (token in SPACELIKE_BYTES or patch_length >= soft_max_bytes)
        ) or patch_length >= hard_max_bytes
        if should_close:
            close_open_patch(position, available_at=position)
            remaining_utf8 = 0

    if open_start >= 0:
        close_open_patch(len(tokens) - 1, available_at=len(tokens) - 1)

    return patch_ends, patch_kinds, patch_available_at, byte_membership


def build_deterministic_patch_plan(
    token_ids: torch.Tensor,
    kind_ids: torch.Tensor | None = None,
    soft_max_bytes: int = 6,
    hard_max_bytes: int = 9,
    isolate_digits: bool = True,
) -> DeterministicPatchPlan:
    if kind_ids is None:
        kind_ids = infer_kind_ids(token_ids)
    device = token_ids.device
    batch_size, sequence_length = token_ids.shape
    token_rows = token_ids.detach().cpu().tolist()
    kind_rows = kind_ids.detach().cpu().tolist()

    batch_ends: list[list[int]] = []
    batch_kinds: list[list[int]] = []
    batch_available: list[list[int]] = []
    batch_membership: list[list[int]] = []
    max_patches = 1

    for row_index in range(batch_size):
        ends, kinds, available, membership = _segment_single_sequence(
            token_rows[row_index],
            kind_rows[row_index],
            soft_max_bytes=soft_max_bytes,
            hard_max_bytes=hard_max_bytes,
            isolate_digits=isolate_digits,
        )
        batch_ends.append(ends)
        batch_kinds.append(kinds)
        batch_available.append(available)
        batch_membership.append(membership)
        max_patches = max(max_patches, len(ends))

    patch_end_indices = torch.zeros((batch_size, max_patches), dtype=torch.long)
    patch_valid_mask = torch.zeros((batch_size, max_patches), dtype=torch.bool)
    patch_kind_ids = torch.zeros((batch_size, max_patches), dtype=torch.long)
    byte_to_patch_index = torch.zeros((batch_size, sequence_length), dtype=torch.long)
    byte_has_trunk_mask = torch.zeros((batch_size, sequence_length), dtype=torch.bool)
    byte_patch_membership = torch.tensor(batch_membership, dtype=torch.long)

    for row_index in range(batch_size):
        ends = batch_ends[row_index]
        kinds = batch_kinds[row_index]
        available = batch_available[row_index]
        patch_count = len(ends)
        if patch_count > 0:
            patch_end_indices[row_index, :patch_count] = torch.tensor(ends, dtype=torch.long)
            patch_valid_mask[row_index, :patch_count] = True
            patch_kind_ids[row_index, :patch_count] = torch.tensor(kinds, dtype=torch.long)

        # At byte position `t` (predicting `t + 1`), only patches with available_at <= t exist.
        cursor = -1
        for position in range(sequence_length):
            while cursor + 1 < patch_count and available[cursor + 1] <= position:
                cursor += 1
            if cursor >= 0:
                byte_to_patch_index[row_index, position] = cursor
                byte_has_trunk_mask[row_index, position] = True

    return DeterministicPatchPlan(
        patch_end_indices=patch_end_indices.to(device),
        patch_valid_mask=patch_valid_mask.to(device),
        patch_kind_ids=patch_kind_ids.to(device),
        byte_to_patch_index=byte_to_patch_index.to(device),
        byte_has_trunk_mask=byte_has_trunk_mask.to(device),
        byte_patch_membership=byte_patch_membership.to(device),
    )


def _softcap(logits: torch.Tensor, cap: float) -> torch.Tensor:
    if cap <= 0.0:
        return logits
    return cap * torch.tanh(logits / cap)


class SegmentedEdgeBlock(nn.Module):
    """Lightweight GatedDeltaNet block that resets local state on role/EOS boundaries."""

    def __init__(self, config: CognitiveCoreConfig):
        super().__init__()
        self.norm_mixer = RMSNorm(config.model_dimension, epsilon=config.rms_norm_epsilon)
        self.mixer = GatedDeltaNetLayer(config)
        self.norm_ffn = RMSNorm(config.model_dimension, epsilon=config.rms_norm_epsilon)
        self.ffn = DenseSwiGLU(config.model_dimension, config.ffn_dimension)

    def _run_segmented_deltanet(
        self,
        hidden: torch.Tensor,
        segment_reset_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        layer = self.mixer
        batch_size, sequence_length, _ = hidden.shape
        qkv_raw = layer.qkv_proj(hidden).transpose(1, 2)
        pad_width = layer.conv_kernel - 1

        if segment_reset_mask is None:
            qkv_padded = F.pad(qkv_raw, (pad_width, 0))
            qkv = F.silu(layer.conv(qkv_padded)).transpose(1, 2)
        else:
            segment_ids = segment_reset_mask.to(torch.long).cumsum(dim=1)
            qkv_padded = F.pad(qkv_raw, (pad_width, 0))
            segment_padded = F.pad(segment_ids, (pad_width, 0), value=-1)
            conv_weight = layer.conv.weight.squeeze(1)
            accumulated = torch.zeros_like(qkv_raw)
            for offset in range(layer.conv_kernel):
                shifted = qkv_padded[:, :, offset : offset + sequence_length]
                shifted_segments = segment_padded[:, offset : offset + sequence_length]
                same_segment = (shifted_segments == segment_ids).unsqueeze(1).to(shifted.dtype)
                accumulated = accumulated + shifted * same_segment * conv_weight[:, offset].view(1, -1, 1)
            if layer.conv.bias is not None:
                accumulated = accumulated + layer.conv.bias.view(1, -1, 1)
            qkv = F.silu(accumulated).transpose(1, 2)

        query, key, value = qkv.split(layer.inner_dimension, dim=-1)
        query = F.normalize(
            query.view(batch_size, sequence_length, layer.head_count, layer.head_dimension),
            dim=-1,
        )
        key = F.normalize(
            key.view(batch_size, sequence_length, layer.head_count, layer.head_dimension),
            dim=-1,
        )
        value = value.view(batch_size, sequence_length, layer.head_count, layer.head_dimension)

        a_logits = layer.a_proj(hidden)
        b_logits = layer.b_proj(hidden)
        decay_scales = layer._compute_decay_scales()
        log_alpha = -decay_scales.view(1, 1, -1) * F.softplus(a_logits)
        if segment_reset_mask is not None:
            reset_mask = segment_reset_mask.unsqueeze(-1)
            log_alpha = torch.where(reset_mask, torch.full_like(log_alpha, -40.0), log_alpha)
        alpha = torch.exp(log_alpha)
        beta = torch.sigmoid(b_logits)

        if sequence_length >= 16:
            stacked, _state = layer._forward_chunkwise(
                query, key, value, alpha, beta, initial_state=None, chunk_size=32
            )
        else:
            stacked, _state = layer._forward_sequential(
                query, key, value, alpha, beta, initial_state=None
            )
        normed = layer.head_norm(stacked).reshape(batch_size, sequence_length, layer.inner_dimension)
        gate = torch.sigmoid(layer.z_up(layer.z_down(hidden)))
        return layer.out_proj(normed * gate)

    def forward(
        self,
        hidden: torch.Tensor,
        segment_reset_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = hidden + self._run_segmented_deltanet(
            self.norm_mixer(hidden), segment_reset_mask=segment_reset_mask
        )
        hidden = hidden + self.ffn(self.norm_ffn(hidden))
        return hidden


def _build_edge_config(config: CognitiveCoreConfig, edge_dimension: int) -> CognitiveCoreConfig:
    head_dimension = min(64, edge_dimension)
    if edge_dimension % head_dimension != 0:
        head_dimension = 32 if edge_dimension % 32 == 0 else edge_dimension
    return replace(
        config,
        model_dimension=edge_dimension,
        ffn_dimension=edge_dimension * 3,
        query_head_count=max(1, edge_dimension // head_dimension),
        kv_head_count=1,
        head_dimension=head_dimension,
        deltanet_gate_rank=max(32, edge_dimension // 2),
        full_attention_interval=0,
        repeat_passes=1,
        pass_lora_rank=0,
    )


class PatchedZeroTrustHIRPA(nn.Module):
    """HIRPA vNext: deterministic UTF-8 patched trunk with Zero-Trust Dual-Door."""

    def __init__(
        self,
        config: CognitiveCoreConfig,
        edge_dimension: int | None = None,
        edge_encoder_layers: int = 2,
        edge_decoder_layers: int = 2,
        gate_bias_init: float = -3.5,
        soft_max_bytes: int = 6,
        hard_max_bytes: int = 9,
        isolate_digits: bool = True,
        enable_vision: bool = False,
        visual_stem_kind: str = "clifford",
    ):
        super().__init__()
        self.config = config
        self.edge_dimension = (
            max(64, config.model_dimension // 2) if edge_dimension is None else int(edge_dimension)
        )
        self.gate_bias_init = float(gate_bias_init)
        self.soft_max_bytes = int(soft_max_bytes)
        self.hard_max_bytes = int(hard_max_bytes)
        self.isolate_digits = bool(isolate_digits)
        self.enable_vision = bool(enable_vision)
        self.visual_stem_kind = visual_stem_kind

        self.byte_embedding = nn.Embedding(config.vocab_size, self.edge_dimension)
        edge_config = _build_edge_config(config, self.edge_dimension)
        self.edge_encoder = nn.ModuleList(
            [SegmentedEdgeBlock(edge_config) for _ in range(edge_encoder_layers)]
        )
        self.pc_norm = RMSNorm(self.edge_dimension, epsilon=config.rms_norm_epsilon)

        self.edge_to_trunk = nn.Linear(self.edge_dimension, config.model_dimension, bias=False)
        self.trunk_to_edge = nn.Linear(config.model_dimension, self.edge_dimension, bias=False)

        self.visual_cortex: nn.Module | None = (
            build_visual_cortex(
                config.model_dimension,
                stem_kind=self.visual_stem_kind,
                input_channels=4,
                rms_norm_epsilon=config.rms_norm_epsilon,
            )
            if self.enable_vision
            else None
        )

        self.write_gate_logits = nn.Parameter(
            torch.full((config.kind_vocab_size, 1), self.gate_bias_init)
        )
        self.trust_logits = nn.Parameter(
            torch.full((config.kind_vocab_size, 1), self.gate_bias_init)
        )
        self.trust_alpha_logit = nn.Parameter(torch.tensor(1.8))

        self.trunk_blocks = nn.ModuleList(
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
        self.trunk_norm = RMSNorm(config.model_dimension, epsilon=config.rms_norm_epsilon)
        self.exit_gate = nn.Linear(config.model_dimension + 1, 1)

        self.edge_decoder = nn.ModuleList(
            [SegmentedEdgeBlock(edge_config) for _ in range(edge_decoder_layers)]
        )
        self.decoder_norm = RMSNorm(self.edge_dimension, epsilon=config.rms_norm_epsilon)
        self.lm_head = nn.Linear(self.edge_dimension, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        nn.init.zeros_(self.exit_gate.weight)
        nn.init.constant_(self.exit_gate.bias, -1.1)
        if self.visual_cortex is not None:
            self.visual_cortex.reset_projection_scale()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _compute_role_doors(self, patch_kind_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        write_gate = torch.sigmoid(self.write_gate_logits[patch_kind_ids])
        trust_logit = self.trust_logits[patch_kind_ids]
        trust = torch.sigmoid(trust_logit)
        alpha = F.softplus(self.trust_alpha_logit)
        source_log_bias = alpha * F.logsigmoid(trust_logit)
        return {
            "write_gate": write_gate,
            "trust": trust,
            "source_log_bias": source_log_bias,
            "trust_alpha": alpha,
        }

    def _compute_byte_surprisal(
        self,
        edge_hidden: torch.Tensor,
        token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length = token_ids.shape
        surprisal = edge_hidden.new_zeros((batch_size, sequence_length), dtype=torch.float32)
        if sequence_length <= 1:
            return surprisal, edge_hidden.new_zeros(())
        pc_hidden = self.pc_norm(edge_hidden[:, :-1])
        pc_logits = _softcap(
            pc_hidden @ self.byte_embedding.weight.T, self.config.final_logit_softcap
        )
        targets = token_ids[:, 1:]
        per_byte = F.cross_entropy(
            pc_logits.reshape(-1, pc_logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        ).view_as(targets)
        valid = targets != RoleTokenIDs.PAD
        valid_float = valid.to(per_byte.dtype)
        byte_pc_loss = (per_byte * valid_float).sum() / valid_float.sum().clamp_min(1.0)
        surprisal[:, 1:] = per_byte.detach().float().clamp(0.0, 12.0) * valid_float.float()
        return surprisal, byte_pc_loss

    def _gather_patch_surprisal(
        self,
        byte_surprisal: torch.Tensor,
        plan: DeterministicPatchPlan,
    ) -> torch.Tensor:
        batch_size, patch_count = plan.patch_end_indices.shape
        patch_sum = byte_surprisal.new_zeros((batch_size, patch_count))
        patch_counts = byte_surprisal.new_zeros((batch_size, patch_count))
        membership = plan.byte_patch_membership.clamp(0, patch_count - 1)
        patch_sum.scatter_add_(1, membership, byte_surprisal)
        patch_counts.scatter_add_(1, membership, torch.ones_like(byte_surprisal))
        return patch_sum / patch_counts.clamp_min(1.0)

    def forward(
        self,
        token_ids: torch.Tensor,
        kind_ids: torch.Tensor | None = None,
        visual_images: torch.Tensor | None = None,
        pass_count: int | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch_size, sequence_length = token_ids.shape
        if kind_ids is None:
            kind_ids = infer_kind_ids(token_ids)
        plan = build_deterministic_patch_plan(
            token_ids,
            kind_ids=kind_ids,
            soft_max_bytes=self.soft_max_bytes,
            hard_max_bytes=self.hard_max_bytes,
            isolate_digits=self.isolate_digits,
        )

        role_reset_mask = token_ids >= SPECIAL_TOKEN_START
        edge_hidden = self.byte_embedding(token_ids)
        for block in self.edge_encoder:
            edge_hidden = block(edge_hidden, segment_reset_mask=role_reset_mask)

        byte_surprisal, byte_pc_loss = self._compute_byte_surprisal(edge_hidden, token_ids)
        patch_surprisal = self._gather_patch_surprisal(byte_surprisal, plan)

        gather_index = plan.patch_end_indices.unsqueeze(-1).expand(-1, -1, self.edge_dimension)
        patch_edge_states = torch.gather(edge_hidden, dim=1, index=gather_index)
        trunk_hidden = self.edge_to_trunk(patch_edge_states)
        trunk_hidden = trunk_hidden * plan.patch_valid_mask.unsqueeze(-1).to(trunk_hidden.dtype)
        trunk_kinds = plan.patch_kind_ids
        trunk_surprisal = patch_surprisal

        visual_patch_count = 0
        if visual_images is not None and self.visual_cortex is not None:
            visual_patches = self.visual_cortex(visual_images).to(trunk_hidden.dtype)
            visual_patch_count = int(visual_patches.shape[1])
            visual_kinds = torch.full(
                (batch_size, visual_patch_count),
                8,
                dtype=torch.long,
                device=token_ids.device,
            )
            visual_surprisal = torch.zeros(
                (batch_size, visual_patch_count),
                dtype=torch.float32,
                device=token_ids.device,
            )
            trunk_hidden = torch.cat([visual_patches, trunk_hidden], dim=1)
            trunk_kinds = torch.cat([visual_kinds, trunk_kinds], dim=1)
            trunk_surprisal = torch.cat([visual_surprisal, trunk_surprisal], dim=1)

        doors = self._compute_role_doors(trunk_kinds)
        write_gate = doors["write_gate"]
        source_log_bias = doors["source_log_bias"]

        active_passes = self.config.repeat_passes if pass_count is None else max(1, int(pass_count))
        exit_lambdas: list[torch.Tensor] = []
        for pass_index in range(active_passes):
            lora_index = min(pass_index, max(0, self.config.repeat_passes - 1))
            for block in self.trunk_blocks:
                if isinstance(block.mixer, GatedDeltaNetLayer):
                    trunk_hidden = block(
                        trunk_hidden,
                        pass_index=lora_index,
                        write_modulation=write_gate,
                    )
                else:
                    trunk_hidden = block(
                        trunk_hidden,
                        pass_index=lora_index,
                        source_log_bias=source_log_bias,
                    )
            normed_pass = self.trunk_norm(trunk_hidden)
            gate_features = torch.cat(
                [normed_pass.float(), trunk_surprisal.unsqueeze(-1)], dim=-1
            )
            exit_lambdas.append(torch.sigmoid(self.exit_gate(gate_features)).squeeze(-1))

        trunk_final = self.trunk_norm(trunk_hidden)
        text_trunk = trunk_final[:, visual_patch_count:, :]
        projected_trunk = self.trunk_to_edge(text_trunk)

        byte_gather = plan.byte_to_patch_index.unsqueeze(-1).expand(-1, -1, self.edge_dimension)
        aligned_trunk = torch.gather(projected_trunk, dim=1, index=byte_gather)
        aligned_trunk = aligned_trunk * plan.byte_has_trunk_mask.unsqueeze(-1).to(aligned_trunk.dtype)

        decoder_hidden = edge_hidden + aligned_trunk
        for block in self.edge_decoder:
            decoder_hidden = block(decoder_hidden, segment_reset_mask=None)
        decoder_hidden = self.decoder_norm(decoder_hidden)
        logits = _softcap(self.lm_head(decoder_hidden), self.config.final_logit_softcap)

        if not return_aux:
            return logits
        mean_patches = plan.patch_valid_mask.float().sum(dim=1).mean().clamp_min(1.0)
        aux = {
            "byte_pc_loss": byte_pc_loss,
            "byte_surprisal": byte_surprisal,
            "patch_surprisal": patch_surprisal,
            "compression_ratio": torch.tensor(
                float(sequence_length), device=token_ids.device
            )
            / mean_patches,
            "exit_lambdas": torch.stack(exit_lambdas, dim=-1),
            **doors,
        }
        return logits, aux


def vnext_probe_config(vocab_size: int = MULTI_PARTY_VOCAB_SIZE) -> CognitiveCoreConfig:
    return CognitiveCoreConfig(
        vocab_size=vocab_size,
        model_dimension=256,
        ffn_dimension=768,
        physical_layer_count=4,
        repeat_passes=2,
        query_head_count=4,
        kv_head_count=1,
        head_dimension=64,
        deltanet_gate_rank=64,
        full_attention_interval=4,
        pass_lora_rank=8,
        monotone_slot_decay=True,
        tie_embeddings=False,
    )
