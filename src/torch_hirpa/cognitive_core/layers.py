"""Core neural building blocks for Path A (HIRPA v2) and Path B (3:1 Hybrid)."""

from __future__ import annotations

import math

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core.config import CognitiveCoreConfig


@dataclass
class DeltaNetLayerState:
    recurrent_state: torch.Tensor
    conv_state: torch.Tensor


@dataclass
class AttentionKVCache:
    keys: torch.Tensor
    values: torch.Tensor
    key_log_bias: torch.Tensor | None = None
    pinned_mask: torch.Tensor | None = None


@dataclass
class StreamingTelemetry:
    mean_surprise: float = 0.0
    deep_resonance: float = 0.0


def _load_fla_chunk_gated_delta_rule():
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except ImportError:
        return None
    return chunk_gated_delta_rule


_FLA_CHUNK_GATED_DELTA_RULE = _load_fla_chunk_gated_delta_rule()


class RMSNorm(nn.Module):
    def __init__(self, dimension: int, epsilon: float = 1e-6):
        super().__init__()
        self.epsilon = epsilon
        self.weight = nn.Parameter(torch.ones(dimension))

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        rms = tensor.pow(2).mean(dim=-1, keepdim=True).add(self.epsilon).sqrt()
        return tensor / rms * self.weight


class DenseSwiGLU(nn.Module):
    """Router-free 4-pole SwiGLU feed-forward block (Cale Laws 4 & 6)."""

    def __init__(self, model_dimension: int, ffn_dimension: int):
        super().__init__()
        self.gate_proj = nn.Linear(model_dimension, ffn_dimension, bias=False)
        self.up_proj = nn.Linear(model_dimension, ffn_dimension, bias=False)
        self.down_proj = nn.Linear(ffn_dimension, model_dimension, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class PassLoRA(nn.Module):
    """Tiny per-pass adapter differentiating repeated weight-shared passes."""

    def __init__(self, dimension: int, repeat_passes: int, rank: int):
        super().__init__()
        self.repeat_passes = repeat_passes
        self.rank = rank
        if repeat_passes > 1 and rank > 0:
            self.down_weights = nn.Parameter(
                torch.randn(repeat_passes, dimension, rank) * 0.02
            )
            self.up_weights = nn.Parameter(
                torch.zeros(repeat_passes, rank, dimension)
            )
        else:
            self.register_parameter("down_weights", None)
            self.register_parameter("up_weights", None)

    def forward(self, hidden: torch.Tensor, pass_index: int) -> torch.Tensor:
        if self.down_weights is None or self.up_weights is None:
            return torch.zeros_like(hidden)
        clamped_index = min(pass_index, self.repeat_passes - 1)
        projected = hidden @ self.down_weights[clamped_index]
        return projected @ self.up_weights[clamped_index]


def apply_rotary_embeddings(
    tensor: torch.Tensor, rope_theta: float
) -> torch.Tensor:
    """Apply RoPE along sequence dim on tensor shaped [B, H, T, d_h]."""
    _, _, sequence_length, head_dimension = tensor.shape
    half = head_dimension // 2
    if half == 0:
        return tensor
    positions = torch.arange(
        sequence_length, device=tensor.device, dtype=torch.float32
    )
    frequencies = 1.0 / (
        rope_theta
        ** (torch.arange(0, half, device=tensor.device, dtype=torch.float32) / half)
    )
    angles = torch.outer(positions, frequencies)
    cos_values = angles.cos().to(tensor.dtype).view(1, 1, sequence_length, half)
    sin_values = angles.sin().to(tensor.dtype).view(1, 1, sequence_length, half)
    even = tensor[..., :half]
    odd = tensor[..., half : 2 * half]
    rotated_even = even * cos_values - odd * sin_values
    rotated_odd = even * sin_values + odd * cos_values
    if 2 * half == head_dimension:
        return torch.cat([rotated_even, rotated_odd], dim=-1)
    return torch.cat([rotated_even, rotated_odd, tensor[..., 2 * half :]], dim=-1)


class GatedDeltaNetLayer(nn.Module):
    """Exact Gated DeltaNet recurrent matrix-memory layer.

    Replaces HIRPA's un-erased additive Hebbian outer product with the
    delta-rule overwrite:
        S_t = alpha_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * k_t v_t^T
        o_t = RMSNorm(S_t^T q_t) * sigmoid(z_up(z_down(x_t)))
    Low-rank output gate (`r_z`) follows Cale Law 3 (`DN_z_r192`).
    """

    def __init__(self, config: CognitiveCoreConfig):
        super().__init__()
        self.model_dimension = config.model_dimension
        self.head_count = config.query_head_count
        self.head_dimension = config.head_dimension
        self.inner_dimension = self.head_count * self.head_dimension
        self.conv_kernel = config.deltanet_conv_kernel
        self.monotone_slot_decay = config.monotone_slot_decay

        self.qkv_proj = nn.Linear(
            self.model_dimension, 3 * self.inner_dimension, bias=False
        )
        self.conv = nn.Conv1d(
            3 * self.inner_dimension,
            3 * self.inner_dimension,
            kernel_size=self.conv_kernel,
            groups=3 * self.inner_dimension,
            bias=True,
        )
        self.a_proj = nn.Linear(self.model_dimension, self.head_count, bias=True)
        self.b_proj = nn.Linear(self.model_dimension, self.head_count, bias=True)
        if self.head_count > 1:
            decay_scales = torch.logspace(
                math.log10(2.0), math.log10(0.05), self.head_count
            )
        else:
            decay_scales = torch.full((1,), 0.5)
        if self.monotone_slot_decay:
            # Reverse cumulative softplus enforces rate_0 >= ... >= rate_{H-1} > 0
            # so retention alpha_0 <= ... <= alpha_{H-1} stays strictly ordered.
            steps = torch.empty_like(decay_scales)
            steps[-1] = decay_scales[-1]
            if self.head_count > 1:
                steps[:-1] = decay_scales[:-1] - decay_scales[1:]
            raw_steps = torch.log(torch.expm1(steps.clamp_min(1e-4)))
            self.decay_step_raw = nn.Parameter(raw_steps)
            self.register_parameter("a_log", None)
        else:
            self.a_log = nn.Parameter(torch.log(decay_scales))
            self.register_parameter("decay_step_raw", None)
        self.z_down = nn.Linear(
            self.model_dimension, config.deltanet_gate_rank, bias=False
        )
        self.z_up = nn.Linear(
            config.deltanet_gate_rank, self.inner_dimension, bias=False
        )
        self.head_norm = RMSNorm(self.head_dimension, epsilon=config.rms_norm_epsilon)
        self.out_proj = nn.Linear(
            self.inner_dimension, self.model_dimension, bias=False
        )

    def _forward_sequential(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, _, _ = query.shape
        if initial_state is None:
            state = torch.zeros(
                batch_size,
                self.head_count,
                self.head_dimension,
                self.head_dimension,
                device=query.device,
                dtype=query.dtype,
            )
        else:
            state = initial_state

        outputs: list[torch.Tensor] = []
        for step in range(sequence_length):
            q_t = query[:, step].unsqueeze(-1)
            k_t = key[:, step].unsqueeze(-1)
            v_t = value[:, step]
            alpha_t = alpha[:, step].unsqueeze(-1).unsqueeze(-1)
            beta_t = beta[:, step].unsqueeze(-1).unsqueeze(-1)

            predicted_v = (state.transpose(-1, -2) @ k_t).squeeze(-1)
            error_v = v_t - predicted_v
            delta_outer = k_t @ error_v.unsqueeze(-2)
            state = alpha_t * (state + beta_t * delta_outer)
            read_t = (state.transpose(-1, -2) @ q_t).squeeze(-1)
            outputs.append(read_t)
        return torch.stack(outputs, dim=1), state

    def _forward_chunkwise(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
        chunk_size: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact WY chunkwise parallel form of the gated delta-rule recurrence."""
        batch_size, sequence_length, head_count, head_dim = query.shape
        compute_dtype = torch.float32
        remainder = sequence_length % chunk_size
        pad_length = (chunk_size - remainder) % chunk_size
        if pad_length > 0:
            q_pad = F.pad(query, (0, 0, 0, 0, 0, pad_length)).to(compute_dtype)
            k_pad = F.pad(key, (0, 0, 0, 0, 0, pad_length)).to(compute_dtype)
            v_pad = F.pad(value, (0, 0, 0, 0, 0, pad_length)).to(compute_dtype)
            alpha_pad = F.pad(alpha, (0, 0, 0, pad_length), value=1.0).to(compute_dtype)
            beta_pad = F.pad(beta, (0, 0, 0, pad_length), value=0.0).to(compute_dtype)
        else:
            q_pad = query.to(compute_dtype)
            k_pad = key.to(compute_dtype)
            v_pad = value.to(compute_dtype)
            alpha_pad = alpha.to(compute_dtype)
            beta_pad = beta.to(compute_dtype)

        padded_length = sequence_length + pad_length
        chunk_count = padded_length // chunk_size
        # [B, C_num, H, C, D]
        q_c = q_pad.view(batch_size, chunk_count, chunk_size, head_count, head_dim).permute(0, 1, 3, 2, 4)
        k_c = k_pad.view(batch_size, chunk_count, chunk_size, head_count, head_dim).permute(0, 1, 3, 2, 4)
        v_c = v_pad.view(batch_size, chunk_count, chunk_size, head_count, head_dim).permute(0, 1, 3, 2, 4)
        a_c = alpha_pad.view(batch_size, chunk_count, chunk_size, head_count).permute(0, 1, 3, 2)
        b_c = beta_pad.view(batch_size, chunk_count, chunk_size, head_count).permute(0, 1, 3, 2)

        log_alpha = torch.log(a_c.clamp_min(1e-6))
        cum_log_alpha = torch.cumsum(log_alpha, dim=-1)  # G_i
        prev_cum_log_alpha = cum_log_alpha - log_alpha   # G_{i-1}

        strict_lower = torch.tril(
            torch.ones(chunk_size, chunk_size, device=query.device, dtype=torch.bool),
            diagonal=-1,
        )
        causal_mask = torch.tril(
            torch.ones(chunk_size, chunk_size, device=query.device, dtype=torch.bool),
            diagonal=0,
        )

        # G_{i-1} - G_{j-1} <= 0 for j < i
        diff_prev = (prev_cum_log_alpha.unsqueeze(-1) - prev_cum_log_alpha.unsqueeze(-2)).clamp(max=0.0)
        decay_prev = torch.where(strict_lower, torch.exp(diff_prev), torch.zeros_like(diff_prev))
        kk = k_c @ k_c.transpose(-1, -2)
        unit_lower = torch.eye(chunk_size, device=query.device, dtype=compute_dtype) + (
            kk * decay_prev * b_c.unsqueeze(-2)
        )

        exp_prev = torch.exp(prev_cum_log_alpha)
        exp_curr = torch.exp(cum_log_alpha)
        rhs_v = v_c
        rhs_k = k_c * exp_prev.unsqueeze(-1)
        solved = torch.linalg.solve_triangular(
            unit_lower,
            torch.cat([rhs_v, rhs_k], dim=-1),
            upper=False,
            unitriangular=True,
        )
        u_mat, w_mat = solved.split(head_dim, dim=-1)

        # G_i - G_{j-1} <= 0 for j <= i
        diff_out = (cum_log_alpha.unsqueeze(-1) - prev_cum_log_alpha.unsqueeze(-2)).clamp(max=0.0)
        decay_out = torch.where(causal_mask, torch.exp(diff_out), torch.zeros_like(diff_out))
        qk_causal = (q_c @ k_c.transpose(-1, -2)) * decay_out * b_c.unsqueeze(-2)

        # End-of-chunk decay weights: exp(G_{C-1} - G_{j-1}) * beta_j
        end_log_alpha = cum_log_alpha[..., -1:]
        end_decay = torch.exp((end_log_alpha - prev_cum_log_alpha).clamp(max=0.0)) * b_c
        k_end = k_c * end_decay.unsqueeze(-1)
        chunk_decay = torch.exp(end_log_alpha).unsqueeze(-1)  # [B, C_num, H, 1, 1]

        if initial_state is None:
            state = torch.zeros(
                batch_size, head_count, head_dim, head_dim,
                device=query.device, dtype=compute_dtype,
            )
        else:
            state = initial_state.to(compute_dtype)

        chunk_outputs: list[torch.Tensor] = []
        for chunk_index in range(chunk_count):
            u_chunk = u_mat[:, chunk_index] - w_mat[:, chunk_index] @ state
            inter = (q_c[:, chunk_index] * exp_curr[:, chunk_index].unsqueeze(-1)) @ state
            intra = qk_causal[:, chunk_index] @ u_chunk
            chunk_outputs.append(inter + intra)
            state = chunk_decay[:, chunk_index] * state + k_end[:, chunk_index].transpose(-1, -2) @ u_chunk

        merged = torch.cat(chunk_outputs, dim=2)  # [B, H, T_pad, D]
        output = merged[:, :, :sequence_length, :].permute(0, 2, 1, 3).contiguous()
        return output.to(query.dtype), state.to(query.dtype)

    def _compute_decay_scales(self) -> torch.Tensor:
        if self.monotone_slot_decay:
            decay_steps = F.softplus(self.decay_step_raw) + 1e-4
            return torch.flip(
                torch.cumsum(torch.flip(decay_steps, dims=[0]), dim=0), dims=[0]
            )
        return torch.exp(self.a_log)

    def _apply_alpha_washout_protection(
        self,
        log_alpha: torch.Tensor,
        write_modulation: torch.Tensor | None,
    ) -> torch.Tensor:
        if write_modulation is None:
            return log_alpha
        head_gamma = torch.linspace(
            1.0,
            0.0,
            self.head_count,
            device=log_alpha.device,
            dtype=log_alpha.dtype,
        ).view(1, 1, -1)
        scale = head_gamma + (1.0 - head_gamma) * write_modulation.to(log_alpha.dtype)
        return log_alpha * scale

    def _forward_sequential_with_telemetry(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, StreamingTelemetry]:
        batch_size, sequence_length, _, _ = query.shape
        compute_dtype = torch.float32
        query_f = query.to(compute_dtype)
        key_f = key.to(compute_dtype)
        value_f = value.to(compute_dtype)
        alpha_f = alpha.to(compute_dtype)
        beta_f = beta.to(compute_dtype)

        if initial_state is None:
            state = torch.zeros(
                batch_size,
                self.head_count,
                self.head_dimension,
                self.head_dimension,
                device=query.device,
                dtype=compute_dtype,
            )
        else:
            state = initial_state.to(device=query.device, dtype=compute_dtype)

        outputs: list[torch.Tensor] = []
        surprise_sum = 0.0
        resonance_sum = 0.0
        for step in range(sequence_length):
            q_t = query_f[:, step].unsqueeze(-1)
            k_t = key_f[:, step].unsqueeze(-1)
            v_t = value_f[:, step]
            alpha_t = alpha_f[:, step].unsqueeze(-1).unsqueeze(-1)
            beta_t = beta_f[:, step].unsqueeze(-1).unsqueeze(-1)

            predicted_v = (state.transpose(-1, -2) @ k_t).squeeze(-1)
            error_v = v_t - predicted_v
            surprise_sum += float(error_v.norm(dim=-1).mean().item())
            deep_pred = predicted_v[:, -1, :]
            deep_target = v_t[:, -1, :]
            denom = (deep_pred.norm(dim=-1) * deep_target.norm(dim=-1)).clamp_min(1e-6)
            resonance_sum += float(((deep_pred * deep_target).sum(dim=-1) / denom).mean().item())

            delta_outer = k_t @ error_v.unsqueeze(-2)
            state = alpha_t * (state + beta_t * delta_outer)
            read_t = (state.transpose(-1, -2) @ q_t).squeeze(-1)
            outputs.append(read_t)

        steps = float(max(1, sequence_length))
        telemetry = StreamingTelemetry(
            mean_surprise=surprise_sum / steps,
            deep_resonance=resonance_sum / steps,
        )
        return torch.stack(outputs, dim=1).to(query.dtype), state, telemetry

    def forward_streaming(
        self,
        hidden: torch.Tensor,
        write_modulation: torch.Tensor | None = None,
        layer_state: DeltaNetLayerState | None = None,
        alpha_washout_protection: bool = False,
    ) -> tuple[torch.Tensor, DeltaNetLayerState, StreamingTelemetry]:
        batch_size, sequence_length, _ = hidden.shape
        qkv_raw = self.qkv_proj(hidden).transpose(1, 2)
        pad_width = self.conv_kernel - 1
        if layer_state is None:
            conv_prefix = torch.zeros(
                batch_size,
                qkv_raw.shape[1],
                pad_width,
                device=hidden.device,
                dtype=qkv_raw.dtype,
            )
            previous_state = None
        else:
            conv_prefix = layer_state.conv_state.to(device=hidden.device, dtype=qkv_raw.dtype)
            previous_state = layer_state.recurrent_state

        qkv_padded = torch.cat([conv_prefix, qkv_raw], dim=2)
        next_conv_state = qkv_padded[:, :, -pad_width:].detach().to(torch.float32)
        qkv = F.silu(self.conv(qkv_padded)).transpose(1, 2)
        query, key, value = qkv.split(self.inner_dimension, dim=-1)

        query = F.normalize(
            query.view(batch_size, sequence_length, self.head_count, self.head_dimension),
            dim=-1,
        )
        key = F.normalize(
            key.view(batch_size, sequence_length, self.head_count, self.head_dimension),
            dim=-1,
        )
        value = value.view(batch_size, sequence_length, self.head_count, self.head_dimension)

        a_logits = self.a_proj(hidden)
        b_logits = self.b_proj(hidden)
        decay_scales = self._compute_decay_scales()
        log_alpha = -decay_scales.view(1, 1, -1) * F.softplus(a_logits)
        if alpha_washout_protection:
            log_alpha = self._apply_alpha_washout_protection(log_alpha, write_modulation)
        alpha = torch.exp(log_alpha)
        beta = torch.sigmoid(b_logits)
        if write_modulation is not None:
            beta = beta * write_modulation

        stacked, next_state, telemetry = self._forward_sequential_with_telemetry(
            query, key, value, alpha, beta, previous_state
        )
        normed = self.head_norm(stacked).reshape(batch_size, sequence_length, self.inner_dimension)
        gate = torch.sigmoid(self.z_up(self.z_down(hidden)))
        new_layer_state = DeltaNetLayerState(
            recurrent_state=next_state.detach().to(torch.float32),
            conv_state=next_conv_state,
        )
        return self.out_proj(normed * gate), new_layer_state, telemetry

    def forward(
        self,
        hidden: torch.Tensor,
        write_modulation: torch.Tensor | None = None,
        control_delta_a: torch.Tensor | None = None,
        control_delta_b: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        alpha_washout_protection: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, _ = hidden.shape
        qkv = self.qkv_proj(hidden).transpose(1, 2)
        qkv = F.pad(qkv, (self.conv_kernel - 1, 0))
        qkv = F.silu(self.conv(qkv)).transpose(1, 2)
        query, key, value = qkv.split(self.inner_dimension, dim=-1)

        query = query.view(batch_size, sequence_length, self.head_count, self.head_dimension)
        key = key.view(batch_size, sequence_length, self.head_count, self.head_dimension)
        value = value.view(batch_size, sequence_length, self.head_count, self.head_dimension)
        query = F.normalize(query, dim=-1)
        key = F.normalize(key, dim=-1)

        a_logits = self.a_proj(hidden)
        b_logits = self.b_proj(hidden)
        if control_delta_a is not None:
            a_logits = a_logits + control_delta_a
        if control_delta_b is not None:
            b_logits = b_logits + control_delta_b

        decay_scales = self._compute_decay_scales()
        log_alpha = -decay_scales.view(1, 1, -1) * F.softplus(a_logits)
        if alpha_washout_protection:
            log_alpha = self._apply_alpha_washout_protection(log_alpha, write_modulation)
        alpha = torch.exp(log_alpha)
        beta = torch.sigmoid(b_logits)
        if write_modulation is not None:
            beta = beta * write_modulation

        fla_dtype = (
            query.dtype
            if query.dtype in (torch.bfloat16, torch.float16)
            else (
                torch.get_autocast_dtype("cuda")
                if hidden.is_cuda and torch.is_autocast_enabled("cuda")
                else None
            )
        )
        if (
            sequence_length >= 16
            and hidden.is_cuda
            and fla_dtype in (torch.bfloat16, torch.float16)
            and _FLA_CHUNK_GATED_DELTA_RULE is not None
        ):
            # Cast after RMSNorm/conv/normalize so autocast never drops FLA to Python fallback.
            scaled_value = (value * alpha.unsqueeze(-1)).to(fla_dtype)
            stacked, state = _FLA_CHUNK_GATED_DELTA_RULE(
                query.to(fla_dtype),
                key.to(fla_dtype),
                scaled_value,
                log_alpha.float(),
                beta.float(),
                scale=1.0,
                initial_state=initial_state,
                output_final_state=True,
            )
            stacked = stacked.to(hidden.dtype)
        elif sequence_length >= 16:
            stacked, state = self._forward_chunkwise(
                query, key, value, alpha, beta, initial_state, chunk_size=32
            )
        else:
            stacked, state = self._forward_sequential(
                query, key, value, alpha, beta, initial_state
            )

        normed = self.head_norm(stacked).reshape(batch_size, sequence_length, self.inner_dimension)
        gate = torch.sigmoid(self.z_up(self.z_down(hidden)))
        return self.out_proj(normed * gate), state


class GroupedQueryAttentionLayer(nn.Module):
    """Unified GQA supporting SWA+RoPE (local) and NoPE FullAttn (global copy)."""

    def __init__(
        self,
        config: CognitiveCoreConfig,
        sliding_window: int | None,
        use_rope: bool,
    ):
        super().__init__()
        self.model_dimension = config.model_dimension
        self.query_head_count = config.query_head_count
        self.kv_head_count = config.kv_head_count
        self.head_dimension = config.head_dimension
        self.sliding_window = sliding_window
        self.use_rope = use_rope
        self.rope_theta = config.rope_theta
        self.group_repeat = self.query_head_count // self.kv_head_count

        query_width = self.query_head_count * self.head_dimension
        kv_width = self.kv_head_count * self.head_dimension
        self.q_proj = nn.Linear(self.model_dimension, query_width, bias=False)
        self.k_proj = nn.Linear(self.model_dimension, kv_width, bias=False)
        self.v_proj = nn.Linear(self.model_dimension, kv_width, bias=False)
        self.o_proj = nn.Linear(query_width, self.model_dimension, bias=False)

    def _build_mask(
        self, sequence_length: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor | None:
        if self.sliding_window is None or sequence_length <= self.sliding_window:
            return None
        positions = torch.arange(sequence_length, device=device)
        distance = positions.unsqueeze(1) - positions.unsqueeze(0)
        allowed = (distance >= 0) & (distance < self.sliding_window)
        mask = torch.zeros(sequence_length, sequence_length, device=device, dtype=dtype)
        return mask.masked_fill(~allowed, float("-inf"))

    def _compact_three_lane_kv(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        key_log_bias: torch.Tensor | None,
        pinned_mask: torch.Tensor | None,
        sink_tokens: int,
        obs_pin_capacity: int,
        local_ring_capacity: int,
    ) -> AttentionKVCache:
        total_length = keys.shape[2]
        max_length = sink_tokens + obs_pin_capacity + local_ring_capacity
        if total_length <= max_length:
            return AttentionKVCache(
                keys=keys.detach(),
                values=values.detach(),
                key_log_bias=key_log_bias.detach() if key_log_bias is not None else None,
                pinned_mask=pinned_mask.detach() if pinned_mask is not None else None,
            )

        sink_end = min(sink_tokens, total_length)
        local_start = max(sink_end, total_length - local_ring_capacity)
        middle_indices: list[int] = []
        if obs_pin_capacity > 0 and pinned_mask is not None and local_start > sink_end:
            middle_pinned = pinned_mask[0, sink_end:local_start].nonzero(as_tuple=False).flatten()
            if middle_pinned.numel() > 0:
                selected = middle_pinned[-obs_pin_capacity:] + sink_end
                middle_indices = [int(item) for item in selected.tolist()]

        keep_indices = (
            list(range(sink_end))
            + middle_indices
            + list(range(local_start, total_length))
        )
        index_tensor = torch.tensor(keep_indices, dtype=torch.long, device=keys.device)
        return AttentionKVCache(
            keys=keys.index_select(2, index_tensor).detach(),
            values=values.index_select(2, index_tensor).detach(),
            key_log_bias=(
                key_log_bias.index_select(1, index_tensor).detach()
                if key_log_bias is not None
                else None
            ),
            pinned_mask=(
                pinned_mask.index_select(1, index_tensor).detach()
                if pinned_mask is not None
                else None
            ),
        )

    def forward_streaming(
        self,
        hidden: torch.Tensor,
        kv_cache: AttentionKVCache | None = None,
        source_log_bias: torch.Tensor | None = None,
        obs_mask: torch.Tensor | None = None,
        sink_tokens: int = 16,
        obs_pin_capacity: int = 128,
        local_ring_capacity: int = 512,
    ) -> tuple[torch.Tensor, AttentionKVCache]:
        batch_size, sequence_length, _ = hidden.shape
        query = self.q_proj(hidden).view(
            batch_size, sequence_length, self.query_head_count, self.head_dimension
        ).transpose(1, 2)
        new_keys = self.k_proj(hidden).view(
            batch_size, sequence_length, self.kv_head_count, self.head_dimension
        ).transpose(1, 2)
        new_values = self.v_proj(hidden).view(
            batch_size, sequence_length, self.kv_head_count, self.head_dimension
        ).transpose(1, 2)

        past_length = 0 if kv_cache is None else int(kv_cache.keys.shape[2])
        if self.use_rope:
            positions = torch.arange(
                past_length,
                past_length + sequence_length,
                device=hidden.device,
                dtype=query.dtype,
            )
            half = self.head_dimension // 2
            inverse_freq = 1.0 / (
                self.rope_theta
                ** (torch.arange(0, half, device=hidden.device, dtype=query.dtype) / half)
            )
            angles = torch.outer(positions, inverse_freq)
            cos = angles.cos().view(1, 1, sequence_length, half)
            sin = angles.sin().view(1, 1, sequence_length, half)
            q_even, q_odd = query[..., :half], query[..., half:]
            k_even, k_odd = new_keys[..., :half], new_keys[..., half:]
            query = torch.cat([q_even * cos - q_odd * sin, q_even * sin + q_odd * cos], dim=-1)
            new_keys = torch.cat([k_even * cos - k_odd * sin, k_even * sin + k_odd * cos], dim=-1)

        new_bias = (
            source_log_bias.squeeze(-1).to(query.dtype)
            if source_log_bias is not None
            else None
        )
        new_pinned = (
            obs_mask.to(dtype=torch.bool, device=hidden.device)
            if obs_mask is not None
            else torch.zeros(batch_size, sequence_length, dtype=torch.bool, device=hidden.device)
        )

        if kv_cache is not None:
            keys = torch.cat([kv_cache.keys.to(new_keys.dtype), new_keys], dim=2)
            values = torch.cat([kv_cache.values.to(new_values.dtype), new_values], dim=2)
            if new_bias is not None and kv_cache.key_log_bias is not None:
                key_log_bias = torch.cat(
                    [kv_cache.key_log_bias.to(new_bias.dtype), new_bias], dim=1
                )
            else:
                key_log_bias = new_bias
            if kv_cache.pinned_mask is not None:
                pinned_mask = torch.cat([kv_cache.pinned_mask, new_pinned], dim=1)
            else:
                pinned_mask = new_pinned
        else:
            keys = new_keys
            values = new_values
            key_log_bias = new_bias
            pinned_mask = new_pinned

        total_length = int(keys.shape[2])
        expanded_keys = (
            keys.repeat_interleave(self.group_repeat, dim=1) if self.group_repeat > 1 else keys
        )
        expanded_values = (
            values.repeat_interleave(self.group_repeat, dim=1) if self.group_repeat > 1 else values
        )

        query_positions = torch.arange(
            past_length, past_length + sequence_length, device=hidden.device
        ).unsqueeze(1)
        key_positions = torch.arange(total_length, device=hidden.device).unsqueeze(0)
        allowed = key_positions <= query_positions
        if self.sliding_window is not None:
            allowed = allowed & ((query_positions - key_positions) < self.sliding_window)
        base_mask = torch.zeros(
            sequence_length, total_length, device=hidden.device, dtype=query.dtype
        ).masked_fill(~allowed, float("-inf"))

        if key_log_bias is not None:
            combined_mask = (base_mask.unsqueeze(0) + key_log_bias.unsqueeze(1)).unsqueeze(1)
        else:
            combined_mask = base_mask.unsqueeze(0).unsqueeze(0)

        attended = F.scaled_dot_product_attention(
            query, expanded_keys, expanded_values, attn_mask=combined_mask
        )
        merged = attended.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, self.query_head_count * self.head_dimension
        )
        next_cache = self._compact_three_lane_kv(
            keys=keys,
            values=values,
            key_log_bias=key_log_bias,
            pinned_mask=pinned_mask,
            sink_tokens=sink_tokens,
            obs_pin_capacity=obs_pin_capacity,
            local_ring_capacity=local_ring_capacity,
        )
        return self.o_proj(merged), next_cache

    def forward(
        self,
        hidden: torch.Tensor,
        copy_modulation: torch.Tensor | None = None,
        source_gate: torch.Tensor | None = None,
        source_log_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, sequence_length, _ = hidden.shape
        query = self.q_proj(hidden).view(
            batch_size, sequence_length, self.query_head_count, self.head_dimension
        ).transpose(1, 2)
        key = self.k_proj(hidden).view(
            batch_size, sequence_length, self.kv_head_count, self.head_dimension
        ).transpose(1, 2)
        value = self.v_proj(hidden).view(
            batch_size, sequence_length, self.kv_head_count, self.head_dimension
        ).transpose(1, 2)

        if self.use_rope:
            query = apply_rotary_embeddings(query, self.rope_theta)
            key = apply_rotary_embeddings(key, self.rope_theta)

        if self.group_repeat > 1:
            key = key.repeat_interleave(self.group_repeat, dim=1)
            value = value.repeat_interleave(self.group_repeat, dim=1)

        mask = self._build_mask(sequence_length, hidden.device, query.dtype)
        if source_log_bias is not None or source_gate is not None:
            causal = torch.tril(
                torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=hidden.device)
            )
            base_mask = (
                torch.zeros(sequence_length, sequence_length, device=hidden.device, dtype=query.dtype)
                .masked_fill(~causal, float("-inf"))
                .unsqueeze(0)
                if mask is None
                else mask.unsqueeze(0)
            )
            raw_log_bias = (
                source_log_bias
                if source_log_bias is not None
                else torch.log(source_gate.clamp_min(1e-4))
            )
            key_log_bias = raw_log_bias.squeeze(-1).to(query.dtype)
            combined_mask = (base_mask + key_log_bias.unsqueeze(1)).unsqueeze(1)
            attended = F.scaled_dot_product_attention(query, key, value, attn_mask=combined_mask)
        elif mask is None:
            attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        else:
            attended = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)

        merged = attended.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, self.query_head_count * self.head_dimension
        )
        output = self.o_proj(merged)
        if copy_modulation is not None:
            output = output * copy_modulation
        return output


class HybridBlock(nn.Module):
    """One residual block: (GatedDeltaNet or SWA or NoPE-FA) + DenseSwiGLU."""

    def __init__(self, config: CognitiveCoreConfig, is_full_attention: bool):
        super().__init__()
        self.is_full_attention = is_full_attention
        self.mixer_kind = "full_attention" if is_full_attention else config.local_mixer
        self.norm_mixer = RMSNorm(config.model_dimension, epsilon=config.rms_norm_epsilon)
        self.norm_ffn = RMSNorm(config.model_dimension, epsilon=config.rms_norm_epsilon)
        self.ffn = DenseSwiGLU(config.model_dimension, config.ffn_dimension)
        self.pass_lora_mixer = PassLoRA(
            config.model_dimension, config.repeat_passes, config.pass_lora_rank
        )
        self.pass_lora_ffn = PassLoRA(
            config.model_dimension, config.repeat_passes, config.pass_lora_rank
        )

        if is_full_attention:
            self.mixer: nn.Module = GroupedQueryAttentionLayer(
                config, sliding_window=None, use_rope=config.full_attention_use_rope
            )
        elif config.local_mixer == "swa":
            self.mixer = GroupedQueryAttentionLayer(
                config, sliding_window=config.sliding_window, use_rope=True
            )
        else:
            self.mixer = GatedDeltaNetLayer(config)

    def forward(
        self,
        hidden: torch.Tensor,
        pass_index: int = 0,
        write_modulation: torch.Tensor | None = None,
        copy_modulation: torch.Tensor | None = None,
        control_delta_a: torch.Tensor | None = None,
        control_delta_b: torch.Tensor | None = None,
        source_gate: torch.Tensor | None = None,
        source_log_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normed = self.norm_mixer(hidden)
        if isinstance(self.mixer, GatedDeltaNetLayer):
            mixed, _state = self.mixer(
                normed,
                write_modulation=write_modulation,
                control_delta_a=control_delta_a,
                control_delta_b=control_delta_b,
            )
        else:
            mixed = self.mixer(
                normed,
                copy_modulation=copy_modulation if self.is_full_attention else None,
                source_gate=source_gate if self.is_full_attention else None,
                source_log_bias=source_log_bias if self.is_full_attention else None,
            )
        hidden = hidden + mixed + self.pass_lora_mixer(normed, pass_index)

        normed_ffn = self.norm_ffn(hidden)
        hidden = hidden + self.ffn(normed_ffn) + self.pass_lora_ffn(normed_ffn, pass_index)
        return hidden


class HyperConnectionLanes(nn.Module):
    """Non-negative multi-lane residual mixer (Cale Law 7, HC=2)."""

    def __init__(self, model_dimension: int, lane_count: int):
        super().__init__()
        self.lane_count = lane_count
        self.mix_proj = nn.Linear(model_dimension * lane_count, lane_count * lane_count)
        nn.init.zeros_(self.mix_proj.weight)
        nn.init.zeros_(self.mix_proj.bias)

    def mix(self, lanes: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, lane_count, dimension = lanes.shape
        flattened = lanes.reshape(batch_size, sequence_length, lane_count * dimension)
        raw = self.mix_proj(flattened).view(
            batch_size, sequence_length, lane_count, lane_count
        )
        weights = F.softmax(raw, dim=-1)
        return torch.einsum("btij,btjd->btid", weights, lanes)
