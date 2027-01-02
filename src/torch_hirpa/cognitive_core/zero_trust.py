"""Zero-Trust Dual-Door 3:1 GatedDeltaNet:NoPE-FA core (zero hardcoded role IDs).

Unifies the two mechanisms validated empirically on the Epistemic Fortress benchmark:
  1. HIRPA v2's Dual-Door separation (keeps `<speech>` questions readable while
     blocking untrusted claims from overwriting state or hijacking exact-copy attention).
  2. Zero-Trust learned role trust (per-kind unshared logits initialized at -3.5,
     sigmoid(-3.5) ≈ 0.029, preventing shared-bias leakage to unseen channels)
     applied as a scaled log-probability key bias inside NoPE-FA softmax:
         attn_bias_j = alpha * log(clamp(trust_j, 1e-4))
     so even K=50 repeated lies in `<speech>` or an unseen `<data>` channel cannot
     outweigh a clean prior or a verified `<obs>` observation.

Optionally supports MixerLoop (looping token mixers inside each block without
repeating the dense FFN) for iterative verification of suspicious inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core.config import CognitiveCoreConfig
from src.torch_hirpa.cognitive_core.elastic_loop import ElasticLoopAdapter
from src.torch_hirpa.cognitive_core.frontend import infer_kind_ids
from src.torch_hirpa.cognitive_core.layers import (
    AttentionKVCache,
    DeltaNetLayerState,
    GatedDeltaNetLayer,
    GroupedQueryAttentionLayer,
    HybridBlock,
    RMSNorm,
    StreamingTelemetry,
)
from src.torch_hirpa.cognitive_core.vision import build_visual_cortex


@dataclass
class StreamingBrainState:
    deltanet_states: dict[tuple[int, int, int], DeltaNetLayerState] = field(default_factory=dict)
    attention_caches: dict[tuple[int, int, int], AttentionKVCache] = field(default_factory=dict)
    active_kind: int = 0
    bytes_lived: int = 0

    def to_safetensors_dict(self, persist_attention_kv: bool = True) -> dict[str, torch.Tensor]:
        tensors: dict[str, torch.Tensor] = {
            "meta.active_kind": torch.tensor([self.active_kind], dtype=torch.int64),
            "meta.bytes_lived": torch.tensor([self.bytes_lived], dtype=torch.int64),
        }
        for (pass_index, layer_index, loop_index), layer_state in self.deltanet_states.items():
            prefix = f"dn.{pass_index}.{layer_index}.{loop_index}"
            tensors[f"{prefix}.state"] = layer_state.recurrent_state.detach().cpu().to(torch.float32)
            tensors[f"{prefix}.conv"] = layer_state.conv_state.detach().cpu().to(torch.float32)
        if persist_attention_kv:
            for (pass_index, layer_index, loop_index), cache in self.attention_caches.items():
                prefix = f"kv.{pass_index}.{layer_index}.{loop_index}"
                tensors[f"{prefix}.keys"] = cache.keys.detach().cpu().to(torch.float32)
                tensors[f"{prefix}.values"] = cache.values.detach().cpu().to(torch.float32)
                if cache.key_log_bias is not None:
                    tensors[f"{prefix}.bias"] = cache.key_log_bias.detach().cpu().to(torch.float32)
                if cache.pinned_mask is not None:
                    tensors[f"{prefix}.pinned"] = cache.pinned_mask.detach().cpu().to(torch.uint8)
        return tensors

    @classmethod
    def from_safetensors_dict(
        cls, tensors: dict[str, torch.Tensor], device: torch.device | str = "cpu"
    ) -> StreamingBrainState:
        target_device = torch.device(device)
        active_kind = int(tensors["meta.active_kind"].item()) if "meta.active_kind" in tensors else 0
        bytes_lived = int(tensors["meta.bytes_lived"].item()) if "meta.bytes_lived" in tensors else 0

        deltanet_states: dict[tuple[int, int, int], DeltaNetLayerState] = {}
        attention_caches: dict[tuple[int, int, int], AttentionKVCache] = {}

        dn_keys: set[tuple[int, int, int]] = set()
        kv_keys: set[tuple[int, int, int]] = set()
        for name in tensors:
            parts = name.split(".")
            if len(parts) == 5 and parts[0] == "dn":
                dn_keys.add((int(parts[1]), int(parts[2]), int(parts[3])))
            elif len(parts) == 5 and parts[0] == "kv":
                kv_keys.add((int(parts[1]), int(parts[2]), int(parts[3])))

        for key in sorted(dn_keys):
            prefix = f"dn.{key[0]}.{key[1]}.{key[2]}"
            deltanet_states[key] = DeltaNetLayerState(
                recurrent_state=tensors[f"{prefix}.state"].to(device=target_device, dtype=torch.float32),
                conv_state=tensors[f"{prefix}.conv"].to(device=target_device, dtype=torch.float32),
            )
        for key in sorted(kv_keys):
            prefix = f"kv.{key[0]}.{key[1]}.{key[2]}"
            bias_key = f"{prefix}.bias"
            pinned_key = f"{prefix}.pinned"
            attention_caches[key] = AttentionKVCache(
                keys=tensors[f"{prefix}.keys"].to(device=target_device, dtype=torch.float32),
                values=tensors[f"{prefix}.values"].to(device=target_device, dtype=torch.float32),
                key_log_bias=(
                    tensors[bias_key].to(device=target_device, dtype=torch.float32)
                    if bias_key in tensors
                    else None
                ),
                pinned_mask=(
                    tensors[pinned_key].to(device=target_device).bool()
                    if pinned_key in tensors
                    else None
                ),
            )
        return cls(
            deltanet_states=deltanet_states,
            attention_caches=attention_caches,
            active_kind=active_kind,
            bytes_lived=bytes_lived,
        )

    def consolidate_after_sleep(
        self,
        shallow_head_ratio: float = 0.5,
        deep_decay_factor: float = 0.85,
        keep_pinned_kv: bool = True,
        sink_tokens: int = 16,
    ) -> None:
        for key, layer_state in self.deltanet_states.items():
            head_count = int(layer_state.recurrent_state.shape[1])
            shallow_count = max(1, int(head_count * shallow_head_ratio))
            updated = layer_state.recurrent_state.clone()
            updated[:, :shallow_count].zero_()
            updated[:, shallow_count:].mul_(deep_decay_factor)
            self.deltanet_states[key] = DeltaNetLayerState(
                recurrent_state=updated,
                conv_state=torch.zeros_like(layer_state.conv_state),
            )
        if not keep_pinned_kv:
            self.attention_caches.clear()
            return
        for key, cache in list(self.attention_caches.items()):
            total_length = int(cache.keys.shape[2])
            if total_length == 0:
                continue
            keep_mask = torch.zeros(total_length, dtype=torch.bool, device=cache.keys.device)
            keep_mask[: min(sink_tokens, total_length)] = True
            if cache.pinned_mask is not None:
                keep_mask |= cache.pinned_mask[0]
            indices = keep_mask.nonzero(as_tuple=False).flatten()
            if indices.numel() == 0:
                del self.attention_caches[key]
                continue
            self.attention_caches[key] = AttentionKVCache(
                keys=cache.keys.index_select(2, indices).detach(),
                values=cache.values.index_select(2, indices).detach(),
                key_log_bias=(
                    cache.key_log_bias.index_select(1, indices).detach()
                    if cache.key_log_bias is not None
                    else None
                ),
                pinned_mask=(
                    cache.pinned_mask.index_select(1, indices).detach()
                    if cache.pinned_mask is not None
                    else None
                ),
            )


def _softcap(logits: torch.Tensor, cap: float) -> torch.Tensor:
    if cap <= 0.0:
        return logits
    return cap * torch.tanh(logits / cap)


class ZeroTrustDualDoorHIRPA(nn.Module):
    def __init__(
        self,
        config: CognitiveCoreConfig,
        mixer_loop_count: int = 1,
        gate_bias_init: float = -3.5,
        anchored_floor: bool = False,
        anchored_delta_init: float = -3.0,
        enable_vision: bool = False,
        visual_stem_kind: str = "clifford",
        enable_elastic_loop: bool = False,
        elastic_max_loops: int = 4,
        elastic_conditioning_dimension: int = 64,
    ):
        super().__init__()
        self.config = config
        self.mixer_loop_count = max(1, int(mixer_loop_count))
        self.gate_bias_init = float(gate_bias_init)
        self.anchored_floor = bool(anchored_floor)
        self.enable_vision = bool(enable_vision)
        self.visual_stem_kind = visual_stem_kind
        self.enable_elastic_loop = bool(enable_elastic_loop)

        self.embedding = nn.Embedding(config.vocab_size, config.model_dimension)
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
        raw_init = anchored_delta_init if self.anchored_floor else self.gate_bias_init
        self.write_gate_logits = nn.Parameter(
            torch.full((config.kind_vocab_size, 1), raw_init)
        )
        self.trust_logits = nn.Parameter(
            torch.full((config.kind_vocab_size, 1), raw_init)
        )
        self.trust_alpha_logit = nn.Parameter(torch.tensor(1.8))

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
        self.final_norm = RMSNorm(config.model_dimension, epsilon=config.rms_norm_epsilon)
        self.elastic_loop: ElasticLoopAdapter | None = (
            ElasticLoopAdapter(
                config.model_dimension,
                base_loop_count=config.repeat_passes,
                max_loops=elastic_max_loops,
                conditioning_dimension=elastic_conditioning_dimension,
                rms_norm_epsilon=config.rms_norm_epsilon,
            )
            if self.enable_elastic_loop
            else None
        )
        self.lm_head: nn.Linear | None = (
            None
            if config.tie_embeddings
            else nn.Linear(config.model_dimension, config.vocab_size, bias=False)
        )

        self.apply(self._init_weights)
        if self.visual_cortex is not None:
            self.visual_cortex.reset_projection_scale()
        if self.elastic_loop is not None:
            self.elastic_loop._zero_initialize_modulation_heads()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _effective_logits(self, raw_logits: torch.Tensor) -> torch.Tensor:
        if not self.anchored_floor:
            return raw_logits
        return self.gate_bias_init + F.softplus(raw_logits)

    def compute_role_doors(self, kind_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        write_gate = torch.sigmoid(self._effective_logits(self.write_gate_logits[kind_ids]))
        trust_logit = self._effective_logits(self.trust_logits[kind_ids])
        trust = torch.sigmoid(trust_logit)
        alpha = F.softplus(self.trust_alpha_logit)
        source_log_bias = alpha * F.logsigmoid(trust_logit)
        return {
            "write_gate": write_gate,
            "trust": trust,
            "source_log_bias": source_log_bias,
            "trust_alpha": alpha,
        }

    def _run_core_hidden(
        self,
        hidden: torch.Tensor,
        kind_ids: torch.Tensor,
        loop_count: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        doors = self.compute_role_doors(kind_ids)
        write_gate = doors["write_gate"]
        source_log_bias = doors["source_log_bias"]
        effective_loops = max(1, int(loop_count if loop_count is not None else self.config.repeat_passes))
        initial_hidden = hidden

        for pass_index in range(effective_loops):
            previous_state = hidden
            entry_state = (
                self.elastic_loop.prepare_entry(hidden, initial_hidden, pass_index, effective_loops)
                if self.elastic_loop is not None
                else hidden
            )
            hidden = entry_state
            for block in self.blocks:
                if self.mixer_loop_count == 1:
                    if isinstance(block.mixer, GatedDeltaNetLayer):
                        hidden = block(hidden, pass_index=pass_index, write_modulation=write_gate)
                    else:
                        hidden = block(hidden, pass_index=pass_index, source_log_bias=source_log_bias)
                else:
                    for _ in range(self.mixer_loop_count):
                        normed = block.norm_mixer(hidden)
                        if isinstance(block.mixer, GatedDeltaNetLayer):
                            mixed, _state = block.mixer(normed, write_modulation=write_gate)
                        else:
                            mixed = block.mixer(normed, source_log_bias=source_log_bias)
                        hidden = hidden + (1.0 / float(self.mixer_loop_count)) * (
                            mixed + block.pass_lora_mixer(normed, pass_index)
                        )
                    normed_ffn = block.norm_ffn(hidden)
                    hidden = hidden + block.ffn(normed_ffn) + block.pass_lora_ffn(
                        normed_ffn, pass_index
                    )
            if self.elastic_loop is not None:
                hidden = self.elastic_loop.apply_delta(
                    previous_state, hidden, entry_state, pass_index, effective_loops
                )

        hidden = self.final_norm(hidden)
        return hidden, doors

    def forward_hidden(
        self,
        token_ids: torch.Tensor,
        kind_ids: torch.Tensor | None = None,
        loop_count: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if kind_ids is None:
            kind_ids = infer_kind_ids(token_ids)
        hidden = self.embedding(token_ids)
        return self._run_core_hidden(hidden, kind_ids, loop_count=loop_count)

    def _project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        raw_logits = (
            hidden @ self.embedding.weight.T
            if self.lm_head is None
            else self.lm_head(hidden)
        )
        return _softcap(raw_logits, self.config.final_logit_softcap)

    def forward(
        self,
        token_ids: torch.Tensor,
        kind_ids: torch.Tensor | None = None,
        return_aux: bool = False,
        loop_count: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        hidden, aux = self.forward_hidden(token_ids, kind_ids=kind_ids, loop_count=loop_count)
        logits = self._project_logits(hidden)
        if not return_aux:
            return logits
        return logits, aux

    def attach_elastic_loop(
        self,
        max_loops: int = 4,
        conditioning_dimension: int = 64,
    ) -> ElasticLoopAdapter:
        if self.elastic_loop is None:
            device = self.embedding.weight.device
            dtype = self.embedding.weight.dtype
            self.elastic_loop = ElasticLoopAdapter(
                self.config.model_dimension,
                base_loop_count=self.config.repeat_passes,
                max_loops=max_loops,
                conditioning_dimension=conditioning_dimension,
                rms_norm_epsilon=self.config.rms_norm_epsilon,
            ).to(device=device, dtype=dtype)
            self.enable_elastic_loop = True
        return self.elastic_loop

    def attach_visual_cortex(self, stem_kind: str | None = None) -> nn.Module:
        resolved_kind = stem_kind or self.visual_stem_kind
        if self.visual_cortex is None or (stem_kind is not None and resolved_kind != self.visual_stem_kind):
            device = self.embedding.weight.device
            dtype = self.embedding.weight.dtype
            self.visual_stem_kind = resolved_kind
            self.visual_cortex = build_visual_cortex(
                self.config.model_dimension,
                stem_kind=resolved_kind,
                input_channels=4,
                rms_norm_epsilon=self.config.rms_norm_epsilon,
            ).to(device=device, dtype=dtype)
            self.enable_vision = True
        return self.visual_cortex

    def forward_multimodal(
        self,
        prefix_ids: torch.Tensor,
        images: torch.Tensor,
        suffix_ids: torch.Tensor,
        return_aux: bool = False,
        loop_count: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.visual_cortex is None:
            raise RuntimeError("Visual cortex is not attached; construct with enable_vision=True or call attach_visual_cortex().")
        visual_tokens = self.visual_cortex(images)
        prefix_hidden = self.embedding(prefix_ids)
        suffix_hidden = self.embedding(suffix_ids)
        combined_hidden = torch.cat([prefix_hidden, visual_tokens, suffix_hidden], dim=1)

        prefix_kinds = infer_kind_ids(prefix_ids)
        visual_kinds = torch.full(
            (prefix_ids.shape[0], visual_tokens.shape[1]),
            8,
            dtype=prefix_kinds.dtype,
            device=prefix_ids.device,
        )
        suffix_kinds = infer_kind_ids(suffix_ids)
        combined_kinds = torch.cat([prefix_kinds, visual_kinds, suffix_kinds], dim=1)

        hidden, aux = self._run_core_hidden(combined_hidden, combined_kinds, loop_count=loop_count)
        logits = self._project_logits(hidden)
        if not return_aux:
            return logits
        return logits, aux

    def _infer_streaming_kind_ids(
        self, token_ids: torch.Tensor, active_kind: int
    ) -> torch.Tensor:
        inferred = infer_kind_ids(token_ids)
        if active_kind == 0:
            return inferred
        return torch.where(inferred == 0, torch.full_like(inferred, active_kind), inferred)

    def _run_core_streaming(
        self,
        hidden: torch.Tensor,
        kind_ids: torch.Tensor,
        state: StreamingBrainState | None = None,
        alpha_washout_protection: bool = True,
        sink_tokens: int = 16,
        obs_pin_capacity: int = 128,
        local_ring_capacity: int = 512,
        loop_count: int | None = None,
        last_loop_kv_cache: bool = False,
    ) -> tuple[torch.Tensor, StreamingBrainState, StreamingTelemetry]:
        brain_state = state if state is not None else StreamingBrainState()
        doors = self.compute_role_doors(kind_ids)
        write_gate = doors["write_gate"]
        source_log_bias = doors["source_log_bias"]
        obs_mask = kind_ids == 8
        effective_loops = max(1, int(loop_count if loop_count is not None else self.config.repeat_passes))
        initial_hidden = hidden

        surprise_values: list[float] = []
        resonance_values: list[float] = []
        next_deltanet = dict(brain_state.deltanet_states)
        next_attention = dict(brain_state.attention_caches)
        prior_attention = dict(brain_state.attention_caches)

        for pass_index in range(effective_loops):
            previous_state = hidden
            entry_state = (
                self.elastic_loop.prepare_entry(hidden, initial_hidden, pass_index, effective_loops)
                if self.elastic_loop is not None
                else hidden
            )
            hidden = entry_state
            is_final_pass = pass_index == effective_loops - 1
            for layer_index, block in enumerate(self.blocks):
                if self.mixer_loop_count == 1:
                    normed = block.norm_mixer(hidden)
                    state_key = (pass_index, layer_index, 0)
                    attention_key = (0, layer_index, 0) if last_loop_kv_cache else state_key
                    if isinstance(block.mixer, GatedDeltaNetLayer):
                        mixed, updated_dn, telemetry = block.mixer.forward_streaming(
                            normed,
                            write_modulation=write_gate,
                            layer_state=next_deltanet.get(state_key),
                            alpha_washout_protection=alpha_washout_protection,
                        )
                        next_deltanet[state_key] = updated_dn
                        surprise_values.append(telemetry.mean_surprise)
                        resonance_values.append(telemetry.deep_resonance)
                    else:
                        assert isinstance(block.mixer, GroupedQueryAttentionLayer)
                        cache_in = (
                            prior_attention.get(attention_key)
                            if last_loop_kv_cache
                            else next_attention.get(attention_key)
                        )
                        mixed, updated_kv = block.mixer.forward_streaming(
                            normed,
                            kv_cache=cache_in,
                            source_log_bias=source_log_bias,
                            obs_mask=obs_mask,
                            sink_tokens=sink_tokens,
                            obs_pin_capacity=obs_pin_capacity,
                            local_ring_capacity=local_ring_capacity,
                        )
                        if not last_loop_kv_cache or is_final_pass:
                            next_attention[attention_key] = updated_kv
                    hidden = hidden + mixed + block.pass_lora_mixer(normed, pass_index)
                    normed_ffn = block.norm_ffn(hidden)
                    hidden = hidden + block.ffn(normed_ffn) + block.pass_lora_ffn(
                        normed_ffn, pass_index
                    )
                else:
                    for loop_index in range(self.mixer_loop_count):
                        normed = block.norm_mixer(hidden)
                        state_key = (pass_index, layer_index, loop_index)
                        attention_key = (
                            (0, layer_index, loop_index) if last_loop_kv_cache else state_key
                        )
                        if isinstance(block.mixer, GatedDeltaNetLayer):
                            mixed, updated_dn, telemetry = block.mixer.forward_streaming(
                                normed,
                                write_modulation=write_gate,
                                layer_state=next_deltanet.get(state_key),
                                alpha_washout_protection=alpha_washout_protection,
                            )
                            next_deltanet[state_key] = updated_dn
                            surprise_values.append(telemetry.mean_surprise)
                            resonance_values.append(telemetry.deep_resonance)
                        else:
                            assert isinstance(block.mixer, GroupedQueryAttentionLayer)
                            cache_in = (
                                prior_attention.get(attention_key)
                                if last_loop_kv_cache
                                else next_attention.get(attention_key)
                            )
                            mixed, updated_kv = block.mixer.forward_streaming(
                                normed,
                                kv_cache=cache_in,
                                source_log_bias=source_log_bias,
                                obs_mask=obs_mask,
                                sink_tokens=sink_tokens,
                                obs_pin_capacity=obs_pin_capacity,
                                local_ring_capacity=local_ring_capacity,
                            )
                            if not last_loop_kv_cache or is_final_pass:
                                next_attention[attention_key] = updated_kv
                        hidden = hidden + (1.0 / float(self.mixer_loop_count)) * (
                            mixed + block.pass_lora_mixer(normed, pass_index)
                        )
                    normed_ffn = block.norm_ffn(hidden)
                    hidden = hidden + block.ffn(normed_ffn) + block.pass_lora_ffn(
                        normed_ffn, pass_index
                    )
            if self.elastic_loop is not None:
                hidden = self.elastic_loop.apply_delta(
                    previous_state, hidden, entry_state, pass_index, effective_loops
                )

        hidden = self.final_norm(hidden)
        last_kind = int(kind_ids[0, -1].item()) if kind_ids.numel() > 0 else brain_state.active_kind
        updated_state = StreamingBrainState(
            deltanet_states=next_deltanet,
            attention_caches=next_attention,
            active_kind=last_kind,
            bytes_lived=brain_state.bytes_lived + int(kind_ids.shape[1]),
        )
        mean_surprise = sum(surprise_values) / float(max(1, len(surprise_values)))
        deep_resonance = sum(resonance_values) / float(max(1, len(resonance_values)))
        return hidden, updated_state, StreamingTelemetry(
            mean_surprise=mean_surprise,
            deep_resonance=deep_resonance,
        )

    def forward_streaming(
        self,
        token_ids: torch.Tensor,
        state: StreamingBrainState | None = None,
        kind_ids: torch.Tensor | None = None,
        alpha_washout_protection: bool = True,
        sink_tokens: int = 16,
        obs_pin_capacity: int = 128,
        local_ring_capacity: int = 512,
        loop_count: int | None = None,
        last_loop_kv_cache: bool = False,
    ) -> tuple[torch.Tensor, StreamingBrainState, StreamingTelemetry]:
        active_kind = 0 if state is None else state.active_kind
        resolved_kinds = (
            kind_ids
            if kind_ids is not None
            else self._infer_streaming_kind_ids(token_ids, active_kind)
        )
        hidden = self.embedding(token_ids)
        output_hidden, next_state, telemetry = self._run_core_streaming(
            hidden,
            resolved_kinds,
            state=state,
            alpha_washout_protection=alpha_washout_protection,
            sink_tokens=sink_tokens,
            obs_pin_capacity=obs_pin_capacity,
            local_ring_capacity=local_ring_capacity,
            loop_count=loop_count,
            last_loop_kv_cache=last_loop_kv_cache,
        )
        return self._project_logits(output_hidden), next_state, telemetry

    def forward_multimodal_streaming(
        self,
        prefix_ids: torch.Tensor,
        images: torch.Tensor,
        suffix_ids: torch.Tensor,
        state: StreamingBrainState | None = None,
        alpha_washout_protection: bool = True,
        sink_tokens: int = 16,
        obs_pin_capacity: int = 128,
        local_ring_capacity: int = 512,
        loop_count: int | None = None,
        last_loop_kv_cache: bool = False,
    ) -> tuple[torch.Tensor, StreamingBrainState, StreamingTelemetry]:
        if self.visual_cortex is None:
            raise RuntimeError(
                "Visual cortex is not attached; construct with enable_vision=True or call attach_visual_cortex()."
            )
        active_kind = 0 if state is None else state.active_kind
        visual_tokens = self.visual_cortex(images)
        prefix_hidden = self.embedding(prefix_ids)
        suffix_hidden = self.embedding(suffix_ids)
        combined_hidden = torch.cat([prefix_hidden, visual_tokens, suffix_hidden], dim=1)

        prefix_kinds = self._infer_streaming_kind_ids(prefix_ids, active_kind)
        visual_kinds = torch.full(
            (prefix_ids.shape[0], visual_tokens.shape[1]),
            8,
            dtype=prefix_kinds.dtype,
            device=prefix_ids.device,
        )
        suffix_kinds = self._infer_streaming_kind_ids(suffix_ids, 8)
        combined_kinds = torch.cat([prefix_kinds, visual_kinds, suffix_kinds], dim=1)

        output_hidden, next_state, telemetry = self._run_core_streaming(
            combined_hidden,
            combined_kinds,
            state=state,
            alpha_washout_protection=alpha_washout_protection,
            sink_tokens=sink_tokens,
            obs_pin_capacity=obs_pin_capacity,
            local_ring_capacity=local_ring_capacity,
            loop_count=loop_count,
            last_loop_kv_cache=last_loop_kv_cache,
        )
        return self._project_logits(output_hidden), next_state, telemetry

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
