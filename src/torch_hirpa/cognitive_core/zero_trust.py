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

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core.config import CognitiveCoreConfig
from src.torch_hirpa.cognitive_core.frontend import infer_kind_ids
from src.torch_hirpa.cognitive_core.layers import (
    GatedDeltaNetLayer,
    HybridBlock,
    RMSNorm,
)
from src.torch_hirpa.cognitive_core.vision import build_visual_cortex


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
    ):
        super().__init__()
        self.config = config
        self.mixer_loop_count = max(1, int(mixer_loop_count))
        self.gate_bias_init = float(gate_bias_init)
        self.anchored_floor = bool(anchored_floor)
        self.enable_vision = bool(enable_vision)
        self.visual_stem_kind = visual_stem_kind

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
        self.lm_head: nn.Linear | None = (
            None
            if config.tie_embeddings
            else nn.Linear(config.model_dimension, config.vocab_size, bias=False)
        )

        self.apply(self._init_weights)
        if self.visual_cortex is not None:
            self.visual_cortex.reset_projection_scale()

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
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        doors = self.compute_role_doors(kind_ids)
        write_gate = doors["write_gate"]
        source_log_bias = doors["source_log_bias"]

        for pass_index in range(self.config.repeat_passes):
            for block in self.blocks:
                if self.mixer_loop_count == 1:
                    if isinstance(block.mixer, GatedDeltaNetLayer):
                        hidden = block(hidden, pass_index=pass_index, write_modulation=write_gate)
                    else:
                        hidden = block(hidden, pass_index=pass_index, source_log_bias=source_log_bias)
                else:
                    # MixerLoop: iterate token mixer multiple times before the single dense FFN.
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

        hidden = self.final_norm(hidden)
        return hidden, doors

    def forward_hidden(
        self,
        token_ids: torch.Tensor,
        kind_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if kind_ids is None:
            kind_ids = infer_kind_ids(token_ids)
        hidden = self.embedding(token_ids)
        return self._run_core_hidden(hidden, kind_ids)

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
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        hidden, aux = self.forward_hidden(token_ids, kind_ids=kind_ids)
        logits = self._project_logits(hidden)
        if not return_aux:
            return logits
        return logits, aux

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
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Inject built-in visual cortex tokens between prefix and suffix text tokens."""
        if self.visual_cortex is None:
            raise RuntimeError("Visual cortex is not attached; construct with enable_vision=True or call attach_visual_cortex().")
        visual_tokens = self.visual_cortex(images)
        prefix_hidden = self.embedding(prefix_ids)
        suffix_hidden = self.embedding(suffix_ids)
        combined_hidden = torch.cat([prefix_hidden, visual_tokens, suffix_hidden], dim=1)

        prefix_kinds = infer_kind_ids(prefix_ids)
        # Visual embeddings come directly from HIRPA's own retina stem, so tag as direct OBS (kind 8).
        visual_kinds = torch.full(
            (prefix_ids.shape[0], visual_tokens.shape[1]),
            8,
            dtype=prefix_kinds.dtype,
            device=prefix_ids.device,
        )
        suffix_kinds = infer_kind_ids(suffix_ids)
        combined_kinds = torch.cat([prefix_kinds, visual_kinds, suffix_kinds], dim=1)

        hidden, aux = self._run_core_hidden(combined_hidden, combined_kinds)
        logits = self._project_logits(hidden)
        if not return_aux:
            return logits
        return logits, aux

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
