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
    ):
        super().__init__()
        self.config = config
        self.mixer_loop_count = max(1, int(mixer_loop_count))
        self.gate_bias_init = float(gate_bias_init)
        self.anchored_floor = bool(anchored_floor)

        self.embedding = nn.Embedding(config.vocab_size, config.model_dimension)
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

    def forward_hidden(
        self,
        token_ids: torch.Tensor,
        kind_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if kind_ids is None:
            kind_ids = infer_kind_ids(token_ids)
        doors = self.compute_role_doors(kind_ids)
        hidden = self.embedding(token_ids)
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

    def forward(
        self,
        token_ids: torch.Tensor,
        kind_ids: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        hidden, aux = self.forward_hidden(token_ids, kind_ids=kind_ids)
        raw_logits = (
            hidden @ self.embedding.weight.T
            if self.lm_head is None
            else self.lm_head(hidden)
        )
        logits = _softcap(raw_logits, self.config.final_logit_softcap)
        if not return_aux:
            return logits
        return logits, aux

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
