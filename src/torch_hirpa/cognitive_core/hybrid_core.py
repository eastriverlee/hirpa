"""Path B — Cognitive-Core 3:1 Hybrid (B-DN / B-SWA / B-Unshared).

Minimal distilled architecture from Cale's 7 Physical Laws + Muse Glimmer 1.5
3:1 geometry + ~1B cognitive-core separation:
- 3:1 hybrid local (Gated DeltaNet or SWA+RoPE) : global NoPE FullAttn
- Router-free 4-pole DenseSwiGLU
- Cross-layer weight sharing with Pass-LoRA for 32-36 effective rungs <1B
- Optional HC=2 non-negative residual lanes
- final_logit_softcapping=20.0 + zero dead vocab rows
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.torch_hirpa.cognitive_core.config import CognitiveCoreConfig
from src.torch_hirpa.cognitive_core.frontend import BytePatchEncoder
from src.torch_hirpa.cognitive_core.layers import (
    HybridBlock,
    HyperConnectionLanes,
    RMSNorm,
)


class HybridCognitiveCore(nn.Module):
    def __init__(self, config: CognitiveCoreConfig):
        super().__init__()
        self.config = config
        self.use_byte_patch = config.frontend == "byte_patch"
        self.lane_count = max(1, config.hyper_connection_lanes)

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
        self.lane_mixer = (
            HyperConnectionLanes(config.model_dimension, self.lane_count)
            if self.lane_count > 1
            else None
        )
        self.final_norm = RMSNorm(config.model_dimension, epsilon=config.rms_norm_epsilon)
        self.apply(self._init_weights)
        if self.lane_mixer is not None:
            nn.init.zeros_(self.lane_mixer.mix_proj.weight)
            nn.init.zeros_(self.lane_mixer.mix_proj.bias)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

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

    def forward_hidden(
        self,
        token_ids: torch.Tensor,
        return_mid_hidden: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden, local_states = self._encode_inputs(token_ids)
        mid_hidden: torch.Tensor | None = None
        mid_pass_index = max(0, (self.config.repeat_passes // 2) - 1)
        if self.lane_mixer is not None:
            lanes = hidden.unsqueeze(2).repeat(1, 1, self.lane_count, 1)
            for pass_index in range(self.config.repeat_passes):
                for block in self.blocks:
                    lanes = self.lane_mixer.mix(lanes)
                    primary = block(lanes[:, :, 0, :], pass_index=pass_index)
                    lanes = torch.cat([primary.unsqueeze(2), lanes[:, :, 1:, :]], dim=2)
                if return_mid_hidden and pass_index == mid_pass_index and mid_hidden is None:
                    mid_hidden = lanes.mean(dim=2)
            hidden = lanes.mean(dim=2)
        else:
            for pass_index in range(self.config.repeat_passes):
                for block in self.blocks:
                    hidden = block(hidden, pass_index=pass_index)
                if return_mid_hidden and pass_index == mid_pass_index and mid_hidden is None:
                    mid_hidden = hidden
        if return_mid_hidden and mid_hidden is not None:
            return mid_hidden, local_states
        hidden = self.final_norm(hidden)
        return hidden, local_states

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        hidden, local_states = self.forward_hidden(token_ids)
        return self._decode_logits(hidden, local_states)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
