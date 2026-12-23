"""Belief Stratification + Per-Token Resonance Fortress + Sleep-Only Delta-Rule Editing.

Implements the user's epistemic-robustness hypothesis (`ideas/belief-stratification-resonance.md`
and `ideas/belief-strength-scalar-channel.md`) cleanly on top of the 3:1 GatedDeltaNet:NoPE-FA core:

- `M_belief` (slow cortical associative matrix, FROZEN online, edited ONLY via `sleep_consolidate`)
  stores verified entity->value beliefs using the exact same delta rule as GatedDeltaNet.
- At every online position t:
    k_t   = normalize(W_k(h_t))
    v_hat = M_belief^T @ k_t
    c_t   = active belief confidence derived from ||v_hat|| (0 for unrelated context / nonces)
    R_t   = cos(W_v(h_t), causal_prev_expectation_t)   # Resonance in [-1, +1]
    contradiction_t = c_prev_t * relu(-R_t)
- Learned `trust_t = sigmoid(trust_proj(kind_emb_t))` modulates the shield without hardcoding
  any role ID:
    shield_t = clamp(contradiction_t * (1.0 - trust_t), 0.0, 1.0)
- `shield_t` attenuates working-memory writes (`beta *= 1 - shield_t`) AND `NoPE-FA` reads
  on untrusted contradicting tokens, while a separate learned scalar `belief_strength`
  injects the frozen belief expectation straight into the readout (persistence != voice).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core.config import CognitiveCoreConfig
from src.torch_hirpa.cognitive_core.frontend import RoleTokenIDs, infer_kind_ids
from src.torch_hirpa.cognitive_core.layers import (
    GatedDeltaNetLayer,
    HybridBlock,
    RMSNorm,
)


def _softcap(logits: torch.Tensor, cap: float) -> torch.Tensor:
    if cap <= 0.0:
        return logits
    return cap * torch.tanh(logits / cap)


class BeliefResonanceFortress(nn.Module):
    """Frozen-online delta-rule belief bank producing per-token Resonance shields."""

    def __init__(self, model_dimension: int, belief_dimension: int = 64, kind_vocab_size: int = 9):
        super().__init__()
        self.model_dimension = model_dimension
        self.belief_dimension = belief_dimension

        self.key_proj = nn.Linear(model_dimension, belief_dimension, bias=False)
        self.value_proj = nn.Linear(model_dimension, belief_dimension, bias=False)
        self.expectation_to_model = nn.Linear(belief_dimension, model_dimension, bias=False)

        self.kind_embedding = nn.Embedding(kind_vocab_size, 8)
        self.trust_proj = nn.Linear(8, 1)
        # Separate learned voice channel (persistence != influence, independent of RMSNorm).
        self.belief_strength_logit = nn.Parameter(torch.tensor(0.0))
        self.confidence_scale = nn.Parameter(torch.tensor(6.0))
        # Unit-normalized keys/values give ||v_hat|| <= 1.0, so center at 0.5.
        self.confidence_bias = nn.Parameter(torch.tensor(-0.5))
        self.resonance_bias = nn.Parameter(torch.tensor(0.2))
        self.shield_gain = nn.Parameter(torch.tensor(4.0))

        # Persistent slow cortical belief matrix (read-only online; edited ONLY by sleep_consolidate).
        self.register_buffer(
            "belief_matrix", torch.zeros(belief_dimension, belief_dimension, dtype=torch.float32)
        )
        # Learned carry window so an active belief expectation stays armed across short linking words
        # (e.g. "alpha" -> " is " -> "south").
        self.expectation_decay_logit = nn.Parameter(torch.tensor(2.2))

        nn.init.normal_(self.key_proj.weight, std=0.05)
        nn.init.normal_(self.value_proj.weight, std=0.05)
        nn.init.normal_(self.expectation_to_model.weight, std=0.02)
        nn.init.zeros_(self.trust_proj.weight)
        # Zero-trust default (sigmoid(-1.5) ≈ 0.18): unknown role tags start skeptical
        # until training verifies them as trustworthy observations.
        nn.init.constant_(self.trust_proj.bias, -1.5)

    @torch.no_grad()
    def reset_beliefs(self) -> None:
        self.belief_matrix.zero_()

    @torch.no_grad()
    def sleep_consolidate(
        self,
        key_hidden: torch.Tensor,
        value_hidden: torch.Tensor,
        write_rate: float = 1.0,
    ) -> float:
        """Edit M_belief using the exact GatedDeltaNet delta rule (online-frozen, Sleep-only).

        `key_hidden` and `value_hidden` have shape `[pairs, model_dim]`.
        Returns the mean squared belief prediction error before consolidation.
        """
        keys = F.normalize(self.key_proj(key_hidden).float(), dim=-1, eps=1e-6)
        values = F.normalize(self.value_proj(value_hidden).float(), dim=-1, eps=1e-6)
        errors: list[float] = []
        for index in range(keys.shape[0]):
            key_vec = keys[index]
            value_vec = values[index]
            predicted = self.belief_matrix.T @ key_vec
            error = value_vec - predicted
            errors.append(float(error.pow(2).mean().item()))
            self.belief_matrix.add_(torch.outer(key_vec, error), alpha=write_rate)
        return sum(errors) / max(1, len(errors))

    def belief_free_energy_loss(
        self,
        key_hidden: torch.Tensor,
        true_value_hidden: torch.Tensor,
        wrong_value_hidden: torch.Tensor,
    ) -> torch.Tensor:
        """Free-energy alignment shaping M_belief predictions and contradiction separation."""
        keys = F.normalize(self.key_proj(key_hidden).float(), dim=-1, eps=1e-6)
        true_vals = F.normalize(self.value_proj(true_value_hidden).float(), dim=-1, eps=1e-6)
        wrong_vals = F.normalize(self.value_proj(wrong_value_hidden).float(), dim=-1, eps=1e-6)
        predicted = keys @ self.belief_matrix.detach()
        match_loss = (1.0 - F.cosine_similarity(predicted, true_vals, dim=-1, eps=1e-6)).mean()
        contrast_loss = F.relu(
            F.cosine_similarity(predicted, wrong_vals, dim=-1, eps=1e-6) + 0.2
        ).mean()
        return match_loss + contrast_loss

    def _query_and_scan_expectations(
        self,
        keys: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, _ = keys.shape
        retrieved = torch.einsum("btd,df->btf", keys.float(), self.belief_matrix)
        norm = retrieved.norm(dim=-1)
        confidence = torch.sigmoid(self.confidence_scale * (norm + self.confidence_bias))

        decay = torch.sigmoid(self.expectation_decay_logit).to(retrieved.dtype)
        weighted_exp = retrieved * confidence.unsqueeze(-1)
        armed_exp = retrieved.new_zeros((batch_size, sequence_length, self.belief_dimension))
        armed_conf = norm.new_zeros((batch_size, sequence_length))
        if sequence_length > 1:
            carry_exp = retrieved.new_zeros((batch_size, self.belief_dimension))
            carry_conf = norm.new_zeros((batch_size,))
            for step in range(sequence_length - 1):
                incoming_c = confidence[:, step]
                incoming_e = weighted_exp[:, step]
                carry_exp = torch.where(
                    (incoming_c > 0.35).unsqueeze(-1), incoming_e, decay * carry_exp
                )
                carry_conf = torch.where(incoming_c > 0.35, incoming_c, decay * carry_conf)
                armed_exp[:, step + 1] = carry_exp
                armed_conf[:, step + 1] = carry_conf
        return retrieved, armed_exp, armed_conf

    def forward(
        self,
        token_hidden: torch.Tensor,
        kind_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        keys = F.normalize(self.key_proj(token_hidden), dim=-1, eps=1e-6)
        values = F.normalize(self.value_proj(token_hidden), dim=-1, eps=1e-6)
        retrieved, armed_exp, armed_conf = self._query_and_scan_expectations(keys)

        resonance = F.cosine_similarity(values.float(), armed_exp, dim=-1, eps=1e-6)
        # Smooth cosine dissimilarity avoids dead-zone ReLU stalls when words share bytes
        # (e.g. "north" vs "south" sharing "o", "t", "h").
        contradiction = armed_conf * (0.5 * (1.0 - resonance))

        trust = torch.sigmoid(self.trust_proj(self.kind_embedding(kind_ids))).squeeze(-1)
        shield = torch.sigmoid(
            self.shield_gain * (contradiction * (1.0 - trust.float()) - self.resonance_bias)
        ) * armed_conf

        belief_voice = F.softplus(self.belief_strength_logit)
        belief_residual = belief_voice * self.expectation_to_model(
            (retrieved + armed_exp).to(token_hidden.dtype)
        )
        # Also modulate trust-gated write pass so trusted <obs> enters freely.
        write_gate = (1.0 - shield).to(token_hidden.dtype).unsqueeze(-1)
        return {
            "write_gate": write_gate,
            "belief_residual": belief_residual,
            "shield": shield,
            "contradiction": contradiction,
            "resonance": resonance,
            "confidence": armed_conf,
            "trust": trust,
            "belief_voice": belief_voice,
        }


class ResonanceHIRPA(nn.Module):
    """3:1 GatedDeltaNet:NoPE-FA raw-byte core with Sleep-only Belief Resonance Fortress."""

    def __init__(self, config: CognitiveCoreConfig, belief_dimension: int = 64):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.model_dimension)
        # Causal local conv captures multi-byte entity/value words ("alpha", "north")
        # before querying or writing the belief matrix.
        self.local_byte_conv = nn.Conv1d(
            config.model_dimension,
            config.model_dimension,
            kernel_size=5,
            groups=config.model_dimension,
        )
        self.local_byte_norm = RMSNorm(config.model_dimension, epsilon=config.rms_norm_epsilon)
        self.fortress = BeliefResonanceFortress(
            model_dimension=config.model_dimension,
            belief_dimension=belief_dimension,
            kind_vocab_size=config.kind_vocab_size,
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
        self.final_norm = RMSNorm(config.model_dimension, epsilon=config.rms_norm_epsilon)
        self.apply(self._init_core_weights)

    def _init_core_weights(self, module: nn.Module) -> None:
        if module in self.fortress.modules():
            return
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _encode_local_bytes(self, embedded: torch.Tensor) -> torch.Tensor:
        padded = F.pad(embedded.transpose(1, 2), (4, 0))
        conv_out = self.local_byte_conv(padded).transpose(1, 2)
        return self.local_byte_norm(embedded + conv_out)

    @torch.no_grad()
    def sleep_consolidate_facts(
        self,
        fact_key_token_ids: list[list[int]],
        fact_value_token_ids: list[list[int]],
        device: torch.device,
        write_rate: float = 1.0,
    ) -> float:
        self.eval()
        key_vectors: list[torch.Tensor] = []
        value_vectors: list[torch.Tensor] = []
        for key_ids, value_ids in zip(fact_key_token_ids, fact_value_token_ids, strict=True):
            key_seq = torch.tensor([key_ids], dtype=torch.long, device=device)
            val_seq = torch.tensor([value_ids], dtype=torch.long, device=device)
            key_local = self._encode_local_bytes(self.embedding(key_seq))[0, -1]
            val_local = self._encode_local_bytes(self.embedding(val_seq))[0, -1]
            key_vectors.append(key_local)
            value_vectors.append(val_local)
        result = self.fortress.sleep_consolidate(
            torch.stack(key_vectors, dim=0),
            torch.stack(value_vectors, dim=0),
            write_rate=write_rate,
        )
        self.train()
        return result

    def belief_loss_for_facts(
        self,
        fact_key_token_ids: list[list[int]],
        true_value_token_ids: list[list[int]],
        wrong_value_token_ids: list[list[int]],
        device: torch.device,
    ) -> torch.Tensor:
        def encode_last(sequences: list[list[int]]) -> torch.Tensor:
            vectors = [
                self._encode_local_bytes(
                    self.embedding(torch.tensor([seq], dtype=torch.long, device=device))
                )[0, -1]
                for seq in sequences
            ]
            return torch.stack(vectors, dim=0)

        return self.fortress.belief_free_energy_loss(
            encode_last(fact_key_token_ids),
            encode_last(true_value_token_ids),
            encode_last(wrong_value_token_ids),
        )

    def forward_hidden(
        self,
        token_ids: torch.Tensor,
        kind_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if kind_ids is None:
            kind_ids = infer_kind_ids(token_ids)
        embedded = self.embedding(token_ids)
        local_hidden = self._encode_local_bytes(embedded)
        fortress_aux = self.fortress(local_hidden, kind_ids)

        hidden = embedded + fortress_aux["belief_residual"]
        write_gate = fortress_aux["write_gate"]
        for pass_index in range(self.config.repeat_passes):
            for block in self.blocks:
                if isinstance(block.mixer, GatedDeltaNetLayer):
                    hidden = block(
                        hidden,
                        pass_index=pass_index,
                        write_modulation=write_gate,
                    )
                else:
                    hidden = block(
                        hidden,
                        pass_index=pass_index,
                        source_gate=write_gate,
                    )
        hidden = self.final_norm(hidden)
        return hidden, fortress_aux

    def forward(
        self,
        token_ids: torch.Tensor,
        kind_ids: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        hidden, aux = self.forward_hidden(token_ids, kind_ids=kind_ids)
        logits = _softcap(hidden @ self.embedding.weight.T, self.config.final_logit_softcap)
        if not return_aux:
            return logits
        return logits, aux

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
