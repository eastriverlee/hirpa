"""Living Brain Runtime: fixed-size snapshot, O(1) streaming react(), self-contained sleep()."""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from src.torch_hirpa.cognitive_core.axioms import AxiomAuditResult, CoreAxiomBundle
from src.torch_hirpa.cognitive_core.checkpoint import save_cognitive_checkpoint
from src.torch_hirpa.cognitive_core.config import CognitiveCoreConfig
from src.torch_hirpa.cognitive_core.elastic_loop import (
    compute_depth_distillation_loss,
    detect_elastic_loop,
)
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.layers import (
    GatedDeltaNetLayer,
    StreamingTelemetry,
)
from src.torch_hirpa.cognitive_core.speech_protocol import (
    detect_speech_protocol,
    load_state_dict_upgrading_protocol,
)
from src.torch_hirpa.cognitive_core.vision import detect_visual_stem_kind
from src.torch_hirpa.cognitive_core.zero_trust import (
    StreamingBrainState,
    ZeroTrustDualDoorHIRPA,
)

MAX_EPISODIC_TIER_SIZE = 64
MAX_EPISODE_BYTES = 512
EPISODIC_MAGIC = b"HRPE"


@dataclass
class LivingBrainConfig:
    speech_consolidation_mode: str = "attribution"
    persist_attention_kv: bool = True
    alpha_washout_protection: bool = True
    sink_tokens: int = 16
    obs_pin_capacity: int = 128
    local_ring_capacity: int = 512
    surprise_admit_threshold: float = 0.05
    sleep_lora_rank_nap: int = 8
    sleep_lora_rank_deep: int = 16
    spectral_epsilon: float = 0.02
    dream_kl_weight: float = 1.0
    axiom_kl_weight: float = 2.0
    max_audit_dream_kl: float = 0.15
    max_entropy_drift_ratio: float = 0.10
    max_rank12_axiom_kl: float = 0.20
    last_loop_kv_cache: bool = True
    inference_loop_count: int | None = None
    enable_self_speculative: bool = False
    speculative_draft_bytes: int = 4
    sleep_depth_distill_weight: float = 0.0


@dataclass
class BrainReaction:
    text: str
    token_ids: list[int]
    emitted_abstain: bool
    abstain_probability: float
    telemetry: StreamingTelemetry
    admitted_to_episodic: bool


@dataclass
class SleepReport:
    budget: str
    merged: bool
    steps_run: int
    episodic_loss_before: float
    episodic_loss_after: float
    heldout_dream_kl: float
    entropy_drift_ratio: float
    axiom_audit: AxiomAuditResult
    rollback_reason: str = ""


class EpisodicRingBuffer:
    """Fixed-size two-tier hippocampal buffer (fresh <= 64 + rehearsal <= 64, <= 64 KB)."""

    def __init__(
        self,
        fresh: list[bytes] | None = None,
        rehearsal: list[bytes] | None = None,
        total_seen: int = 0,
    ) -> None:
        self.fresh: list[bytes] = list(fresh or [])[-MAX_EPISODIC_TIER_SIZE:]
        self.rehearsal: list[bytes] = list(rehearsal or [])[-MAX_EPISODIC_TIER_SIZE:]
        self.total_seen = int(total_seen)

    def admit(self, text: str) -> None:
        encoded = text.encode("utf-8")[:MAX_EPISODE_BYTES]
        if not encoded:
            return
        self.fresh.append(encoded)
        if len(self.fresh) > MAX_EPISODIC_TIER_SIZE:
            del self.fresh[:-MAX_EPISODIC_TIER_SIZE]

    def promote_fresh_into_rehearsal(self, rng: random.Random) -> None:
        for entry in self.fresh:
            self.total_seen += 1
            if len(self.rehearsal) < MAX_EPISODIC_TIER_SIZE:
                self.rehearsal.append(entry)
            else:
                slot = rng.randrange(self.total_seen)
                if slot < MAX_EPISODIC_TIER_SIZE:
                    self.rehearsal[slot] = entry
        self.fresh.clear()

    def to_bytes(self) -> bytes:
        chunks = [
            EPISODIC_MAGIC,
            struct.pack("<III", len(self.fresh), len(self.rehearsal), self.total_seen),
        ]
        for entry in self.fresh + self.rehearsal:
            bounded = entry[:MAX_EPISODE_BYTES]
            chunks.append(struct.pack("<H", len(bounded)))
            chunks.append(bounded)
        return b"".join(chunks)

    @classmethod
    def from_bytes(cls, payload: bytes) -> EpisodicRingBuffer:
        if len(payload) < 16 or payload[:4] != EPISODIC_MAGIC:
            raise ValueError("Invalid episodic.bin header")
        fresh_count, rehearsal_count, total_seen = struct.unpack("<III", payload[4:16])
        cursor = 16
        entries: list[bytes] = []
        for _ in range(fresh_count + rehearsal_count):
            (length,) = struct.unpack("<H", payload[cursor : cursor + 2])
            cursor += 2
            entries.append(payload[cursor : cursor + length])
            cursor += length
        return cls(
            fresh=entries[:fresh_count],
            rehearsal=entries[fresh_count : fresh_count + rehearsal_count],
            total_seen=total_seen,
        )


def exact_thin_qr_spectral_norm(lora_b: torch.Tensor, lora_a: torch.Tensor) -> torch.Tensor:
    _, upper_b = torch.linalg.qr(lora_b.float(), mode="reduced")
    _, upper_a = torch.linalg.qr(lora_a.float().T, mode="reduced")
    core = upper_b @ upper_a.T
    singular_values = torch.linalg.svdvals(core)
    return singular_values[0]


@torch.no_grad()
def clip_lora_spectral_norm(
    lora_b: torch.Tensor,
    lora_a: torch.Tensor,
    max_spectral_norm: float,
) -> float:
    current_norm = float(exact_thin_qr_spectral_norm(lora_b, lora_a).item())
    if current_norm > max_spectral_norm and current_norm > 1e-12:
        factor = math.sqrt(max_spectral_norm / current_norm)
        lora_b.mul_(factor)
        lora_a.mul_(factor)
        return max_spectral_norm
    return current_norm


class _SleepLoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, rank: int, base_spectral_norm: float) -> None:
        super().__init__()
        self.base_linear = base_linear
        self.rank = rank
        self.base_spectral_norm = base_spectral_norm
        self.lora_scale = 1.0
        out_features, in_features = base_linear.weight.shape
        device = base_linear.weight.device
        dtype = base_linear.weight.dtype
        self.lora_a = nn.Parameter(
            torch.randn(rank, in_features, device=device, dtype=dtype)
            * (1.0 / math.sqrt(in_features))
        )
        self.lora_b = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=dtype))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(inputs)
        if self.lora_scale == 0.0:
            return base_out
        delta = F.linear(F.linear(inputs, self.lora_a), self.lora_b)
        return base_out + self.lora_scale * delta

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        delta_weight = (self.lora_b @ self.lora_a).to(self.base_linear.weight.dtype)
        self.base_linear.weight.add_(delta_weight)
        return self.base_linear


def _attach_sleep_lora(model: ZeroTrustDualDoorHIRPA, rank: int) -> list[tuple[nn.Module, str, _SleepLoRALinear]]:
    attached: list[tuple[nn.Module, str, _SleepLoRALinear]] = []
    for block in model.blocks:
        targets: list[tuple[nn.Module, str]] = [
            (block.ffn, "gate_proj"),
            (block.ffn, "up_proj"),
            (block.ffn, "down_proj"),
        ]
        if isinstance(block.mixer, GatedDeltaNetLayer):
            targets.append((block.mixer, "out_proj"))
        for parent, attr_name in targets:
            linear = getattr(parent, attr_name)
            if isinstance(linear, nn.Linear):
                with torch.no_grad():
                    base_norm = float(torch.linalg.matrix_norm(linear.weight.float(), ord=2).item())
                adapter = _SleepLoRALinear(linear, rank=rank, base_spectral_norm=max(base_norm, 1e-4))
                setattr(parent, attr_name, adapter)
                attached.append((parent, attr_name, adapter))
    return attached


def _set_lora_scale(adapters: list[tuple[nn.Module, str, _SleepLoRALinear]], scale: float) -> None:
    for _parent, _attr, adapter in adapters:
        adapter.lora_scale = scale


def _detach_sleep_lora(
    adapters: list[tuple[nn.Module, str, _SleepLoRALinear]], merge: bool
) -> None:
    for parent, attr_name, adapter in adapters:
        base_linear = adapter.merge_into_base() if merge else adapter.base_linear
        setattr(parent, attr_name, base_linear)


def _sample_next_token(
    logits: torch.Tensor,
    generated: list[int],
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    generator: torch.Generator | None = None,
) -> int:
    adjusted = logits.clone()
    if repetition_penalty > 1.0 and generated:
        for token_id in set(generated[-48:]):
            if adjusted[token_id] > 0:
                adjusted[token_id] = adjusted[token_id] / repetition_penalty
            else:
                adjusted[token_id] = adjusted[token_id] * repetition_penalty
    if temperature <= 0.0:
        return int(torch.argmax(adjusted).item())
    probs = F.softmax(adjusted / temperature, dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cdf = torch.cumsum(sorted_probs, dim=-1)
    mask = cdf - sorted_probs > top_p
    sorted_probs = sorted_probs.masked_fill(mask, 0.0)
    sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-8)
    chosen = int(torch.multinomial(sorted_probs, 1, generator=generator).item())
    return int(sorted_indices[chosen].item())


class LivingHIRPA:
    """Self-contained Living Brain wrapping ZeroTrustDualDoorHIRPA + persistent state + axioms."""

    def __init__(
        self,
        model: ZeroTrustDualDoorHIRPA,
        tokenizer: ProtectedByteSubwordTokenizer,
        device: torch.device,
        config: LivingBrainConfig | None = None,
        state: StreamingBrainState | None = None,
        episodic: EpisodicRingBuffer | None = None,
        axioms: CoreAxiomBundle | None = None,
        sleep_cycles: int = 0,
    ) -> None:
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.config = config or LivingBrainConfig()
        self.state = state or StreamingBrainState()
        self.episodic = episodic or EpisodicRingBuffer()
        self.axioms = axioms or CoreAxiomBundle([])
        self.sleep_cycles = int(sleep_cycles)
        self.rng = random.Random(2026)

    def _format_inbound_prefix(self, text: str, channel: str, speaker_id: int) -> str:
        if channel == "obs":
            return f"<obs>{text}"
        if channel == "data":
            return f"<data>{text}"
        if self.tokenizer.enable_multi_party_speech:
            return f"<speech:{speaker_id}>{text}"
        return f"<speech>{text}"

    def _response_open_tag(self, include_thought: bool = False) -> str:
        thought = "<thought>" if include_thought else ""
        if self.tokenizer.enable_multi_party_speech:
            return f"{thought}<speech:0>"
        return f"{thought}<answer>"

    def _maybe_admit_episode(
        self,
        inbound_text: str,
        response_text: str,
        channel: str,
        speaker_id: int,
        telemetry: StreamingTelemetry,
        emitted_abstain: bool,
    ) -> bool:
        if emitted_abstain:
            return False
        if telemetry.mean_surprise < self.config.surprise_admit_threshold:
            return False
        self_tag = "<speech:0>" if self.tokenizer.enable_multi_party_speech else "<answer>"
        if channel == "speech":
            if self.config.speech_consolidation_mode == "attribution":
                episode = (
                    f"<obs>speaker_{speaker_id} claimed: {inbound_text}"
                    f"{self_tag}{response_text}<EOS>"
                )
            else:
                if telemetry.deep_resonance < 0.0:
                    return False
                speaker_tag = (
                    f"<speech:{speaker_id}>"
                    if self.tokenizer.enable_multi_party_speech
                    else "<speech>"
                )
                episode = f"{speaker_tag}{inbound_text}{self_tag}{response_text}<EOS>"
        else:
            prefix = self._format_inbound_prefix(inbound_text, channel, speaker_id)
            episode = f"{prefix}{self_tag}{response_text}<EOS>"
        self.episodic.admit(episode)
        return True

    @torch.no_grad()
    def _speculative_greedy_step(
        self,
        current_logits: torch.Tensor,
        generated: list[int],
        max_new_bytes: int,
        top_p: float,
        repetition_penalty: float,
        target_loops: int,
    ) -> tuple[torch.Tensor, bool]:
        remaining = max_new_bytes - len(generated)
        first_token = _sample_next_token(
            current_logits,
            generated,
            temperature=0.0,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        generated.append(first_token)
        if first_token == RoleTokenIDs.EOS or len(generated) >= max_new_bytes:
            step_tensor = torch.tensor([[first_token]], dtype=torch.long, device=self.device)
            _, self.state, _ = self.model.forward_streaming(
                step_tensor,
                state=self.state,
                alpha_washout_protection=self.config.alpha_washout_protection,
                sink_tokens=self.config.sink_tokens,
                obs_pin_capacity=self.config.obs_pin_capacity,
                local_ring_capacity=self.config.local_ring_capacity,
                loop_count=target_loops,
                last_loop_kv_cache=self.config.last_loop_kv_cache,
            )
            return current_logits, True

        draft_tokens = [first_token]
        draft_state = self.state
        draft_limit = min(self.config.speculative_draft_bytes, remaining)
        draft_generated = list(generated)
        for _ in range(draft_limit - 1):
            draft_input = torch.tensor([[draft_tokens[-1]]], dtype=torch.long, device=self.device)
            draft_logits, draft_state, _ = self.model.forward_streaming(
                draft_input,
                state=draft_state,
                alpha_washout_protection=self.config.alpha_washout_protection,
                sink_tokens=self.config.sink_tokens,
                obs_pin_capacity=self.config.obs_pin_capacity,
                local_ring_capacity=self.config.local_ring_capacity,
                loop_count=1,
                last_loop_kv_cache=self.config.last_loop_kv_cache,
            )
            proposed = _sample_next_token(
                draft_logits[0, -1, :].float(),
                draft_generated,
                temperature=0.0,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            draft_tokens.append(proposed)
            draft_generated.append(proposed)
            if proposed == RoleTokenIDs.EOS:
                break

        verify_input = torch.tensor([draft_tokens], dtype=torch.long, device=self.device)
        verify_logits, verified_state, _ = self.model.forward_streaming(
            verify_input,
            state=self.state,
            alpha_washout_protection=self.config.alpha_washout_protection,
            sink_tokens=self.config.sink_tokens,
            obs_pin_capacity=self.config.obs_pin_capacity,
            local_ring_capacity=self.config.local_ring_capacity,
            loop_count=target_loops,
            last_loop_kv_cache=self.config.last_loop_kv_cache,
        )
        matched_count = 1
        mismatch_logits: torch.Tensor | None = None
        for offset in range(len(draft_tokens) - 1):
            verified_next = _sample_next_token(
                verify_logits[0, offset, :].float(),
                generated,
                temperature=0.0,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            if verified_next == draft_tokens[offset + 1]:
                generated.append(verified_next)
                matched_count += 1
                if verified_next == RoleTokenIDs.EOS:
                    break
            else:
                mismatch_logits = verify_logits[0, offset, :].float()
                break

        if matched_count == len(draft_tokens):
            self.state = verified_state
            return verify_logits[0, -1, :].float(), generated[-1] == RoleTokenIDs.EOS

        accepted_prefix = torch.tensor(
            [draft_tokens[:matched_count]], dtype=torch.long, device=self.device
        )
        prefix_logits, self.state, _ = self.model.forward_streaming(
            accepted_prefix,
            state=self.state,
            alpha_washout_protection=self.config.alpha_washout_protection,
            sink_tokens=self.config.sink_tokens,
            obs_pin_capacity=self.config.obs_pin_capacity,
            local_ring_capacity=self.config.local_ring_capacity,
            loop_count=target_loops,
            last_loop_kv_cache=self.config.last_loop_kv_cache,
        )
        next_logits = (
            mismatch_logits if mismatch_logits is not None else prefix_logits[0, -1, :].float()
        )
        return next_logits, generated[-1] == RoleTokenIDs.EOS

    @torch.no_grad()
    def react(
        self,
        text: str,
        *,
        image: torch.Tensor | None = None,
        channel: str = "speech",
        speaker_id: int = 1,
        max_new_bytes: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
        repetition_penalty: float = 1.08,
        include_thought: bool = False,
    ) -> BrainReaction:
        was_training = self.model.training
        self.model.eval()
        response_open = self._response_open_tag(include_thought=include_thought)

        target_loops = self.config.inference_loop_count or self.model.config.repeat_passes
        if image is not None:
            prefix_tokens = self.tokenizer.encode("<obs>")
            suffix_tokens = self.tokenizer.encode(
                f"{self._format_inbound_prefix(text, channel, speaker_id)}{response_open}"
            )
            prefix_tensor = torch.tensor([prefix_tokens], dtype=torch.long, device=self.device)
            suffix_tensor = torch.tensor([suffix_tokens], dtype=torch.long, device=self.device)
            image_batch = image.unsqueeze(0).to(self.device) if image.ndim == 3 else image.to(self.device)
            logits, next_state, telemetry = self.model.forward_multimodal_streaming(
                prefix_tensor,
                image_batch,
                suffix_tensor,
                state=self.state,
                alpha_washout_protection=self.config.alpha_washout_protection,
                sink_tokens=self.config.sink_tokens,
                obs_pin_capacity=self.config.obs_pin_capacity,
                local_ring_capacity=self.config.local_ring_capacity,
                loop_count=target_loops,
                last_loop_kv_cache=self.config.last_loop_kv_cache,
            )
        else:
            prompt_tokens = self.tokenizer.encode(
                f"{self._format_inbound_prefix(text, channel, speaker_id)}{response_open}"
            )
            prompt_tensor = torch.tensor([prompt_tokens], dtype=torch.long, device=self.device)
            logits, next_state, telemetry = self.model.forward_streaming(
                prompt_tensor,
                state=self.state,
                alpha_washout_protection=self.config.alpha_washout_protection,
                sink_tokens=self.config.sink_tokens,
                obs_pin_capacity=self.config.obs_pin_capacity,
                local_ring_capacity=self.config.local_ring_capacity,
                loop_count=target_loops,
                last_loop_kv_cache=self.config.last_loop_kv_cache,
            )

        self.state = next_state
        first_logits = logits[0, -1, :].float()
        abstain_probability = float(F.softmax(first_logits, dim=-1)[RoleTokenIDs.ABSTAIN].item())

        generated: list[int] = []
        current_logits = first_logits
        use_speculative = (
            self.config.enable_self_speculative
            and temperature <= 0.0
            and target_loops > 1
            and self.config.speculative_draft_bytes >= 2
        )
        while len(generated) < max_new_bytes:
            if use_speculative:
                current_logits, finished = self._speculative_greedy_step(
                    current_logits,
                    generated,
                    max_new_bytes=max_new_bytes,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    target_loops=target_loops,
                )
                if finished:
                    break
                continue

            next_token = _sample_next_token(
                current_logits,
                generated,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            generated.append(next_token)
            step_tensor = torch.tensor([[next_token]], dtype=torch.long, device=self.device)
            step_logits, self.state, _step_telemetry = self.model.forward_streaming(
                step_tensor,
                state=self.state,
                alpha_washout_protection=self.config.alpha_washout_protection,
                sink_tokens=self.config.sink_tokens,
                obs_pin_capacity=self.config.obs_pin_capacity,
                local_ring_capacity=self.config.local_ring_capacity,
                loop_count=target_loops,
                last_loop_kv_cache=self.config.last_loop_kv_cache,
            )
            if next_token == RoleTokenIDs.EOS:
                break
            current_logits = step_logits[0, -1, :].float()

        if was_training:
            self.model.train()

        emitted_abstain = bool(generated and generated[0] == RoleTokenIDs.ABSTAIN)
        decoded = self.tokenizer.decode(generated)
        clean_text = decoded.replace("<EOS>", "").strip()
        admitted = self._maybe_admit_episode(
            text, clean_text, channel, speaker_id, telemetry, emitted_abstain
        )
        return BrainReaction(
            text=decoded,
            token_ids=generated,
            emitted_abstain=emitted_abstain,
            abstain_probability=abstain_probability,
            telemetry=telemetry,
            admitted_to_episodic=admitted,
        )

    @torch.no_grad()
    def _build_dream_contexts(self, dream_count: int = 4, length: int = 48) -> list[list[int]]:
        contexts: list[list[int]] = []
        rehearsal_texts = [entry.decode("utf-8", errors="ignore") for entry in self.episodic.rehearsal]
        seeds = [
            "<obs>관찰 기록:<speech:1>무슨 일이 있었나요?<speech:0>"
            if self.tokenizer.enable_multi_party_speech
            else "<obs>Observation:<speech>What happened?<answer>",
            "<data>When reasoning from incomplete evidence, ",
            "<data>관찰된 사실과 타인의 주장을 구분할 때 ",
            "<speech:1>Why should we verify before concluding?<speech:0>"
            if self.tokenizer.enable_multi_party_speech
            else "<speech>Why should we verify before concluding?<answer>",
        ]
        for index in range(dream_count):
            if rehearsal_texts and index % 2 == 0:
                seed_text = self.rng.choice(rehearsal_texts)
            else:
                seed_text = seeds[index % len(seeds)]
            tokens = self.tokenizer.encode(seed_text)[:length]
            if len(tokens) < 4:
                tokens = self.tokenizer.encode("<data>Verify every premise carefully.<EOS>")
            contexts.append(tokens)
        return contexts

    def _compute_episodic_ce(self, episode_sequences: list[list[int]]) -> torch.Tensor:
        losses: list[torch.Tensor] = []
        for sequence in episode_sequences:
            if len(sequence) < 2:
                continue
            input_ids = torch.tensor([sequence[:-1]], dtype=torch.long, device=self.device)
            targets = torch.tensor(sequence[1:], dtype=torch.long, device=self.device)
            logits = self.model(input_ids)[0].float()
            losses.append(F.cross_entropy(logits, targets))
        if not losses:
            return torch.tensor(0.0, device=self.device)
        return torch.stack(losses).mean()

    @torch.no_grad()
    def _measure_dream_kl_and_entropy(
        self,
        dream_contexts: list[list[int]],
        teacher_probs: list[torch.Tensor],
        teacher_entropies: list[float],
    ) -> tuple[float, float]:
        kl_values: list[float] = []
        student_entropies: list[float] = []
        for tokens, p_teacher in zip(dream_contexts, teacher_probs):
            input_ids = torch.tensor([tokens], dtype=torch.long, device=self.device)
            logits = self.model(input_ids)[0].float()
            log_q = F.log_softmax(logits, dim=-1)
            q_probs = log_q.exp()
            kl = F.kl_div(log_q, p_teacher.to(self.device), reduction="batchmean")
            kl_values.append(float(kl.item()))
            entropy = float((-(q_probs * log_q).sum(dim=-1)).mean().item())
            student_entropies.append(entropy)
        mean_kl = sum(kl_values) / float(max(1, len(kl_values)))
        mean_teacher_entropy = sum(teacher_entropies) / float(max(1, len(teacher_entropies)))
        mean_student_entropy = sum(student_entropies) / float(max(1, len(student_entropies)))
        entropy_drift = abs(mean_student_entropy - mean_teacher_entropy) / max(
            1e-4, mean_teacher_entropy
        )
        return mean_kl, entropy_drift

    def sleep(
        self,
        budget: str = "nap",
        *,
        steps: int | None = None,
        learning_rate: float = 5e-4,
    ) -> SleepReport:
        if budget not in ("nap", "deep"):
            raise ValueError(f"Unsupported sleep budget: {budget}")
        raw_episodes = list(self.episodic.fresh) or list(self.episodic.rehearsal)
        episode_sequences = [
            self.tokenizer.encode(entry.decode("utf-8", errors="ignore"))
            for entry in raw_episodes
            if entry
        ]
        episode_sequences = [seq for seq in episode_sequences if len(seq) >= 2]
        if not episode_sequences:
            return SleepReport(
                budget=budget,
                merged=False,
                steps_run=0,
                episodic_loss_before=0.0,
                episodic_loss_after=0.0,
                heldout_dream_kl=0.0,
                entropy_drift_ratio=0.0,
                axiom_audit=AxiomAuditResult(True, 0, 0.0, 0.0, len(self.axioms.probes)),
                rollback_reason="no episodic traces queued",
            )

        rank = (
            self.config.sleep_lora_rank_nap
            if budget == "nap"
            else self.config.sleep_lora_rank_deep
        )
        step_count = steps if steps is not None else (4 if budget == "nap" else 10)

        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        adapters = _attach_sleep_lora(self.model, rank=rank)
        lora_parameters: list[nn.Parameter] = []
        for _parent, _attr, adapter in adapters:
            lora_parameters.extend([adapter.lora_a, adapter.lora_b])

        dream_contexts = self._build_dream_contexts(dream_count=4, length=48)
        train_dreams = dream_contexts[:2]
        audit_dreams = dream_contexts[2:]

        self.model.eval()
        _set_lora_scale(adapters, 0.0)
        with torch.no_grad():
            episodic_loss_before = float(self._compute_episodic_ce(episode_sequences).item())
            train_teacher_probs: list[torch.Tensor] = []
            for tokens in train_dreams:
                logits = self.model(torch.tensor([tokens], dtype=torch.long, device=self.device))[0].float()
                train_teacher_probs.append(F.softmax(logits, dim=-1).detach().cpu())
            audit_teacher_probs: list[torch.Tensor] = []
            audit_teacher_entropies: list[float] = []
            for tokens in audit_dreams:
                logits = self.model(torch.tensor([tokens], dtype=torch.long, device=self.device))[0].float()
                probs = F.softmax(logits, dim=-1)
                log_probs = F.log_softmax(logits, dim=-1)
                audit_teacher_probs.append(probs.detach().cpu())
                audit_teacher_entropies.append(float((-(probs * log_probs).sum(dim=-1)).mean().item()))

        optimizer = torch.optim.AdamW(lora_parameters, lr=learning_rate, weight_decay=0.0)
        _set_lora_scale(adapters, 1.0)
        self.model.train()

        finite_ok = True
        for _ in range(step_count):
            optimizer.zero_grad(set_to_none=True)
            batch_episodes = (
                self.rng.sample(episode_sequences, min(4, len(episode_sequences)))
            )
            episodic_loss = self._compute_episodic_ce(batch_episodes)

            dream_losses: list[torch.Tensor] = []
            for tokens, p_teacher in zip(train_dreams, train_teacher_probs):
                logits = self.model(torch.tensor([tokens], dtype=torch.long, device=self.device))[0].float()
                log_q = F.log_softmax(logits, dim=-1)
                dream_losses.append(F.kl_div(log_q, p_teacher.to(self.device), reduction="batchmean"))
            dream_kl = (
                torch.stack(dream_losses).mean()
                if dream_losses
                else torch.tensor(0.0, device=self.device)
            )

            axiom_subset = (
                self.rng.sample(range(len(self.axioms.probes)), min(8, len(self.axioms.probes)))
                if self.axioms.probes
                else []
            )
            axiom_kl = self.axioms.compute_weighted_kl_loss(
                self.model, self.device, subset_indices=axiom_subset
            )

            depth_loss = torch.tensor(0.0, device=self.device)
            teacher_loops = self.config.inference_loop_count or self.model.config.repeat_passes
            if self.config.sleep_depth_distill_weight > 0.0 and teacher_loops > 1 and batch_episodes:
                sample_sequence = torch.tensor(
                    [batch_episodes[0]], dtype=torch.long, device=self.device
                )
                depth_loss, _depth_metrics = compute_depth_distillation_loss(
                    self.model,
                    sample_sequence,
                    student_loops=1,
                    teacher_loops=teacher_loops,
                )

            total_loss = (
                episodic_loss
                + self.config.dream_kl_weight * dream_kl
                + self.config.axiom_kl_weight * axiom_kl
                + self.config.sleep_depth_distill_weight * depth_loss
            )
            if not torch.isfinite(total_loss):
                finite_ok = False
                break
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_parameters, 1.0)
            optimizer.step()

            for _parent, _attr, adapter in adapters:
                clip_lora_spectral_norm(
                    adapter.lora_b,
                    adapter.lora_a,
                    max_spectral_norm=self.config.spectral_epsilon * adapter.base_spectral_norm,
                )

        self.model.eval()
        with torch.no_grad():
            episodic_loss_after = float(self._compute_episodic_ce(episode_sequences).item())
            heldout_dream_kl, entropy_drift = self._measure_dream_kl_and_entropy(
                audit_dreams, audit_teacher_probs, audit_teacher_entropies
            )
            axiom_audit = self.axioms.audit(
                self.model, self.device, max_rank12_kl=self.config.max_rank12_axiom_kl
            )

        rollback_reason = ""
        if not finite_ok or not math.isfinite(episodic_loss_after) or not math.isfinite(heldout_dream_kl):
            rollback_reason = "non-finite sleep update"
        elif heldout_dream_kl > self.config.max_audit_dream_kl:
            rollback_reason = (
                f"heldout dream KL {heldout_dream_kl:.4f} exceeded {self.config.max_audit_dream_kl:.4f}"
            )
        elif entropy_drift > self.config.max_entropy_drift_ratio:
            rollback_reason = (
                f"entropy drift {entropy_drift:.4f} exceeded {self.config.max_entropy_drift_ratio:.4f}"
            )
        elif episodic_loss_after > episodic_loss_before + 1e-4:
            rollback_reason = (
                f"episodic loss did not improve ({episodic_loss_before:.4f} -> {episodic_loss_after:.4f})"
            )
        elif not axiom_audit.passed:
            rollback_reason = f"Layer 0 axiom audit failed: {axiom_audit.failure_reason}"

        merged = not rollback_reason
        _detach_sleep_lora(adapters, merge=merged)
        for parameter in self.model.parameters():
            parameter.requires_grad_(True)

        if merged:
            self.sleep_cycles += 1
            self.state.consolidate_after_sleep(
                keep_pinned_kv=self.config.persist_attention_kv,
                sink_tokens=self.config.sink_tokens,
            )
            self.episodic.promote_fresh_into_rehearsal(self.rng)

        return SleepReport(
            budget=budget,
            merged=merged,
            steps_run=step_count,
            episodic_loss_before=round(episodic_loss_before, 4),
            episodic_loss_after=round(episodic_loss_after, 4),
            heldout_dream_kl=round(heldout_dream_kl, 4),
            entropy_drift_ratio=round(entropy_drift, 4),
            axiom_audit=axiom_audit,
            rollback_reason=rollback_reason,
        )

    def save(self, snapshot_directory: Path) -> Path:
        target_dir = Path(snapshot_directory)
        staging_dir = target_dir.parent / f".{target_dir.name}.tmp.{os.getpid()}"
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)

        save_cognitive_checkpoint(self.model, staging_dir, metadata={"sleep_cycles": self.sleep_cycles})
        from safetensors.torch import save_file

        save_file(
            self.state.to_safetensors_dict(persist_attention_kv=self.config.persist_attention_kv),
            str(staging_dir / "state.safetensors"),
        )
        (staging_dir / "episodic.bin").write_bytes(self.episodic.to_bytes())
        axioms_sha256 = self.axioms.save_sealed(staging_dir / "axioms.safetensors")

        manifest = {
            "schema_version": 1,
            "speech_protocol": "multiparty" if self.tokenizer.enable_multi_party_speech else "legacy",
            "visual_stem_kind": self.model.visual_stem_kind if self.model.visual_cortex is not None else None,
            "enable_elastic_loop": self.model.elastic_loop is not None,
            "model_config": asdict(self.model.config),
            "mixer_loop_count": self.model.mixer_loop_count,
            "living_config": asdict(self.config),
            "bytes_lived": self.state.bytes_lived,
            "sleep_cycles": self.sleep_cycles,
            "axioms_sha256": axioms_sha256,
        }
        (staging_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        backup_dir = target_dir.parent / f".{target_dir.name}.prev.{os.getpid()}"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        if target_dir.exists():
            os.replace(target_dir, backup_dir)
        os.replace(staging_dir, target_dir)
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        return target_dir

    @classmethod
    def load(cls, snapshot_directory: Path, device: torch.device | str = "cpu") -> LivingHIRPA:
        target_dir = Path(snapshot_directory)
        resolved_device = torch.device(device)
        manifest = json.loads((target_dir / "manifest.json").read_text(encoding="utf-8"))
        model_config = CognitiveCoreConfig(**manifest["model_config"])
        living_config = LivingBrainConfig(**manifest["living_config"])
        enable_multi_party = manifest.get("speech_protocol") == "multiparty"
        tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=enable_multi_party)

        state_dict = load_file(str(target_dir / "model.safetensors"), device=str(resolved_device))
        stem_kind = manifest.get("visual_stem_kind") or detect_visual_stem_kind(state_dict)
        has_elastic = bool(manifest.get("enable_elastic_loop")) or detect_elastic_loop(state_dict)
        model = ZeroTrustDualDoorHIRPA(
            model_config,
            mixer_loop_count=int(manifest.get("mixer_loop_count", 2)),
            enable_vision=stem_kind is not None,
            visual_stem_kind=stem_kind or "clifford",
            enable_elastic_loop=has_elastic,
        ).to(resolved_device)
        model.load_state_dict(state_dict, strict=True)

        raw_state = load_file(str(target_dir / "state.safetensors"), device="cpu")
        brain_state = StreamingBrainState.from_safetensors_dict(raw_state, device=resolved_device)
        episodic = EpisodicRingBuffer.from_bytes((target_dir / "episodic.bin").read_bytes())
        axioms = CoreAxiomBundle.load_sealed(
            target_dir / "axioms.safetensors",
            expected_sha256=manifest.get("axioms_sha256"),
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            device=resolved_device,
            config=living_config,
            state=brain_state,
            episodic=episodic,
            axioms=axioms,
            sleep_cycles=int(manifest.get("sleep_cycles", 0)),
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_directory: Path,
        *,
        device: torch.device | str = "cpu",
        axioms_jsonl: Path | None = None,
        config: LivingBrainConfig | None = None,
        upgrade_to_multiparty: bool = False,
        max_axiom_probes: int = 0,
    ) -> LivingHIRPA:
        target_dir = Path(checkpoint_directory)
        resolved_device = torch.device(device)
        state_dict = load_file(str(target_dir / "model.safetensors"), device=str(resolved_device))
        detected_protocol = detect_speech_protocol(state_dict)
        use_multiparty = detected_protocol == "multiparty" or upgrade_to_multiparty
        tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=use_multiparty)

        payload = json.loads((target_dir / "config.json").read_text(encoding="utf-8"))
        cfg_dict = dict(payload.get("config", {}))
        cfg_dict["vocab_size"] = tokenizer.vocab_size
        model_config = CognitiveCoreConfig(**cfg_dict)
        stem_kind = detect_visual_stem_kind(state_dict)
        has_elastic = detect_elastic_loop(state_dict)

        model = ZeroTrustDualDoorHIRPA(
            model_config,
            mixer_loop_count=2,
            enable_vision=stem_kind is not None,
            visual_stem_kind=stem_kind or "clifford",
            enable_elastic_loop=has_elastic,
        ).to(resolved_device)
        load_state_dict_upgrading_protocol(model, state_dict)

        axioms = (
            CoreAxiomBundle.compile_from_jsonl(
                model, tokenizer, axioms_jsonl, resolved_device, max_probes=max_axiom_probes
            )
            if axioms_jsonl is not None and axioms_jsonl.exists()
            else CoreAxiomBundle([])
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            device=resolved_device,
            config=config or LivingBrainConfig(),
            axioms=axioms,
        )
