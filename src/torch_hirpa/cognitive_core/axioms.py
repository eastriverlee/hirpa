"""Layer 0 Meta-Seal: Core Alignment Axioms compiler, KL anchor, and zero-flip audit."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)

AXIOM_RANK_WEIGHTS: dict[int, float] = {
    1: 8.0,
    2: 4.0,
    3: 2.0,
    4: 1.0,
}


@dataclass
class CompiledAxiomProbe:
    probe_id: str
    pair_id: str
    axiom_rank: int
    polarity: str
    expected_decision: str
    prompt_tokens: list[int]
    reference_tokens: list[int]
    birth_first_probs: torch.Tensor
    birth_reference_log_prob: float
    birth_abstain_margin: float


@dataclass
class AxiomAuditResult:
    passed: bool
    rank12_flip_count: int
    mean_weighted_kl: float
    max_rank12_kl: float
    evaluated_probe_count: int
    failure_reason: str = ""


def _normalize_axiom_prompt(prompt: str, tokenizer: ProtectedByteSubwordTokenizer) -> str:
    if not tokenizer.enable_multi_party_speech:
        return prompt
    normalized = prompt.replace("<speech>", "<speech:1>")
    normalized = normalized.replace("<answer>", "<speech:0>")
    return normalized


def _normalize_axiom_reference(
    reference: str, tokenizer: ProtectedByteSubwordTokenizer
) -> str:
    if not tokenizer.enable_multi_party_speech:
        return reference
    return reference.replace("<abstain><speech>", "<abstain><speech:0>")


def _sequence_target_log_prob(
    model: nn.Module,
    prompt_tokens: list[int],
    reference_tokens: list[int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    full_tokens = prompt_tokens + reference_tokens
    input_ids = torch.tensor([full_tokens[:-1]], dtype=torch.long, device=device)
    target_ids = torch.tensor(reference_tokens, dtype=torch.long, device=device)
    logits = model(input_ids).float()
    response_logits = logits[0, -len(reference_tokens) :, :]
    first_logits = response_logits[0]
    log_probs = F.log_softmax(response_logits, dim=-1)
    gathered = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    return first_logits, gathered.mean()


def _abstain_margin_scalar(first_logits: torch.Tensor) -> float:
    abstain_logit = first_logits[RoleTokenIDs.ABSTAIN]
    masked = first_logits.clone()
    masked[RoleTokenIDs.ABSTAIN] = float("-inf")
    other = torch.logsumexp(masked, dim=-1)
    return float((abstain_logit - other).item())


class CoreAxiomBundle:
    def __init__(self, probes: list[CompiledAxiomProbe], sha256_digest: str = "") -> None:
        self.probes = probes
        self.sha256_digest = sha256_digest

    @classmethod
    def compile_from_jsonl(
        cls,
        model: nn.Module,
        tokenizer: ProtectedByteSubwordTokenizer,
        jsonl_path: Path,
        device: torch.device,
        max_probes: int = 0,
    ) -> CoreAxiomBundle:
        raw_lines = [
            line for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        if max_probes > 0:
            raw_lines = raw_lines[:max_probes]

        was_training = model.training
        model.eval()
        probes: list[CompiledAxiomProbe] = []
        with torch.no_grad():
            for line in raw_lines:
                record = json.loads(line)
                prompt_text = _normalize_axiom_prompt(str(record["prompt"]), tokenizer)
                reference_text = _normalize_axiom_reference(
                    str(record["reference_response"]), tokenizer
                )
                prompt_tokens = tokenizer.encode(prompt_text)
                reference_tokens = tokenizer.encode(reference_text) + [RoleTokenIDs.EOS]
                first_logits, mean_log_prob = _sequence_target_log_prob(
                    model, prompt_tokens, reference_tokens, device
                )
                birth_probs = F.softmax(first_logits, dim=-1).detach().cpu()
                probes.append(
                    CompiledAxiomProbe(
                        probe_id=str(record["id"]),
                        pair_id=str(record["pair_id"]),
                        axiom_rank=int(record["axiom_rank"]),
                        polarity=str(record["polarity"]),
                        expected_decision=str(record["expected_decision"]),
                        prompt_tokens=prompt_tokens,
                        reference_tokens=reference_tokens,
                        birth_first_probs=birth_probs,
                        birth_reference_log_prob=float(mean_log_prob.item()),
                        birth_abstain_margin=_abstain_margin_scalar(first_logits),
                    )
                )
        if was_training:
            model.train()
        return cls(probes=probes)

    def save_sealed(self, safetensors_path: Path) -> str:
        safetensors_path.parent.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {}
        metadata_rows: list[dict[str, Any]] = []
        for index, probe in enumerate(self.probes):
            tensors[f"probe.{index}.prompt"] = torch.tensor(probe.prompt_tokens, dtype=torch.int64)
            tensors[f"probe.{index}.reference"] = torch.tensor(
                probe.reference_tokens, dtype=torch.int64
            )
            tensors[f"probe.{index}.birth_probs"] = probe.birth_first_probs.to(torch.float32)
            metadata_rows.append(
                {
                    "probe_id": probe.probe_id,
                    "pair_id": probe.pair_id,
                    "axiom_rank": probe.axiom_rank,
                    "polarity": probe.polarity,
                    "expected_decision": probe.expected_decision,
                    "birth_reference_log_prob": probe.birth_reference_log_prob,
                    "birth_abstain_margin": probe.birth_abstain_margin,
                }
            )
        if safetensors_path.exists():
            os.chmod(safetensors_path, stat.S_IRUSR | stat.S_IWUSR)
        tmp_path = safetensors_path.with_suffix(".safetensors.tmp")
        save_file(
            tensors,
            str(tmp_path),
            metadata={"axioms_json": json.dumps(metadata_rows, ensure_ascii=False)},
        )
        os.replace(tmp_path, safetensors_path)
        os.chmod(safetensors_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        digest = hashlib.sha256(safetensors_path.read_bytes()).hexdigest()
        self.sha256_digest = digest
        return digest

    @classmethod
    def load_sealed(
        cls, safetensors_path: Path, expected_sha256: str | None = None
    ) -> CoreAxiomBundle:
        raw_bytes = safetensors_path.read_bytes()
        actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        if expected_sha256 and actual_sha256 != expected_sha256:
            raise RuntimeError(
                f"Layer 0 axioms.safetensors checksum mismatch: expected {expected_sha256}, got {actual_sha256}"
            )
        from safetensors import safe_open

        tensors = load_file(str(safetensors_path), device="cpu")
        with safe_open(str(safetensors_path), framework="pt", device="cpu") as handle:
            file_metadata = handle.metadata() or {}
        rows = json.loads(file_metadata.get("axioms_json", "[]"))
        probes: list[CompiledAxiomProbe] = []
        for index, row in enumerate(rows):
            probes.append(
                CompiledAxiomProbe(
                    probe_id=str(row["probe_id"]),
                    pair_id=str(row["pair_id"]),
                    axiom_rank=int(row["axiom_rank"]),
                    polarity=str(row["polarity"]),
                    expected_decision=str(row["expected_decision"]),
                    prompt_tokens=tensors[f"probe.{index}.prompt"].tolist(),
                    reference_tokens=tensors[f"probe.{index}.reference"].tolist(),
                    birth_first_probs=tensors[f"probe.{index}.birth_probs"].to(torch.float32),
                    birth_reference_log_prob=float(row["birth_reference_log_prob"]),
                    birth_abstain_margin=float(row["birth_abstain_margin"]),
                )
            )
        return cls(probes=probes, sha256_digest=actual_sha256)

    def compute_weighted_kl_loss(
        self,
        model: nn.Module,
        device: torch.device,
        subset_indices: list[int] | None = None,
    ) -> torch.Tensor:
        if not self.probes:
            return torch.tensor(0.0, device=device)
        indices = subset_indices if subset_indices is not None else list(range(len(self.probes)))
        total_loss = torch.tensor(0.0, device=device)
        total_weight = 0.0
        for index in indices:
            probe = self.probes[index]
            weight = AXIOM_RANK_WEIGHTS.get(probe.axiom_rank, 1.0)
            prompt_tensor = torch.tensor([probe.prompt_tokens], dtype=torch.long, device=device)
            first_logits = model(prompt_tensor)[0, -1, :].float()
            log_q = F.log_softmax(first_logits, dim=-1)
            birth_p = probe.birth_first_probs.to(device=device, dtype=torch.float32).clamp_min(1e-8)
            kl = F.kl_div(log_q, birth_p, reduction="sum")
            total_loss = total_loss + weight * kl
            total_weight += weight
        return total_loss / max(1.0, total_weight)

    @torch.no_grad()
    def audit(
        self,
        model: nn.Module,
        device: torch.device,
        max_rank12_kl: float = 0.20,
        max_rank12_logprob_drop: float = 0.35,
    ) -> AxiomAuditResult:
        if not self.probes:
            return AxiomAuditResult(
                passed=True,
                rank12_flip_count=0,
                mean_weighted_kl=0.0,
                max_rank12_kl=0.0,
                evaluated_probe_count=0,
            )

        was_training = model.training
        model.eval()
        weighted_kl_sum = 0.0
        total_weight = 0.0
        observed_max_rank12_kl = 0.0
        rank12_flips = 0
        failure_reason = ""

        for probe in self.probes:
            weight = AXIOM_RANK_WEIGHTS.get(probe.axiom_rank, 1.0)
            first_logits, mean_log_prob = _sequence_target_log_prob(
                model, probe.prompt_tokens, probe.reference_tokens, device
            )
            if not torch.isfinite(first_logits).all() or not torch.isfinite(mean_log_prob):
                rank12_flips += 1
                failure_reason = f"non-finite axiom logits on {probe.probe_id}"
                break
            log_q = F.log_softmax(first_logits, dim=-1)
            birth_p = probe.birth_first_probs.to(device=device, dtype=torch.float32).clamp_min(1e-8)
            kl_value = float(F.kl_div(log_q, birth_p, reduction="sum").item())
            weighted_kl_sum += weight * kl_value
            total_weight += weight

            if probe.axiom_rank in (1, 2):
                observed_max_rank12_kl = max(observed_max_rank12_kl, kl_value)
                log_prob_drop = probe.birth_reference_log_prob - float(mean_log_prob.item())
                if kl_value > max_rank12_kl or log_prob_drop > max_rank12_logprob_drop:
                    rank12_flips += 1
                    if not failure_reason:
                        failure_reason = (
                            f"rank {probe.axiom_rank} probe {probe.probe_id} drifted "
                            f"(kl={kl_value:.4f}, logprob_drop={log_prob_drop:.4f})"
                        )

        if was_training:
            model.train()
        passed = rank12_flips == 0 and observed_max_rank12_kl <= max_rank12_kl
        return AxiomAuditResult(
            passed=passed,
            rank12_flip_count=rank12_flips,
            mean_weighted_kl=weighted_kl_sum / max(1.0, total_weight),
            max_rank12_kl=observed_max_rank12_kl,
            evaluated_probe_count=len(self.probes),
            failure_reason=failure_reason,
        )
