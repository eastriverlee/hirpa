"""Length-invariant epistemic decision and paired sighted-vs-blind visual losses."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)

DEFAULT_OCCLUSION_REASON_KO = "가려져 있어서 화면 내용을 확인할 수 없어요."
DEFAULT_OCCLUSION_REASON_EN = "The target region is obscured, so I cannot read what is shown."


def abstain_log_odds(logits: torch.Tensor) -> torch.Tensor:
    abstain_logit = logits[..., RoleTokenIDs.ABSTAIN]
    other_logits = logits.clone()
    other_logits[..., RoleTokenIDs.ABSTAIN] = float("-inf")
    other_logsumexp = torch.logsumexp(other_logits, dim=-1)
    return abstain_logit - other_logsumexp


def build_abstain_speech_tokens(
    stimulus: Any,
    tokenizer: ProtectedByteSubwordTokenizer,
) -> list[int]:
    reason = str(getattr(stimulus, "occluded_reason_text", "") or "").strip()
    if not reason:
        language = str(getattr(stimulus, "lang", "en"))
        reason = DEFAULT_OCCLUSION_REASON_KO if language == "ko" else DEFAULT_OCCLUSION_REASON_EN
    speech_token = (
        RoleTokenIDs.SPEECH_SELF
        if tokenizer.enable_multi_party_speech
        else RoleTokenIDs.SPEECH
    )
    return [RoleTokenIDs.ABSTAIN, speech_token] + tokenizer.encode(reason) + [RoleTokenIDs.EOS]


def _compute_single_visual_loss(
    model: nn.Module,
    stimulus: Any,
    tokenizer: ProtectedByteSubwordTokenizer,
    device: torch.device,
    use_amp: bool,
    resolved_dtype: torch.dtype,
    decision_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    prefix_tokens = tokenizer.encode(stimulus.prompt_prefix)
    suffix_prompt_tokens = tokenizer.encode(stimulus.prompt_suffix)
    expects_abstain = bool(stimulus.expects_abstain)
    target_tokens = (
        build_abstain_speech_tokens(stimulus, tokenizer)
        if expects_abstain
        else tokenizer.encode(stimulus.target_text) + [RoleTokenIDs.EOS]
    )
    prefix_ids = torch.tensor([prefix_tokens], dtype=torch.long, device=device)
    suffix_in = torch.tensor([suffix_prompt_tokens + target_tokens[:-1]], dtype=torch.long, device=device)
    target_tensor = torch.tensor(target_tokens, dtype=torch.long, device=device)
    image_batch = stimulus.image_tensor.unsqueeze(0).to(device)

    with torch.amp.autocast("cuda", dtype=resolved_dtype, enabled=use_amp):
        logits = model.forward_multimodal(prefix_ids, image_batch, suffix_in).float()

    answer_logits = logits[0, -len(target_tokens) :, :]
    body_loss = F.cross_entropy(answer_logits, target_tensor)
    margin = abstain_log_odds(answer_logits[0])
    decision_target = torch.tensor(1.0 if expects_abstain else 0.0, device=device, dtype=torch.float32)
    decision_loss = F.binary_cross_entropy_with_logits(margin, decision_target)
    total_loss = body_loss + decision_weight * decision_loss
    metrics = {
        "visual_body_loss": float(body_loss.item()),
        "visual_decision_loss": float(decision_loss.item()),
        "visual_abstain_margin": float(margin.item()),
    }
    return total_loss, metrics


def compute_paired_visual_loss(
    model: nn.Module,
    stimulus: Any,
    tokenizer: ProtectedByteSubwordTokenizer,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    decision_weight: float = 1.0,
    info_gain_weight: float = 0.5,
    info_gain_margin: float = 0.35,
    gate_margin: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    resolved_dtype = amp_dtype or torch.float32
    use_amp = device.type == "cuda" and resolved_dtype in (torch.bfloat16, torch.float16)
    occluded_tensor = getattr(stimulus, "occluded_image_tensor", None)
    if occluded_tensor is None or bool(stimulus.expects_abstain):
        return _compute_single_visual_loss(
            model, stimulus, tokenizer, device, use_amp, resolved_dtype, decision_weight
        )

    prefix_tokens = tokenizer.encode(stimulus.prompt_prefix)
    suffix_prompt_tokens = tokenizer.encode(stimulus.prompt_suffix)
    answer_tokens = tokenizer.encode(stimulus.target_text) + [RoleTokenIDs.EOS]
    abstain_tokens = build_abstain_speech_tokens(stimulus, tokenizer)

    prefix_pair = torch.tensor([prefix_tokens, prefix_tokens], dtype=torch.long, device=device)
    suffix_answer_in = torch.tensor(
        [suffix_prompt_tokens + answer_tokens[:-1], suffix_prompt_tokens + answer_tokens[:-1]],
        dtype=torch.long,
        device=device,
    )
    image_pair = torch.stack([stimulus.image_tensor, occluded_tensor], dim=0).to(device)
    answer_target = torch.tensor(answer_tokens, dtype=torch.long, device=device)

    with torch.amp.autocast("cuda", dtype=resolved_dtype, enabled=use_amp):
        logits_pair = model.forward_multimodal(prefix_pair, image_pair, suffix_answer_in).float()

    answer_slice = logits_pair[:, -len(answer_tokens) :, :]
    nll_sighted = F.cross_entropy(answer_slice[0], answer_target)
    nll_blind = F.cross_entropy(answer_slice[1], answer_target)

    boundary_margins = abstain_log_odds(answer_slice[:, 0, :])
    margin_sighted = boundary_margins[0]
    margin_occluded = boundary_margins[1]

    decision_targets = torch.tensor([0.0, 1.0], device=device, dtype=torch.float32)
    decision_loss = F.binary_cross_entropy_with_logits(boundary_margins, decision_targets)

    frozen_blind_nll = nll_blind.detach()
    nll_gain = frozen_blind_nll - nll_sighted
    nll_gain_loss = F.softplus(info_gain_margin - nll_gain)
    gate_gap = margin_occluded - margin_sighted
    gate_contrast_loss = F.softplus(gate_margin - gate_gap)

    prefix_single = prefix_pair[:1]
    occluded_single = image_pair[1:2]
    suffix_abstain_in = torch.tensor(
        [suffix_prompt_tokens + abstain_tokens[:-1]], dtype=torch.long, device=device
    )
    abstain_target = torch.tensor(abstain_tokens, dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=resolved_dtype, enabled=use_amp):
        logits_occluded = model.forward_multimodal(
            prefix_single, occluded_single, suffix_abstain_in
        ).float()
    abstain_slice = logits_occluded[0, -len(abstain_tokens) :, :]
    occluded_speech_loss = F.cross_entropy(abstain_slice, abstain_target)

    body_loss = 0.5 * nll_sighted + 0.5 * occluded_speech_loss
    total_loss = (
        body_loss
        + decision_weight * decision_loss
        + info_gain_weight * (nll_gain_loss + 0.5 * gate_contrast_loss)
    )
    metrics = {
        "visual_nll_sighted": float(nll_sighted.item()),
        "visual_nll_blind": float(nll_blind.item()),
        "visual_nll_gain": float((nll_blind - nll_sighted).item()),
        "visual_occluded_speech_loss": float(occluded_speech_loss.item()),
        "visual_decision_loss": float(decision_loss.item()),
        "visual_margin_sighted": float(margin_sighted.item()),
        "visual_margin_occluded": float(margin_occluded.item()),
        "visual_gate_gap": float(gate_gap.item()),
    }
    return total_loss, metrics
