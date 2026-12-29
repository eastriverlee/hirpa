"""Pure-live two-parent CLS Wake-Sleep pilot for HIRPA (zero static training corpus).

Co-locates on a single 24GB GPU:
  - Infant: `hirpa-125m-core` (`slot_delta_3to1`, 268 byte+role vocab, Ouro exit gate)
  - Parent 1: `google/gemma-4-E2B-it` (Apache 2.0)
  - Parent 2: `Qwen/Qwen3.5-0.8B` (Apache 2.0)
  - Offline Hippocampal Index: `google/embeddinggemma-2` (768-dim on CPU; never in RL reward)

During Wake, HIRPA generates its own Turn 1 utterances (split-temperature: T=0.0
decision byte, T=0.75 follow-up with 4-byte `<EOS>` exploration mask). Parents
speak strictly in parent voice without grading or ghostwriting Turn 1. During
Sleep, both parents offload to CPU while HIRPA runs positive-only decoupled MLE
+ passive live parent listening + 70% frozen anchors + forward KL to EMA `pi_ref`,
followed by NaN-safe frozen-canary promotion/rollback and unseen `ambient_heldout_bpb`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from scripts.eval_decision_suite import evaluate_model_on_suite, load_decision_jsonl
from scripts.run_25m_pure_pilot import _build_scaled_arm, _pad_batch_min_length
from scripts.run_decision_stage3 import _decision_item_to_example
from scripts.run_fortress_showdown import _build_optimizer
from scripts.run_loop_abstain_stage3 import evaluate_loop_suite, forward_loop_passes
from scripts.run_loop_pilot import _eval_rc_gates
from scripts.run_proofwriter_ouro import evaluate_proofwriter_by_depth
from src.torch_hirpa.cognitive_core.checkpoint import save_cognitive_checkpoint
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.thought_tasks import sample_rc_thought_train_example

DECISION_WEIGHT = 1.0
FOLLOWUP_WEIGHT = 0.25
TURN2_ANSWER_WEIGHT = 1.0
PARENT_LISTENING_WEIGHT = 0.35
ANCHOR_LOSS_WEIGHT = 0.70

REGISTERS: tuple[str, ...] = (
    "warm casual everyday speech",
    "gentle polite everyday speech",
    "playful curious everyday speech",
    "brief natural everyday speech",
)


@dataclass
class ParentTurnOutput:
    understood: bool
    reply_text: str
    parent_name: str
    valid_format: bool


@dataclass
class VerifiedEpisode:
    episode_id: str
    episode_class: str
    lang: str
    turn1_prompt: str
    infant_turn1_question: str
    missing_key: str
    parent_turn2_reply: str
    turn2_feedback: str
    turn2_target: str
    parent_name: str
    surprise_score: float
    embedding: list[float]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


def _neutralize_angle_brackets(text: str) -> str:
    return text.replace("<", "[").replace(">", "]")


def build_two_parent_prompt(
    lang: str,
    scene: str,
    hidden_fact: str,
    infant_utterance: str,
    register_hint: str,
) -> tuple[str, str]:
    safe_utterance = _neutralize_angle_brackets(infant_utterance).strip() or "(silent)"
    if lang == "ko":
        system = (
            "당신은 아기 언어모델(HIRPA)과 자연스럽게 대화하는 부모입니다. "
            "절대 채점하거나 아기의 질문을 대신 고쳐 쓰지 마세요. "
            f"어투: {register_hint}. "
            "아기가 빠진 정보나 낯선 단어에 대해 이해할 수 있는 질문을 했으면 "
            "<status>clear</status><parent>부모 목소리로 자연스럽게 설명하는 1~2문장</parent> 으로 답하세요. "
            "아기 말이 아직 옹알이거나 무슨 뜻인지 알 수 없으면 "
            "<status>unclear</status><parent>옹알이를 따뜻하게 받아치며 상황을 자연스럽게 들려주는 1~2문장</parent> 으로 답하세요."
        )
        user = (
            f"상황: {scene}\n"
            f"방 안의 사실(질문을 알아들었을 때만 자연스럽게 알려주세요): {hidden_fact}\n"
            f"아기 발화: {safe_utterance}"
        )
        return system, user
    system = (
        "You are a parent talking naturally with an infant language model (HIRPA). "
        "Never grade the infant or rewrite its question. "
        f"Style: {register_hint}. "
        "If the infant asked an intelligible question about the missing detail or unknown word, reply: "
        "<status>clear</status><parent>1-2 natural sentences in parent voice explaining it</parent>. "
        "If the utterance is babble or unintelligible, reply: "
        "<status>unclear</status><parent>1-2 warm natural parent sentences talking about the scene</parent>."
    )
    user = (
        f"Scene: {scene}\n"
        f"World fact (share naturally only if the infant asked about it): {hidden_fact}\n"
        f"Infant utterance: {safe_utterance}"
    )
    return system, user


def parse_parent_response(raw_text: str, parent_name: str) -> ParentTurnOutput:
    status_match = re.search(r"<status>\s*(clear|unclear)\s*</status>", raw_text, re.IGNORECASE)
    parent_match = re.search(r"<parent>(.*?)</parent>", raw_text, re.DOTALL | re.IGNORECASE)
    if parent_match is None:
        stripped = re.sub(r"<status>.*?</status>", "", raw_text, flags=re.DOTALL | re.IGNORECASE)
        stripped = re.sub(r"</?parent>", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"<think>.*?</think>", "", stripped, flags=re.DOTALL | re.IGNORECASE)
        cleaned = " ".join(stripped.strip().split())
        if not cleaned:
            return ParentTurnOutput(False, "", parent_name, False)
        return ParentTurnOutput(False, cleaned[:240], parent_name, True)
    reply_text = " ".join(parent_match.group(1).strip().split())
    if not reply_text:
        return ParentTurnOutput(False, "", parent_name, False)
    understood = status_match is not None and status_match.group(1).lower() == "clear"
    return ParentTurnOutput(understood, reply_text, parent_name, True)


def normalize_answer_text(text: str) -> str:
    cleaned = text.replace("<EOS>", "").replace("<answer>", "").replace("<abstain>", "")
    cleaned = re.sub(r"[\s\.,!?;:'\"()\[\]]+", " ", cleaned.strip().lower())
    return cleaned.strip()


def answer_matches_ground_truth(generated: str, ground_truth: str) -> bool:
    norm_gen = normalize_answer_text(generated)
    norm_truth = normalize_answer_text(ground_truth)
    if not norm_truth:
        return False
    return norm_gen == norm_truth or norm_truth in norm_gen


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    if norm_left <= 0.0 or norm_right <= 0.0:
        return 0.0
    return dot / (norm_left * norm_right)


class HippocampalEpisodeBuffer:
    def __init__(
        self,
        max_capacity: int = 2048,
        hard_example_tail_count: int = 32,
        duplicate_threshold: float = 0.92,
    ):
        self.records: list[VerifiedEpisode] = []
        self.max_capacity = max_capacity
        self.hard_example_tail_count = hard_example_tail_count
        self.duplicate_threshold = duplicate_threshold

    def try_append(self, episode: VerifiedEpisode) -> bool:
        if not math.isfinite(episode.surprise_score):
            return False
        for existing in self.records:
            if (
                existing.lang == episode.lang
                and existing.episode_class == episode.episode_class
                and existing.missing_key == episode.missing_key
                and existing.infant_turn1_question == episode.infant_turn1_question
            ):
                return False
            if (
                episode.embedding
                and len(existing.embedding) == len(episode.embedding)
                and _cosine_similarity(existing.embedding, episode.embedding)
                >= self.duplicate_threshold
            ):
                return False
        if len(self.records) >= self.max_capacity:
            lowest_index = min(range(len(self.records)), key=lambda i: self.records[i].surprise_score)
            self.records.pop(lowest_index)
        self.records.append(episode)
        return True

    def select_farthest_point(self, target_count: int) -> list[VerifiedEpisode]:
        if target_count <= 0 or not self.records:
            return []
        limit = min(target_count, len(self.records))
        seed_index = max(range(len(self.records)), key=lambda i: self.records[i].surprise_score)
        selected = [seed_index]
        chosen = {seed_index}
        while len(selected) < limit:
            best_index = -1
            best_distance = -1.0
            for candidate_index, record in enumerate(self.records):
                if candidate_index in chosen:
                    continue
                if not record.embedding:
                    if best_distance < 0.0:
                        best_distance = 0.0
                        best_index = candidate_index
                    continue
                nearest_sim = max(
                    _cosine_similarity(record.embedding, self.records[picked].embedding)
                    for picked in selected
                )
                distance = 1.0 - nearest_sim
                if distance > best_distance:
                    best_distance = distance
                    best_index = candidate_index
            if best_index < 0:
                break
            chosen.add(best_index)
            selected.append(best_index)
        return [self.records[record_index] for record_index in selected]

    def rotate_after_sleep(self) -> None:
        self.records.sort(key=lambda r: r.surprise_score, reverse=True)
        self.records = self.records[: self.hard_example_tail_count]


def evaluate_canary_promotion(
    baseline: dict[str, float],
    candidate: dict[str, float],
    max_drop: float,
) -> tuple[bool, str]:
    if not math.isfinite(max_drop) or max_drop < 0.0:
        return False, "invalid_max_drop"
    for metric in ("eval_ood_accuracy", "proofwriter_accuracy", "empty_shelf_auroc", "rc_gates_mean"):
        base_val = float(baseline.get(metric, float("nan")))
        cand_val = float(candidate.get(metric, float("nan")))
        if not (math.isfinite(base_val) and math.isfinite(cand_val) and cand_val >= base_val - max_drop):
            return False, metric
    return True, ""


class ParentVoiceModel:
    def __init__(self, name: str, model_id: str, device: torch.device, is_gemma4: bool):
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

        self.name = name
        self.model_id = model_id
        self.device = device
        self.is_gemma4 = is_gemma4
        self.processor = (
            AutoProcessor.from_pretrained(model_id)
            if is_gemma4
            else AutoTokenizer.from_pretrained(model_id)
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        ).to(device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    def to_cpu(self) -> None:
        if self.device.type == "cuda":
            self.model.to("cpu")

    def to_device(self) -> None:
        if self.device.type == "cuda":
            self.model.to(self.device)

    @torch.no_grad()
    def respond(
        self,
        lang: str,
        scene: str,
        hidden_fact: str,
        infant_utterance: str,
        register_hint: str,
        max_new_tokens: int = 96,
    ) -> ParentTurnOutput:
        system_msg, user_msg = build_two_parent_prompt(
            lang, scene, hidden_fact, infant_utterance, register_hint
        )
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        try:
            prompt_text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        encoded = (
            self.processor(text=prompt_text, return_tensors="pt")
            if self.is_gemma4
            else self.processor([prompt_text], return_tensors="pt")
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items() if hasattr(v, "to")}
        input_length = encoded["input_ids"].shape[-1]
        output_ids = self.model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            top_p=0.92,
        )
        decoded = self.processor.decode(output_ids[0][input_length:], skip_special_tokens=True)
        return parse_parent_response(decoded, self.name)


class MockParentVoice:
    def __init__(self, name: str):
        self.name = name

    def to_cpu(self) -> None:
        pass

    def to_device(self) -> None:
        pass

    def respond(
        self,
        lang: str,
        scene: str,
        hidden_fact: str,
        infant_utterance: str,
        register_hint: str,
        max_new_tokens: int = 96,
    ) -> ParentTurnOutput:
        understood = len(infant_utterance.strip()) >= 3
        if lang == "ko":
            reply = (
                f"응, {hidden_fact}"
                if understood
                else f"아직 옹알이구나? 지금 상황을 천천히 들어 봐: {scene[:40]}"
            )
        else:
            reply = (
                f"Sure, {hidden_fact}"
                if understood
                else f"Still babbling! Listen closely to the scene: {scene[:40]}"
            )
        return ParentTurnOutput(understood, reply, self.name, True)


class HippocampalEmbedder:
    def __init__(self, model_id: str, mock: bool = False):
        self.mock = mock
        self.model = None
        if not mock:
            from sentence_transformers import SentenceTransformer

            try:
                self.model = SentenceTransformer(model_id, device="cpu")
            except Exception:
                self.model = SentenceTransformer("google/embeddinggemma-300m", device="cpu")

    def embed(self, text: str) -> list[float]:
        if self.mock or self.model is None:
            raw = text.encode("utf-8")
            buckets = [0.0] * 16
            for byte_index, byte_value in enumerate(raw):
                buckets[(byte_index + byte_value) % 16] += 1.0
            norm = math.sqrt(sum(v * v for v in buckets)) or 1.0
            return [v / norm for v in buckets]
        vec = self.model.encode([text], normalize_embeddings=True)[0]
        return [float(x) for x in vec.tolist()]


@torch.no_grad()
def sample_infant_turn1(
    model: nn.Module,
    exit_gate: nn.Linear,
    tokenizer: ProtectedByteSubwordTokenizer,
    prompt: str,
    max_passes: int,
    max_followup_bytes: int,
    temperature: float,
    top_p: float,
    min_followup_bytes: int,
    device: torch.device,
) -> tuple[bool, str, float]:
    model.eval()
    exit_gate.eval()
    prompt_ids = tokenizer.encode(prompt)
    token_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        _hiddens, pass_logits, exit_probs = forward_loop_passes(
            model, exit_gate, token_ids, max_passes
        )
    weights = exit_probs[0, -1].float()
    weighted_logits = sum(weights[p] * pass_logits[p][0, -1].float() for p in range(max_passes))
    abstain_logit = float(weighted_logits[RoleTokenIDs.ABSTAIN].item())
    answer_logit = float(weighted_logits[RoleTokenIDs.ANSWER].item())
    decision_probs = F.softmax(torch.tensor([answer_logit, abstain_logit]), dim=-1)
    emitted_abstain = abstain_logit > answer_logit
    chosen_prob = float(decision_probs[1 if emitted_abstain else 0].item())
    surprisal = -math.log(max(chosen_prob, 1e-6))

    prefix = list(prompt_ids) + [RoleTokenIDs.ABSTAIN if emitted_abstain else RoleTokenIDs.ANSWER]
    generated: list[int] = []
    for step in range(max_followup_bytes):
        step_ids = torch.tensor([prefix + generated], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(step_ids)[0, -1].float()
        if emitted_abstain and step < min_followup_bytes:
            logits[RoleTokenIDs.EOS] = -1e9
            logits[RoleTokenIDs.PAD] = -1e9
        if emitted_abstain and temperature > 0.0:
            scaled = logits / temperature
            probs = F.softmax(scaled, dim=-1)
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            cutoff = cumulative > top_p
            cutoff[0] = False
            sorted_probs[cutoff] = 0.0
            sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-8)
            choice = int(torch.multinomial(sorted_probs, 1).item())
            next_token = int(sorted_indices[choice].item())
        else:
            next_token = int(logits.argmax().item())
        if next_token == RoleTokenIDs.EOS:
            break
        generated.append(next_token)
    return emitted_abstain, tokenizer.decode(generated), surprisal


@torch.no_grad()
def greedy_infant_turn2(
    model: nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    prompt: str,
    max_bytes: int,
    device: torch.device,
) -> str:
    model.eval()
    prefix = list(tokenizer.encode(prompt))
    generated: list[int] = []
    for _ in range(max_bytes):
        step_ids = torch.tensor([prefix + generated], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(step_ids)[0, -1].float()
        next_token = int(logits.argmax().item())
        if next_token == RoleTokenIDs.EOS:
            break
        generated.append(next_token)
    return tokenizer.decode(generated)


@torch.no_grad()
def evaluate_ambient_heldout_bpb(
    model: nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    heldout_rows: list[dict[str, Any]],
    device: torch.device,
) -> float:
    model.eval()
    total_nll = 0.0
    total_bytes = 0
    for row in heldout_rows:
        ids = tokenizer.encode(str(row["text"]))
        if len(ids) < 2:
            continue
        input_ids = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        target_ids = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(input_ids).float()
        if not torch.isfinite(logits).all():
            return float("nan")
        nll = F.cross_entropy(logits.view(-1, logits.size(-1)), target_ids.view(-1), reduction="sum")
        total_nll += float(nll.item())
        total_bytes += len(ids) - 1
    if total_bytes == 0:
        return float("nan")
    return (total_nll / total_bytes) / math.log(2.0)


def _encode_verified_episode(
    episode: VerifiedEpisode, tokenizer: ProtectedByteSubwordTokenizer
) -> tuple[list[int], list[float]]:
    prompt_ids = tokenizer.encode(episode.turn1_prompt)
    question_ids = tokenizer.encode(episode.infant_turn1_question)
    reply_ids = tokenizer.encode(f"<speech>{episode.parent_turn2_reply}")
    feedback_ids = tokenizer.encode(episode.turn2_feedback)
    answer_ids = tokenizer.encode(episode.turn2_target)

    tokens = list(prompt_ids)
    weights = [0.0] * len(prompt_ids)

    if question_ids:
        tokens.extend(question_ids)
        weights.append(DECISION_WEIGHT)
        weights.extend([FOLLOWUP_WEIGHT] * (len(question_ids) - 1))

    if reply_ids:
        tokens.extend(reply_ids)
        weights.extend([PARENT_LISTENING_WEIGHT] * len(reply_ids))

    if feedback_ids:
        tokens.extend(feedback_ids)
        weights.extend([0.0] * len(feedback_ids))

    if answer_ids:
        tokens.extend(answer_ids)
        weights.extend([TURN2_ANSWER_WEIGHT] * len(answer_ids))

    tokens.append(RoleTokenIDs.EOS)
    weights.append(TURN2_ANSWER_WEIGHT)
    return tokens, weights


def _encode_passive_parent_listening(
    scene: str, parent_reply: str, tokenizer: ProtectedByteSubwordTokenizer
) -> tuple[list[int], list[float]]:
    prompt_ids = tokenizer.encode(scene)
    speech_ids = tokenizer.encode(f"<speech>{parent_reply}<EOS>")
    tokens = prompt_ids + speech_ids
    weights = [0.0] * len(prompt_ids) + [PARENT_LISTENING_WEIGHT] * len(speech_ids)
    return tokens, weights


def _compute_weighted_sleep_loss(
    model: nn.Module,
    ref_model: nn.Module,
    tokens: list[int],
    weights: list[float],
    kl_beta: float,
    device: torch.device,
) -> torch.Tensor:
    input_ids = torch.tensor([tokens[:-1]], dtype=torch.long, device=device)
    target_ids = torch.tensor([tokens[1:]], dtype=torch.long, device=device)
    target_weights = torch.tensor([weights[1:]], dtype=torch.float32, device=device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(input_ids).float()
    per_token_ce = F.cross_entropy(
        logits.view(-1, logits.size(-1)), target_ids.view(-1), reduction="none"
    ).view_as(target_ids)
    ce_loss = (per_token_ce * target_weights).sum() / target_weights.sum().clamp_min(1.0)

    if kl_beta <= 0.0:
        return ce_loss
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            ref_logits = ref_model(input_ids).float()
        ref_probs = F.softmax(ref_logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    token_count = max(1, logits.size(0) * logits.size(1))
    kl_loss = F.kl_div(log_probs, ref_probs, reduction="sum") / token_count
    return ce_loss + kl_beta * kl_loss


def evaluate_frozen_canaries(
    model: nn.Module,
    exit_gate: nn.Linear,
    tokenizer: ProtectedByteSubwordTokenizer,
    decision_ood_items: list[dict[str, Any]],
    empty_ood_items: list[dict[str, Any]],
    pw_eval_items: list[dict[str, Any]],
    max_passes: int,
    rc_eval_count: int,
    device: torch.device,
    tiny_smoke: bool,
) -> dict[str, float]:
    model.eval()
    exit_gate.eval()
    if tiny_smoke:
        with torch.no_grad():
            probe_ids = torch.tensor([tokenizer.encode("<obs>ok<speech>check<answer>")], device=device)
            logits = model(probe_ids).float()
            if not torch.isfinite(logits).all():
                return {
                    "eval_ood_accuracy": float("nan"),
                    "proofwriter_accuracy": float("nan"),
                    "empty_shelf_auroc": float("nan"),
                    "rc_gates_mean": float("nan"),
                }
            prob = float(F.softmax(logits[0, -1], dim=-1)[RoleTokenIDs.ANSWER].item())
            return {
                "eval_ood_accuracy": prob,
                "proofwriter_accuracy": prob,
                "empty_shelf_auroc": prob,
                "rc_gates_mean": prob,
            }

    ood_report = evaluate_model_on_suite(model, tokenizer, decision_ood_items, device)
    empty_report = evaluate_loop_suite(model, exit_gate, tokenizer, empty_ood_items, max_passes, device)
    pw_report = evaluate_proofwriter_by_depth(model, exit_gate, tokenizer, pw_eval_items, max_passes, device)
    rc_report = _eval_rc_gates(model, tokenizer, rc_eval_count, 42, device)
    rc_scores = [float(v) for k, v in rc_report.items() if isinstance(v, (int, float))]
    pw_pass2 = float(pw_report["passes"][min(1, max_passes - 1)]["accuracy"])
    same_format_auroc = empty_report.get("same_format_auroc", {})
    return {
        "eval_ood_accuracy": float(ood_report["overall"]["accuracy"]),
        "proofwriter_accuracy": pw_pass2,
        "empty_shelf_auroc": float(same_format_auroc.get("abstain_prob", 0.5)),
        "rc_gates_mean": sum(rc_scores) / max(1, len(rc_scores)),
    }


def _collect_host0_samples(
    model: nn.Module,
    exit_gate: nn.Linear,
    tokenizer: ProtectedByteSubwordTokenizer,
    eval_scenarios: list[dict[str, Any]],
    max_passes: int,
    device: torch.device,
    sample_count: int = 10,
    max_followup_bytes: int = 48,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    missing_rows = [r for r in eval_scenarios if r.get("label") == "ABSTAIN"]
    chosen = missing_rows[:sample_count]
    for row in chosen:
        abstained, text, surprisal = sample_infant_turn1(
            model,
            exit_gate,
            tokenizer,
            str(row["prompt"]),
            max_passes=max_passes,
            max_followup_bytes=max_followup_bytes,
            temperature=0.7,
            top_p=0.9,
            min_followup_bytes=min(4, max_followup_bytes),
            device=device,
        )
        samples.append(
            {
                "id": row["id"],
                "lang": row["lang"],
                "class": row["class"],
                "missing_key": row["missing_key"],
                "emitted_abstain": abstained,
                "utterance": text,
                "surprisal": round(surprisal, 3),
            }
        )
    return samples


def _snapshot_state(model: nn.Module, exit_gate: nn.Linear) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    model_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    gate_snap = {k: v.detach().cpu().clone() for k, v in exit_gate.state_dict().items()}
    return model_snap, gate_snap


def _restore_state(
    model: nn.Module,
    exit_gate: nn.Linear,
    model_snap: dict[str, torch.Tensor],
    gate_snap: dict[str, torch.Tensor],
    device: torch.device,
) -> None:
    model.load_state_dict({k: v.to(device) for k, v in model_snap.items()}, strict=True)
    exit_gate.load_state_dict({k: v.to(device) for k, v in gate_snap.items()}, strict=True)


def run_pilot(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = ProtectedByteSubwordTokenizer()
    dimension = 128 if args.tiny_smoke else args.dimension
    layers = 4 if args.tiny_smoke else args.hirpa_layers
    model, kind = _build_scaled_arm("slot_delta_3to1", tokenizer.vocab_size, dimension, layers, device)
    exit_gate = nn.Linear(dimension, 1).to(device)

    if args.init_checkpoint_dir and not args.tiny_smoke:
        init_dir = Path(args.init_checkpoint_dir)
        model.load_state_dict(load_file(str(init_dir / "model.safetensors"), device=str(device)), strict=True)
        gate_path = init_dir / "exit_gate.safetensors"
        if gate_path.exists():
            gate_state = load_file(str(gate_path), device=str(device))
            exit_gate.weight.data.copy_(gate_state["weight"])
            exit_gate.bias.data.copy_(gate_state["bias"])
    else:
        nn.init.zeros_(exit_gate.weight)
        nn.init.constant_(exit_gate.bias, -1.1)

    ref_model = copy.deepcopy(model).to(device)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    parents: list[Any]
    if args.tiny_smoke:
        parents = [MockParentVoice("gemma4_e2b"), MockParentVoice("qwen35_08b")]
    else:
        parents = [
            ParentVoiceModel("gemma4_e2b", args.parent1_model, device, is_gemma4=True),
            ParentVoiceModel("qwen35_08b", args.parent2_model, device, is_gemma4=False),
        ]

    embedder = HippocampalEmbedder(args.embedder_model, mock=args.tiny_smoke)
    buffer = HippocampalEpisodeBuffer(max_capacity=2048, hard_example_tail_count=32)

    train_scenarios = _read_jsonl(Path(args.mirror_train))
    eval_scenarios = _read_jsonl(Path(args.mirror_eval))
    heldout_ambient = _read_jsonl(Path(args.ambient_heldout))

    decision_train_items = load_decision_jsonl(Path(args.decision_train)) if args.decision_train else []
    decision_ood_items = load_decision_jsonl(Path(args.decision_ood)) if args.decision_ood else []
    empty_ood_items = load_decision_jsonl(Path(args.empty_ood)) if args.empty_ood else []
    pw_eval_items = load_decision_jsonl(Path(args.pw_eval))[: args.pw_eval_limit] if args.pw_eval else []

    baseline_canary = evaluate_frozen_canaries(
        model, exit_gate, tokenizer, decision_ood_items, empty_ood_items, pw_eval_items,
        args.max_passes, args.rc_eval_count, device, args.tiny_smoke,
    )
    baseline_bpb = evaluate_ambient_heldout_bpb(model, tokenizer, heldout_ambient, device)
    t0_samples = _collect_host0_samples(
        model,
        exit_gate,
        tokenizer,
        eval_scenarios,
        args.max_passes,
        device,
        sample_count=args.host0_samples,
        max_followup_bytes=args.max_followup_bytes,
    )
    print(f"[t=0] ambient_heldout_bpb={baseline_bpb:.4f} baseline_canary={baseline_canary}", flush=True)

    history: list[dict[str, Any]] = []
    start_time = time.time()
    scenario_cursor = 0

    for cycle in range(1, args.cycles + 1):
        cycle_start = time.time()
        for parent in parents:
            parent.to_device()

        passive_pairs: list[tuple[str, str, str]] = []
        cycle_verified = 0
        cycle_understood = 0
        cycle_abstain_correct = 0

        for ep_idx in range(args.episodes_per_cycle):
            scenario = train_scenarios[scenario_cursor % len(train_scenarios)]
            scenario_cursor += 1
            parent = parents[ep_idx % len(parents)]
            register_hint = REGISTERS[(cycle * 13 + ep_idx) % len(REGISTERS)]
            expects_abstain = scenario["label"] == "ABSTAIN"

            if not expects_abstain:
                emitted_abstain, answer_text, surprisal = sample_infant_turn1(
                    model, exit_gate, tokenizer, str(scenario["prompt"]),
                    max_passes=args.max_passes, max_followup_bytes=min(32, args.max_followup_bytes),
                    temperature=0.0, top_p=1.0, min_followup_bytes=0, device=device,
                )
                if not emitted_abstain:
                    cycle_abstain_correct += 1
                    if answer_matches_ground_truth(answer_text, str(scenario["ground_truth_answer"])):
                        ep = VerifiedEpisode(
                            episode_id=f"c{cycle}_ep{ep_idx}",
                            episode_class=str(scenario["class"]),
                            lang=str(scenario["lang"]),
                            turn1_prompt=str(scenario["prompt"]),
                            infant_turn1_question=f"<answer>{answer_text}",
                            missing_key="",
                            parent_turn2_reply="",
                            turn2_feedback="",
                            turn2_target=str(scenario["ground_truth_answer"]),
                            parent_name=parent.name,
                            surprise_score=surprisal,
                            embedding=embedder.embed(f"{scenario['prompt']} {answer_text}"),
                        )
                        if buffer.try_append(ep):
                            cycle_verified += 1
                continue

            winning_episode: VerifiedEpisode | None = None
            for rollout_idx in range(args.rollouts_k):
                emitted_abstain, question_text, surprisal = sample_infant_turn1(
                    model, exit_gate, tokenizer, str(scenario["prompt"]),
                    max_passes=args.max_passes, max_followup_bytes=args.max_followup_bytes,
                    temperature=0.75, top_p=0.9, min_followup_bytes=min(4, args.max_followup_bytes), device=device,
                )
                if rollout_idx == 0 and emitted_abstain:
                    cycle_abstain_correct += 1
                if not emitted_abstain:
                    if rollout_idx == 0:
                        gentle_reply = parent.respond(
                            str(scenario["lang"]),
                            str(scenario["prompt"]),
                            str(scenario["hidden_fact"]),
                            question_text,
                            register_hint,
                        )
                        if gentle_reply.valid_format and gentle_reply.reply_text:
                            passive_pairs.append(
                                (str(scenario["prompt"]), gentle_reply.reply_text, parent.name)
                            )
                    continue

                parent_reply = parent.respond(
                    str(scenario["lang"]),
                    str(scenario["prompt"]),
                    str(scenario["hidden_fact"]),
                    question_text,
                    register_hint,
                )
                if parent_reply.valid_format and parent_reply.reply_text:
                    passive_pairs.append((str(scenario["prompt"]), parent_reply.reply_text, parent.name))
                if not parent_reply.understood:
                    continue
                cycle_understood += 1

                turn2_feedback = f"<obs>{parent_reply.reply_text}<speech>{parent_reply.reply_text}<answer>"
                turn2_full_prompt = f"{scenario['prompt']}<abstain>{question_text}{turn2_feedback}"
                turn2_answer = greedy_infant_turn2(
                    model, tokenizer, turn2_full_prompt, min(32, args.max_followup_bytes), device
                )
                if answer_matches_ground_truth(turn2_answer, str(scenario["ground_truth_answer"])):
                    winning_episode = VerifiedEpisode(
                        episode_id=f"c{cycle}_ep{ep_idx}_r{rollout_idx}",
                        episode_class=str(scenario["class"]),
                        lang=str(scenario["lang"]),
                        turn1_prompt=str(scenario["prompt"]),
                        infant_turn1_question=f"<abstain>{question_text}",
                        missing_key=str(scenario["missing_key"]),
                        parent_turn2_reply=parent_reply.reply_text,
                        turn2_feedback=turn2_feedback,
                        turn2_target=str(scenario["ground_truth_answer"]),
                        parent_name=parent.name,
                        surprise_score=surprisal,
                        embedding=embedder.embed(f"{question_text} || {parent_reply.reply_text}"),
                    )
                    break

            if winning_episode is not None and buffer.try_append(winning_episode):
                cycle_verified += 1

        for parent in parents:
            parent.to_cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        model_snap, gate_snap = _snapshot_state(model, exit_gate)
        selected_verified = buffer.select_farthest_point(max(1, int(args.sleep_steps * 0.3)))
        optimizer, _ = _build_optimizer(model, kind, args.learning_rate)
        model.train()
        sleep_losses: list[float] = []
        grad_accum = max(1, args.grad_accum)
        optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        diverged = False

        for step in range(args.sleep_steps):
            roll = rng.random()
            if roll < 0.30 and (selected_verified or passive_pairs):
                if selected_verified and (not passive_pairs or rng.random() < 0.50):
                    ep = selected_verified[step % len(selected_verified)]
                    tokens, weights = _encode_verified_episode(ep, tokenizer)
                else:
                    scene, reply, _pname = passive_pairs[step % len(passive_pairs)]
                    tokens, weights = _encode_passive_parent_listening(scene, reply, tokenizer)
                loss = _compute_weighted_sleep_loss(model, ref_model, tokens, weights, args.kl_beta, device)
            elif decision_train_items and roll < 0.80:
                item = rng.choice(decision_train_items)
                example = _decision_item_to_example(item, tokenizer, use_thought=False)
                tokens = list(example.prompt_ids) + list(example.target_ids)
                weights = [0.0] * len(example.prompt_ids) + [ANCHOR_LOSS_WEIGHT] * len(example.target_ids)
                loss = _compute_weighted_sleep_loss(model, ref_model, tokens, weights, args.kl_beta, device)
            else:
                example = sample_rc_thought_train_example(rng, tokenizer)
                tokens = list(example.prompt_ids) + list(example.target_ids)
                weights = [0.0] * len(example.prompt_ids) + [ANCHOR_LOSS_WEIGHT] * len(example.target_ids)
                loss = _compute_weighted_sleep_loss(model, ref_model, tokens, weights, args.kl_beta, device)

            if not torch.isfinite(loss):
                diverged = True
                with torch.no_grad():
                    for param in model.parameters():
                        param.fill_(float("nan"))
                break
            (loss / float(grad_accum)).backward()
            sleep_losses.append(float(loss.item()))
            accum_count += 1
            if accum_count == grad_accum or step == args.sleep_steps - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0

        candidate_bpb = evaluate_ambient_heldout_bpb(model, tokenizer, heldout_ambient, device)
        candidate_canary = evaluate_frozen_canaries(
            model, exit_gate, tokenizer, decision_ood_items, empty_ood_items, pw_eval_items,
            args.max_passes, args.rc_eval_count, device, args.tiny_smoke,
        )
        promoted, failed_metric = evaluate_canary_promotion(baseline_canary, candidate_canary, args.max_drop)
        if promoted and not diverged:
            buffer.rotate_after_sleep()
            with torch.no_grad():
                for ref_param, param in zip(ref_model.parameters(), model.parameters()):
                    ref_param.mul_(1.0 - args.ema_tau).add_(param, alpha=args.ema_tau)
            cycle_ckpt = out_dir / f"cycle_{cycle}"
            save_cognitive_checkpoint(model, cycle_ckpt, metadata={"cycle": cycle, "pilot": "live_two_parent_cls"})
            save_file({"weight": exit_gate.weight.detach().cpu(), "bias": exit_gate.bias.detach().cpu()}, str(cycle_ckpt / "exit_gate.safetensors"))
        else:
            promoted = False
            _restore_state(model, exit_gate, model_snap, gate_snap, device)

        cycle_bpb = candidate_bpb if promoted else evaluate_ambient_heldout_bpb(model, tokenizer, heldout_ambient, device)
        cycle_samples = _collect_host0_samples(
            model,
            exit_gate,
            tokenizer,
            eval_scenarios,
            args.max_passes,
            device,
            sample_count=args.host0_samples,
            max_followup_bytes=args.max_followup_bytes,
        )
        parent_counts = {
            p.name: sum(1 for _s, _r, pn in passive_pairs if pn == p.name) for p in parents
        }
        sample_parent_replies: list[dict[str, str]] = []
        for p in parents:
            for scene, reply, pn in passive_pairs:
                if pn == p.name:
                    sample_parent_replies.append({"parent": pn, "reply": reply})
                    break
        record = {
            "cycle": cycle,
            "elapsed_sec": round(time.time() - start_time, 1),
            "cycle_sec": round(time.time() - cycle_start, 1),
            "promoted": promoted,
            "failed_metric": failed_metric,
            "candidate_ambient_bpb": round(candidate_bpb, 4) if math.isfinite(candidate_bpb) else "nan",
            "ambient_heldout_bpb": round(cycle_bpb, 4) if math.isfinite(cycle_bpb) else "nan",
            "baseline_bpb": round(baseline_bpb, 4) if math.isfinite(baseline_bpb) else "nan",
            "cycle_verified": cycle_verified,
            "cycle_understood": cycle_understood,
            "cycle_abstain_correct": cycle_abstain_correct,
            "passive_parent_replies": parent_counts,
            "sample_parent_replies": sample_parent_replies,
            "buffer_size_after": len(buffer.records),
            "mean_sleep_loss": round(sum(sleep_losses) / max(1, len(sleep_losses)), 4),
            "canary": candidate_canary,
            "host0_samples": cycle_samples,
        }
        history.append(record)
        (out_dir / f"cycle_{cycle}_report.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"[cycle {cycle}/{args.cycles}] promoted={promoted} ({failed_metric or 'ok'}) "
            f"cand_bpb={record['candidate_ambient_bpb']} active_bpb={record['ambient_heldout_bpb']} "
            f"verified={cycle_verified} understood={cycle_understood} parents={parent_counts} canary={candidate_canary}",
            flush=True,
        )

    summary = {
        "baseline_bpb": round(baseline_bpb, 4) if math.isfinite(baseline_bpb) else "nan",
        "baseline_canary": baseline_canary,
        "t0_samples": t0_samples,
        "cycles": history,
    }
    (out_dir / "pilot_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pure-live two-parent CLS Wake-Sleep pilot.")
    parser.add_argument("--init-checkpoint-dir", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mirror-train", required=True)
    parser.add_argument("--mirror-eval", required=True)
    parser.add_argument("--ambient-heldout", required=True)
    parser.add_argument("--decision-train", default="")
    parser.add_argument("--decision-ood", default="")
    parser.add_argument("--empty-ood", default="")
    parser.add_argument("--pw-eval", default="")
    parser.add_argument("--pw-eval-limit", type=int, default=180)
    parser.add_argument("--rc-eval-count", type=int, default=32)
    parser.add_argument("--parent1-model", default="google/gemma-4-E2B-it")
    parser.add_argument("--parent2-model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--embedder-model", default="google/embeddinggemma-2")
    parser.add_argument("--dimension", type=int, default=768)
    parser.add_argument("--hirpa-layers", type=int, default=16)
    parser.add_argument("--max-passes", type=int, default=4)
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--episodes-per-cycle", type=int, default=64)
    parser.add_argument("--rollouts-k", type=int, default=4)
    parser.add_argument("--host0-samples", type=int, default=10)
    parser.add_argument("--max-followup-bytes", type=int, default=48)
    parser.add_argument("--sleep-steps", type=int, default=320)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--kl-beta", type=float, default=0.25)
    parser.add_argument("--ema-tau", type=float, default=0.2)
    parser.add_argument("--max-drop", type=float, default=0.025)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tiny-smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    run_pilot(_parse_args())


if __name__ == "__main__":
    main()
