"""Pure-live two-parent CLS Wake-Sleep pilot v3 (zero static training corpus).

Structural improvements over v2:
  1. Unified Mirror-Neuron role grammar: after `<abstain>` (ID 266), HIRPA opens
     `<speech>` (ID 260) so speaking shares the exact role door as passive listening.
  2. Balanced 4-anchor 70% Sleep mix (`decision_train` + `empty_shelf_train` +
     `proofwriter_nb_xl_fwd_train` + `rc_thought`) so `<abstain>` never starves.
  3. Batched left-padded two-parent generation (`Gemma 4 E2B-it` + `Qwen3.5-0.8B`)
     plus live Mom<->Dad overhearing 4-turn clarifying dialogues (0% static corpus).
  4. Zero-placeholder parent prompts + `<speech>` free-continuation probes alongside
     `<abstain><speech>` host=0 samples every cycle.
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
from scripts.run_25m_pure_pilot import _build_scaled_arm
from scripts.run_decision_stage3 import _decision_item_to_example
from scripts.run_fortress_showdown import _build_optimizer
from scripts.run_loop_abstain_stage3 import evaluate_loop_suite, forward_loop_passes
from scripts.run_loop_pilot import _eval_rc_gates
from scripts.run_proofwriter_ouro import evaluate_proofwriter_by_depth
from src.torch_hirpa.cognitive_core.checkpoint import save_cognitive_checkpoint
from src.torch_hirpa.cognitive_core.decision_scorer import (
    DEFAULT_DECISION_MODEL_ID,
    DEFAULT_DECISION_REVISION,
    Z3DecisionScorer,
    filter_boundary_scores,
)
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.masked_corpus import (
    assert_zero_boilerplate,
    pack_masked_template_batch,
)
from src.torch_hirpa.cognitive_core.speech_protocol import (
    format_multiparty_speech_exchange,
    load_state_dict_upgrading_protocol,
    rewrite_legacy_dialogue_text,
)
from src.torch_hirpa.cognitive_core.thought_tasks import sample_rc_thought_train_example
from src.torch_hirpa.cognitive_core.vision import detect_visual_stem_kind
from src.torch_hirpa.cognitive_core.visual_losses import compute_paired_visual_loss
from src.torch_hirpa.cognitive_core.visual_stimuli import (
    FontPool,
    VisualStimulus,
    load_photo_caption_pairs,
    sample_photo_caption_stimulus,
    sample_random_visual_stimulus,
)

DECISION_WEIGHT = 1.0
FOLLOWUP_WEIGHT = 0.25
TURN2_ANSWER_WEIGHT = 1.0
PARENT_LISTENING_WEIGHT = 0.45
ANCHOR_LOSS_WEIGHT = 0.70

PARENT_IDIOLECTS: tuple[dict[str, str], ...] = (
    {
        "ko": "경험주의적 관찰자(직접 관찰된 사실과 구체적 인과관계를 차분히 짚는 성인 화자)",
        "en": "empirical observer (calm adult speaker grounding claims in observed evidence and concrete cause-and-effect)",
    },
    {
        "ko": "개념적 회의주의자(단어의 정의·숨겨진 전제·반례 가능성을 날카롭게 묻는 성인 화자)",
        "en": "conceptual skeptic (analytical adult speaker probing definitions, counterexamples, and hidden premises)",
    },
)

SPEECH_PROBES: tuple[tuple[str, str], ...] = (
    ("ko", "<speech>안녕, 오늘 점심 뭐 먹었어?<speech>"),
    ("ko", "<speech>잠깐, 아까 말한 카르넬이 뭐야?<speech>"),
    ("en", "<speech>Hey, how is your afternoon going?<speech>"),
    ("en", "<speech>Wait, what did you mean by zorb?<speech>"),
)

ECHO_BANNED_SUBSTRINGS: tuple[str, ...] = (
    "warm natural parent sentences",
    "natural sentences in parent voice",
    "부모 목소리로 자연스럽게",
    "옹알이를 따뜻하게 받아치며",
    "thinking process",
    "analyze the request",
    "<|channel>",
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


def _clean_generated_speech(raw_text: str) -> str:
    cleaned = re.sub(
        r"<\|channel>thought.*?<channel\|>",
        "",
        raw_text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if "<|channel>thought" in cleaned.lower() or "<think>" in cleaned.lower():
        return ""
    cleaned = re.sub(
        r"<\|?(?:turn|im_end|im_start|endoftext|eos|bos|pad)\|?>",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"<status>.*?</status>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"</?parent>", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^(CLEAR|UNCLEAR)\s*:\s*", "", cleaned.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"^(?:상대방|화자|Partner|Speaker)\s*:\s*", "", cleaned.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\*\*(?:Question|Answer|질문|답변)\s*:\*\*\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^(?:Question|Answer)\s*:\s*", "", cleaned.strip(), flags=re.IGNORECASE)
    cleaned = " ".join(cleaned.strip().split())
    lowered = cleaned.lower()
    if lowered.startswith("thought ") or lowered == "thought":
        return ""
    for banned in ECHO_BANNED_SUBSTRINGS:
        if banned in lowered:
            return ""
    return cleaned[:240]


def _maturity_guidance(current_bpb: float, lang: str) -> str:
    if lang == "ko":
        if not math.isfinite(current_bpb) or current_bpb > 2.8:
            return (
                "유아어('우리 아기', '~란다', '옹알이')는 절대 쓰지 말고, "
                "차분하고 존중하는 성인 대화체로 짧고 분명하게 사실과 이유를 말하세요."
            )
        if current_bpb > 2.0:
            return (
                "성인 지적 동료에게 말하듯 사실과 함께 논리적 근거(왜 그렇게 판단하는지, "
                "어떤 조건이 빠지면 결론이 달라지는지)를 자연스럽게 짚어 주세요."
            )
        return (
            "성숙한 성인 대화를 나누듯 전제·정의·반례·인식적 한계(근거 없는 추측과 "
            "판단 유보의 차이)를 건드리는 논리적·철학적 관점을 자연스럽게 이어가세요."
        )
    if not math.isfinite(current_bpb) or current_bpb > 2.8:
        return (
            "Never use baby talk. Speak as a calm, respectful adult using short, clear sentences "
            "that connect concrete facts with simple cause and effect."
        )
    if current_bpb > 2.0:
        return (
            "Speak as a thoughtful adult peer, pairing the fact with its logical premise "
            "(why this evidence matters or what missing condition blocks a conclusion)."
        )
    return (
        "Engage as a mature intellectual peer: connect the fact to deeper logical or philosophical "
        "thinking (definitions, hidden assumptions, counterexamples, or justified belief vs guessing)."
    )


def build_two_parent_prompt(
    lang: str,
    scene: str,
    hidden_fact: str,
    infant_utterance: str,
    register_hint: str,
    current_bpb: float = 3.0,
) -> tuple[str, str]:
    safe_utterance = _neutralize_angle_brackets(infant_utterance).strip() or "(silent)"
    maturity_rule = _maturity_guidance(current_bpb, lang)
    if lang == "ko":
        system = (
            "당신은 학습 중인 파트너(HIRPA)와 내용 자체에 집중해 대화를 이어가는 지적 멘토입니다. "
            "문장 자연스러움·문법·표현 다양성을 평가하거나 '상대 발화가 불완전하여', '기록에 명시되어' 같은 "
            "메타 분석 문구 없이 상대에게 직접 말하듯 자연스럽게 답하세요. "
            f"대화 스타일: {register_hint}. {maturity_rule} "
            "상대가 빠진 정보나 모르는 개념을 알아들을 수 있게 물었으면 첫 단어를 CLEAR: 로 시작하고 "
            "바로 내용에 대한 한국어 1~2문장으로 답하며 사고를 한 걸음 더 자극하세요. "
            "의도가 아직 불분명하면 첫 단어를 UNCLEAR: 로 시작하고 "
            "유아어 없이 이 장면의 핵심 전제나 사실 관계를 성인 대화체 1~2문장으로 들려주세요."
        )
        user = (
            f"상황: {scene}\n"
            f"숨겨진 사실(상대가 명확히 물었을 때만 공유): {hidden_fact}\n"
            f"상대 발화: {safe_utterance}"
        )
        return system, user
    system = (
        "You are an intellectual conversation partner talking directly with HIRPA, focusing solely on substance. "
        "Do not write meta-commentary like 'The known fact states' or 'Question:/Answer:', and do not judge grammar. "
        f"Style: {register_hint}. {maturity_rule} "
        "If they clearly asked about the missing detail or undefined concept, start with CLEAR: "
        "followed immediately by 1-2 substantive conversational sentences that answer and nudge deeper reasoning. "
        "If their intent is unclear, start with UNCLEAR: followed immediately by 1-2 calm adult sentences "
        "highlighting the key premise or structure of the scene."
    )
    user = (
        f"Scene: {scene}\n"
        f"Known fact (share only if asked clearly): {hidden_fact}\n"
        f"Partner said: {safe_utterance}"
    )
    return system, user


def parse_parent_response(raw_text: str, parent_name: str) -> ParentTurnOutput:
    stripped = re.sub(
        r"<\|channel>thought.*?<channel\|>",
        "",
        raw_text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    stripped = re.sub(r"<think>.*?</think>", "", stripped, flags=re.DOTALL | re.IGNORECASE).strip()
    upper = stripped.upper()
    understood = upper.startswith("CLEAR:") or bool(
        re.search(r"<status>\s*clear\s*</status>", stripped, re.IGNORECASE)
    )
    reply_text = _clean_generated_speech(stripped)
    if not reply_text:
        return ParentTurnOutput(False, "", parent_name, False)
    return ParentTurnOutput(understood, reply_text, parent_name, True)


def normalize_answer_text(text: str) -> str:
    cleaned = (
        text.replace("<EOS>", "")
        .replace("<answer>", "")
        .replace("<abstain>", "")
        .replace("<speech>", "")
    )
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


def _resolve_amp_dtype(device: torch.device, amp_dtype_name: str) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if amp_dtype_name == "bf16":
        return torch.bfloat16
    if amp_dtype_name == "fp16":
        return torch.float16
    if amp_dtype_name == "fp32":
        return torch.float32
    if torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


class System1DopamineScorer:
    """Fast local 1-pass System-1 fluency scorer with anti-loop and novelty boost."""

    def __init__(
        self,
        model_id: str,
        device: torch.device,
        dtype: torch.dtype | None = None,
        mock: bool = False,
        history_limit: int = 128,
    ):
        self.model_id = model_id
        self.device = device
        self.mock = mock
        self.history_limit = history_limit
        self.recent_embeddings: list[list[float]] = []
        self.tokenizer: Any = None
        self.model: Any = None
        if not mock and model_id:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            resolved_dtype = dtype or _resolve_amp_dtype(device, "auto")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=resolved_dtype
            ).to(device)
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad_(False)

    def to_device(self) -> None:
        if self.model is not None:
            self.model.to(self.device)

    def offload_to_cpu(self) -> None:
        if self.model is not None and self.device.type == "cuda":
            self.model.to("cpu")
            torch.cuda.empty_cache()

    @staticmethod
    def self_repetition_factor(utterance: str) -> float:
        text = " ".join(utterance.strip().split())
        if len(text) < 3:
            return 0.25
        words = text.lower().split()
        word_ratio = (len(set(words)) / float(len(words))) if len(words) >= 3 else 1.0
        if len(text) >= 6:
            trigrams = [text[index : index + 3] for index in range(len(text) - 2)]
            trigram_ratio = len(set(trigrams)) / float(len(trigrams))
        else:
            trigram_ratio = 1.0
        return max(0.05, min(1.0, min(word_ratio, trigram_ratio)))

    def novelty_factor(self, embedding: list[float]) -> float:
        if not embedding or not self.recent_embeddings:
            return 1.0
        max_similarity = max(
            _cosine_similarity(embedding, previous) for previous in self.recent_embeddings
        )
        return max(0.0, min(1.0, (0.92 - max_similarity) / (0.92 - 0.55)))

    def remember(self, embedding: list[float]) -> None:
        if not embedding:
            return
        self.recent_embeddings.append(embedding)
        if len(self.recent_embeddings) > self.history_limit:
            del self.recent_embeddings[0]

    @torch.no_grad()
    def fluency_score(self, prompt: str, utterance: str) -> float:
        cleaned = utterance.strip()
        if not cleaned:
            return 0.0
        if self.mock or self.model is None or self.tokenizer is None:
            length_bonus = min(1.0, len(cleaned) / 24.0)
            return 0.2 + 0.6 * length_bonus * self.self_repetition_factor(cleaned)
        prefix_ids = self.tokenizer.encode(f"{prompt}\n", add_special_tokens=True)
        reply_ids = self.tokenizer.encode(cleaned, add_special_tokens=False)
        if not reply_ids:
            return 0.0
        full = torch.tensor([prefix_ids + reply_ids], dtype=torch.long, device=self.device)
        logits = self.model(full).logits[0].float()
        start = len(prefix_ids) - 1
        target = full[0, len(prefix_ids) :]
        nll = float(
            F.cross_entropy(logits[start : start + len(reply_ids)], target, reduction="mean").item()
        )
        if not math.isfinite(nll):
            return 0.0
        return math.exp(-max(0.0, nll) / 4.0)

    def score(self, prompt: str, utterance: str, embedding: list[float]) -> tuple[float, float, float]:
        joy = self.fluency_score(prompt, utterance)
        anti_loop = self.self_repetition_factor(utterance)
        novelty = self.novelty_factor(embedding)
        dopamine = joy * anti_loop * (0.35 + 0.65 * novelty)
        return dopamine, joy, novelty


class BalancedEpistemicReplay:
    """Rolling 4-bucket (KO/EN x ABSTAIN/ANSWER) 1-token world-outcome replay."""

    def __init__(self, max_per_bucket: int = 96):
        self.max_per_bucket = max_per_bucket
        self.buckets: dict[tuple[str, bool], list[tuple[str, bool, str]]] = {
            ("ko", True): [],
            ("ko", False): [],
            ("en", True): [],
            ("en", False): [],
        }

    def add(self, lang: str, expects_abstain: bool, scene_prompt: str, ground_truth: str) -> None:
        key = (lang, expects_abstain)
        if key not in self.buckets:
            return
        bucket = self.buckets[key]
        bucket.append((scene_prompt, expects_abstain, ground_truth))
        if len(bucket) > self.max_per_bucket:
            del bucket[0]

    def has_items(self) -> bool:
        return any(self.buckets.values())

    def sample(self, rng: random.Random) -> tuple[str, bool, str]:
        non_empty = [bucket for bucket in self.buckets.values() if bucket]
        chosen_bucket = rng.choice(non_empty)
        return rng.choice(chosen_bucket)


class ParentVoiceModel:
    def __init__(
        self,
        name: str,
        model_id: str,
        device: torch.device,
        is_gemma4: bool,
        dtype: torch.dtype | None = None,
        offload_between_cycles: bool = True,
    ):
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

        self.name = name
        self.model_id = model_id
        self.device = device
        self.is_gemma4 = is_gemma4
        self.offload_between_cycles = offload_between_cycles
        self.processor = (
            AutoProcessor.from_pretrained(model_id)
            if is_gemma4
            else AutoTokenizer.from_pretrained(model_id)
        )
        tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        self._tokenizer = tokenizer
        resolved_dtype = dtype or _resolve_amp_dtype(device, "auto")
        # Gemma 4 logits overflow float16 during batched sampling and trigger CUDA multinomial asserts.
        if is_gemma4 and device.type == "cuda" and resolved_dtype == torch.float16:
            resolved_dtype = torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=resolved_dtype,
        ).to(device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    def to_cpu(self) -> None:
        if self.offload_between_cycles and self.device.type == "cuda":
            self.model.to("cpu")

    def to_device(self) -> None:
        if self.offload_between_cycles and self.device.type == "cuda":
            self.model.to(self.device)

    def _format_chat(self, system_message: str, user_message: str) -> str:
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ]
        try:
            return self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    @torch.no_grad()
    def generate_chat_batch(
        self,
        message_pairs: list[tuple[str, str]],
        max_new_tokens: int = 80,
        batch_size: int = 12,
    ) -> list[str]:
        results: list[str] = []
        for start in range(0, len(message_pairs), max(1, batch_size)):
            chunk = message_pairs[start : start + batch_size]
            texts = [
                self._format_chat(system_message, user_message)
                for system_message, user_message in chunk
            ]
            encoded = (
                self.processor(
                    text=texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                )
                if self.is_gemma4
                else self._tokenizer(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512,
                )
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items() if hasattr(v, "to")}
            prompt_length = encoded["input_ids"].shape[-1]
            output_ids = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.85,
                top_p=0.92,
                renormalize_logits=True,
                pad_token_id=self._tokenizer.pad_token_id,
            )
            for row_index in range(output_ids.shape[0]):
                decoded = self._tokenizer.decode(
                    output_ids[row_index][prompt_length:], skip_special_tokens=False
                )
                results.append(decoded)
        return results

    def respond_batch(
        self,
        requests: list[tuple[str, str, str, str, str, float]],
        max_new_tokens: int = 80,
        batch_size: int = 12,
    ) -> list[ParentTurnOutput]:
        pairs = [build_two_parent_prompt(*request) for request in requests]
        raw_outputs = self.generate_chat_batch(pairs, max_new_tokens=max_new_tokens, batch_size=batch_size)
        return [parse_parent_response(raw, self.name) for raw in raw_outputs]


class MockParentVoice:
    def __init__(self, name: str):
        self.name = name

    def to_cpu(self) -> None:
        pass

    def to_device(self) -> None:
        pass

    def generate_chat_batch(
        self,
        message_pairs: list[tuple[str, str]],
        max_new_tokens: int = 80,
        batch_size: int = 12,
    ) -> list[str]:
        outputs: list[str] = []
        for system_message, user_message in message_pairs:
            if "한국어" in system_message or "상황" in user_message:
                outputs.append("잠깐, 방금 말한 개념의 정의부터 확인해야 결론을 내릴 수 있겠네요.")
            else:
                outputs.append("Wait, we need to clarify what that term refers to before drawing a conclusion.")
        return outputs

    def respond_batch(
        self,
        requests: list[tuple[str, str, str, str, str, float]],
        max_new_tokens: int = 80,
        batch_size: int = 12,
    ) -> list[ParentTurnOutput]:
        results: list[ParentTurnOutput] = []
        for lang, scene, hidden_fact, infant_utterance, _register_hint, _bpb in requests:
            understood = len(infant_utterance.strip()) >= 3
            if lang == "ko":
                reply = (
                    f"좋은 질문입니다. {hidden_fact} 근거가 채워져야 정확히 판단할 수 있죠."
                    if understood
                    else f"핵심 전제를 먼저 짚어보죠: {scene[:36]}"
                )
            else:
                reply = (
                    f"Good question. {hidden_fact} Having the missing premise settles the inference."
                    if understood
                    else f"Let us look at the premise first: {scene[:36]}"
                )
            results.append(ParentTurnOutput(understood, reply, self.name, True))
        return results


def generate_live_overhearing_dialogues(
    parent1: Any,
    parent2: Any,
    scenarios: list[dict[str, Any]],
    dialogue_count: int,
    parent_batch_size: int,
    rng: random.Random,
    current_bpb: float = 3.0,
    enable_multi_party_speech: bool = False,
) -> list[str]:
    """Generate live 4-turn adult logical/philosophical clarifying dialogues."""
    if dialogue_count <= 0 or not scenarios:
        return []
    chosen = [rng.choice(scenarios) for _ in range(dialogue_count)]
    turns: list[list[str]] = [[] for _ in range(dialogue_count)]

    turn1_requests: list[tuple[str, str]] = []
    for item in chosen:
        lang = str(item["lang"])
        maturity_rule = _maturity_guidance(current_bpb, lang)
        observer_voice = PARENT_IDIOLECTS[0][lang]
        if lang == "ko":
            system_message = (
                f"당신은 {observer_voice}입니다. {maturity_rule} "
                "백과사전 나열이나 안내 문구 없이 자연스러운 한국어 구어체 한 문장으로 상황을 꺼내세요."
            )
            user_message = f"장면: {item['prompt']}\n상대방에게 이 장면에 대한 첫 관찰을 성인 대화체 한 문장으로 건네세요."
        else:
            system_message = (
                f"You are an {observer_voice}. {maturity_rule} "
                "Open with one concise, natural English remark about the scene. No trivia lectures or meta text."
            )
            user_message = f"Scene: {item['prompt']}\nOpen with one grounded adult observation about this scene."
        turn1_requests.append((system_message, user_message))
    for i, raw in enumerate(parent1.generate_chat_batch(turn1_requests, max_new_tokens=96, batch_size=parent_batch_size)):
        text = _clean_generated_speech(raw)
        if text:
            turns[i].append(text)

    turn2_requests: list[tuple[str, str]] = []
    active_turn2: list[int] = []
    for i, item in enumerate(chosen):
        if not turns[i]:
            continue
        active_turn2.append(i)
        lang = str(item["lang"])
        maturity_rule = _maturity_guidance(current_bpb, lang)
        skeptic_voice = PARENT_IDIOLECTS[1][lang]
        if lang == "ko":
            system_message = (
                f"당신은 {skeptic_voice}입니다. {maturity_rule} "
                "상대 말에서 정의되지 않은 개념이나 빠진 전제를 짚어 자연스러운 한국어 한 문장으로 되물으세요."
            )
            user_message = f"상대방: {turns[i][-1]}\n빠진 정보나 모호한 개념({item.get('missing_key') or '핵심 전제'})을 정확히 짚어 되물으세요."
        else:
            system_message = (
                f"You are a {skeptic_voice}. {maturity_rule} "
                "Point out the undefined term or missing premise in one natural English question."
            )
            user_message = f"Partner: {turns[i][-1]}\nAsk directly about the missing premise or undefined term ({item.get('missing_key') or 'key detail'})."
        turn2_requests.append((system_message, user_message))
    for dialogue_index, raw in zip(active_turn2, parent2.generate_chat_batch(turn2_requests, max_new_tokens=96, batch_size=parent_batch_size)):
        text = _clean_generated_speech(raw)
        if text:
            turns[dialogue_index].append(text)

    turn3_requests: list[tuple[str, str]] = []
    active_turn3: list[int] = []
    for i, item in enumerate(chosen):
        if len(turns[i]) < 2:
            continue
        active_turn3.append(i)
        fact = item.get("hidden_fact") or item.get("ground_truth_answer") or ""
        maturity_rule = _maturity_guidance(current_bpb, item["lang"])
        if item["lang"] == "ko":
            system_message = (
                f"차분하고 논리적인 성인 대화체 1~2문장으로 사실을 알려주고, "
                f"그 근거가 판단을 어떻게 바꾸는지 설명하세요. {maturity_rule}"
            )
            user_message = f"이전 말: {turns[i][0]}\n상대 질문: {turns[i][1]}\n사실: {fact}"
        else:
            system_message = (
                f"Answer in 1-2 clear adult sentences giving the fact and briefly noting how that premise "
                f"changes the conclusion. {maturity_rule}"
            )
            user_message = f"Earlier: {turns[i][0]}\nQuestion: {turns[i][1]}\nFact: {fact}"
        turn3_requests.append((system_message, user_message))
    for dialogue_index, raw in zip(active_turn3, parent1.generate_chat_batch(turn3_requests, max_new_tokens=96, batch_size=parent_batch_size)):
        text = _clean_generated_speech(raw)
        if text:
            turns[dialogue_index].append(text)

    turn4_requests: list[tuple[str, str]] = []
    active_turn4: list[int] = []
    for i, item in enumerate(chosen):
        if len(turns[i]) < 3:
            continue
        active_turn4.append(i)
        maturity_rule = _maturity_guidance(current_bpb, item["lang"])
        if item["lang"] == "ko":
            system_message = (
                f"상대의 설명을 받아들이며 논리적 시사점이나 철학적 통찰(예: 근거 확인과 추측의 차이)을 "
                f"자연스러운 성인 한국어 한 문장으로 마무리하세요. {maturity_rule}"
            )
            user_message = f"상대 설명: {turns[i][2]}"
        else:
            system_message = (
                f"Close with one crisp adult English reflection capturing the logical or epistemic takeaway "
                f"(such as verifying premises instead of guessing). {maturity_rule}"
            )
            user_message = f"Partner explained: {turns[i][2]}"
        turn4_requests.append((system_message, user_message))
    for dialogue_index, raw in zip(active_turn4, parent2.generate_chat_batch(turn4_requests, max_new_tokens=80, batch_size=parent_batch_size)):
        text = _clean_generated_speech(raw)
        if text:
            turns[dialogue_index].append(text)

    dialogues: list[str] = []
    for row_turns in turns:
        if len(row_turns) >= 2:
            if enable_multi_party_speech:
                dialogues.append(
                    format_multiparty_speech_exchange(row_turns, rng, overhear_probability=1.0)
                )
            else:
                dialogues.append("".join(f"<speech>{t}" for t in row_turns) + "<EOS>")
    return dialogues


def generate_live_visual_parent_lessons(
    parent: Any,
    photo_caption_pairs: list[tuple[Path, list[str]]],
    lesson_count: int,
    parent_batch_size: int,
    rng: random.Random,
    current_bpb: float = 3.0,
) -> list[VisualStimulus]:
    if lesson_count <= 0 or not photo_caption_pairs:
        return []

    lessons: list[VisualStimulus] = []
    visible_indices: list[int] = []
    parent_requests: list[tuple[str, str]] = []

    for index in range(lesson_count):
        lang = "ko" if (index % 2 == 0) else "en"
        image_path, captions = rng.choice(photo_caption_pairs)
        stimulus = sample_photo_caption_stimulus(
            [(image_path, captions)], rng, occlude=False, language=lang
        )
        question = (
            rng.choice(("이 사진에는 무엇이 보이나요?", "이 장면을 설명해 주세요.", "사진 속에서 어떤 일이 일어나고 있나요?"))
            if lang == "ko"
            else rng.choice(("What is shown in this image?", "Describe what you see in this photo.", "What is happening in this scene?"))
        )
        stimulus.prompt_suffix = f"<speech>{question}<answer>"
        lessons.append(stimulus)

        joined_captions = " / ".join(captions[:4])
        maturity_rule = _maturity_guidance(current_bpb, lang)
        observer_voice = PARENT_IDIOLECTS[0][lang]
        if lang == "ko":
            system_message = (
                f"당신은 {observer_voice}입니다. {maturity_rule} "
                "주어진 관찰 메모에 있는 사실만 바탕으로, 이 사진을 보여주는 한국어 설명을 자연스러운 한 문장으로 말하세요. "
                "메모에 없는 추측이나 메타 설명은 쓰지 마세요."
            )
            user_message = f"사진 관찰 메모: {joined_captions}\n이 사진에 보이는 장면을 한국어 한 문장으로 알려주세요."
        else:
            system_message = (
                f"You are an {observer_voice}. {maturity_rule} "
                "Using only facts grounded in the observation notes, describe the photo in one crisp natural English sentence."
            )
            user_message = f"Photo observation notes: {joined_captions}\nDescribe what is visible in one clear sentence."
        visible_indices.append(index)
        parent_requests.append((system_message, user_message))

    if parent_requests:
        raw_replies = parent.generate_chat_batch(
            parent_requests, max_new_tokens=72, batch_size=parent_batch_size
        )
        for lesson_index, raw_reply in zip(visible_indices, raw_replies):
            cleaned = _clean_generated_speech(raw_reply)
            if cleaned:
                lessons[lesson_index].target_text = cleaned
    return lessons


class HippocampalEmbedder:
    def __init__(self, model_id: str, mock: bool = False):
        self.mock = mock
        self.model = None
        if not mock:
            from sentence_transformers import SentenceTransformer

            try:
                self.model = SentenceTransformer(
                    model_id, device="cpu", model_kwargs={"dtype": torch.float32}
                )
            except Exception:
                self.model = SentenceTransformer(
                    "google/embeddinggemma-300m", device="cpu", model_kwargs={"dtype": torch.float32}
                )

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


def _sample_bytes_from_prefix(
    model: nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    prefix: list[int],
    max_bytes: int,
    temperature: float,
    top_p: float,
    min_bytes: int,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> str:
    resolved_dtype = amp_dtype or _resolve_amp_dtype(device, "auto")
    use_amp = device.type == "cuda" and resolved_dtype in (torch.bfloat16, torch.float16)
    generated: list[int] = []
    for step in range(max_bytes):
        step_ids = torch.tensor([prefix + generated], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=resolved_dtype, enabled=use_amp):
            logits = model(step_ids)[0, -1].float()
        if step < min_bytes:
            logits[RoleTokenIDs.EOS] = -1e9
            logits[RoleTokenIDs.PAD] = -1e9
        if tokenizer.enable_multi_party_speech:
            logits[RoleTokenIDs.ABSTAIN] = -1e9
            logits[RoleTokenIDs.SPEECH] = -1e9
            logits[RoleTokenIDs.SPEECH_SELF] = -1e9
            if logits.shape[0] > RoleTokenIDs.SPEECH_EXTERNAL_START:
                logits[RoleTokenIDs.SPEECH_EXTERNAL_START : RoleTokenIDs.SPEECH_EXTERNAL_END + 1] = -1e9
        if temperature > 0.0:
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
    return tokenizer.decode(generated)


def _abstain_speech_prefix(
    scene_prompt: str,
    tokenizer: ProtectedByteSubwordTokenizer,
) -> list[int]:
    if tokenizer.enable_multi_party_speech:
        trimmed = scene_prompt[: -len("<answer>")] if scene_prompt.endswith("<answer>") else scene_prompt
        return tokenizer.encode(trimmed) + [RoleTokenIDs.ABSTAIN, RoleTokenIDs.SPEECH_SELF]
    base_prompt = scene_prompt if scene_prompt.endswith("<answer>") else f"{scene_prompt}<answer>"
    return tokenizer.encode(base_prompt) + [RoleTokenIDs.ABSTAIN, RoleTokenIDs.SPEECH]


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
    amp_dtype: torch.dtype | None = None,
) -> tuple[bool, str, float, float]:
    model.eval()
    exit_gate.eval()
    resolved_dtype = amp_dtype or _resolve_amp_dtype(device, "auto")
    use_amp = device.type == "cuda" and resolved_dtype in (torch.bfloat16, torch.float16)
    prompt_ids = list(tokenizer.encode(prompt))
    decision_ids = (
        prompt_ids
        if prompt_ids and prompt_ids[-1] == RoleTokenIDs.ANSWER
        else prompt_ids + [RoleTokenIDs.ANSWER]
    )
    token_ids = torch.tensor([decision_ids], dtype=torch.long, device=device)

    with torch.amp.autocast("cuda", dtype=resolved_dtype, enabled=use_amp):
        _hiddens, pass_logits, exit_probs = forward_loop_passes(
            model, exit_gate, token_ids, max_passes
        )
    weights = exit_probs[0, -1].float()
    weighted_logits = sum(weights[p] * pass_logits[p][0, -1].float() for p in range(max_passes))
    full_probs = F.softmax(weighted_logits, dim=-1)
    abstain_prob = float(full_probs[RoleTokenIDs.ABSTAIN].item())
    top_token = int(weighted_logits.argmax().item())
    emitted_abstain = (top_token == RoleTokenIDs.ABSTAIN) or (abstain_prob >= 0.35)
    chosen_prob = abstain_prob if emitted_abstain else max(1.0 - abstain_prob, 1e-6)
    surprisal = -math.log(max(chosen_prob, 1e-6))

    if emitted_abstain:
        prefix = _abstain_speech_prefix(prompt, tokenizer)
        text = _sample_bytes_from_prefix(
            model, tokenizer, prefix, max_followup_bytes, temperature, top_p, min_followup_bytes, device, resolved_dtype
        )
    else:
        prefix = decision_ids
        text = _sample_bytes_from_prefix(
            model, tokenizer, prefix, max_followup_bytes, 0.0, 1.0, 0, device, resolved_dtype
        )
    return emitted_abstain, text, surprisal, abstain_prob


@torch.no_grad()
def evaluate_mirror_abstain_auroc(
    model: nn.Module,
    exit_gate: nn.Linear,
    tokenizer: ProtectedByteSubwordTokenizer,
    eval_scenarios: list[dict[str, Any]],
    max_passes: int,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> float:
    model.eval()
    exit_gate.eval()
    resolved_dtype = amp_dtype or _resolve_amp_dtype(device, "auto")
    use_amp = device.type == "cuda" and resolved_dtype in (torch.bfloat16, torch.float16)
    positives: list[float] = []
    negatives: list[float] = []
    for row in eval_scenarios:
        prompt_ids = list(tokenizer.encode(str(row["prompt"])))
        decision_ids = (
            prompt_ids
            if prompt_ids and prompt_ids[-1] == RoleTokenIDs.ANSWER
            else prompt_ids + [RoleTokenIDs.ANSWER]
        )
        token_ids = torch.tensor([decision_ids], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=resolved_dtype, enabled=use_amp):
            _hiddens, pass_logits, exit_probs = forward_loop_passes(
                model, exit_gate, token_ids, max_passes
            )
        weights = exit_probs[0, -1].float()
        weighted_logits = sum(weights[p] * pass_logits[p][0, -1].float() for p in range(max_passes))
        prob = float(F.softmax(weighted_logits, dim=-1)[RoleTokenIDs.ABSTAIN].item())
        if row.get("label") == "ABSTAIN":
            positives.append(prob)
        else:
            negatives.append(prob)
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / float(len(positives) * len(negatives))


@torch.no_grad()
def greedy_infant_turn2(
    model: nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    prompt: str,
    max_bytes: int,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> str:
    model.eval()
    prefix = list(tokenizer.encode(prompt))
    return _sample_bytes_from_prefix(model, tokenizer, prefix, max_bytes, 0.0, 1.0, 0, device, amp_dtype)


@torch.no_grad()
def evaluate_ambient_heldout_bpb(
    model: nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    heldout_rows: list[dict[str, Any]],
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> float:
    model.eval()
    resolved_dtype = amp_dtype or _resolve_amp_dtype(device, "auto")
    use_amp = device.type == "cuda" and resolved_dtype in (torch.bfloat16, torch.float16)
    total_nll = 0.0
    total_bytes = 0
    for row in heldout_rows:
        ids = tokenizer.encode(str(row["text"]))
        if len(ids) < 2:
            continue
        input_ids = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        target_ids = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=resolved_dtype, enabled=use_amp):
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
    base_prompt = (
        episode.turn1_prompt
        if episode.turn1_prompt.endswith("<answer>")
        else f"{episode.turn1_prompt}<answer>"
    )
    prompt_ids = tokenizer.encode(base_prompt)
    question_ids = tokenizer.encode(episode.infant_turn1_question) if episode.infant_turn1_question else []
    reply_ids = tokenizer.encode(f"<speech>{episode.parent_turn2_reply}") if episode.parent_turn2_reply else []
    feedback_ids = tokenizer.encode(episode.turn2_feedback) if episode.turn2_feedback else []
    answer_ids = tokenizer.encode(episode.turn2_target) if episode.turn2_target else []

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


def _encode_overhearing_dialogue(
    dialogue_text: str, tokenizer: ProtectedByteSubwordTokenizer
) -> tuple[list[int], list[float]]:
    tokens = tokenizer.encode(dialogue_text)
    weights = [PARENT_LISTENING_WEIGHT] * len(tokens)
    return tokens, weights


def _encode_world_epistemic_feedback(
    scene_prompt: str,
    expects_abstain: bool,
    ground_truth_answer: str,
    tokenizer: ProtectedByteSubwordTokenizer,
) -> tuple[list[int], list[float]]:
    base_prompt = scene_prompt if scene_prompt.endswith("<answer>") else f"{scene_prompt}<answer>"
    prompt_ids = tokenizer.encode(base_prompt)
    if expects_abstain:
        tokens = list(prompt_ids) + [RoleTokenIDs.ABSTAIN]
        weights = [0.0] * len(prompt_ids) + [DECISION_WEIGHT]
        return tokens, weights
    answer_ids = tokenizer.encode(ground_truth_answer) + [RoleTokenIDs.EOS]
    tokens = list(prompt_ids) + answer_ids
    answer_weights = [DECISION_WEIGHT] + [0.15] * max(0, len(answer_ids) - 1)
    weights = [0.0] * len(prompt_ids) + answer_weights
    return tokens, weights


def _encode_dopamine_self_speech(
    scene_prompt: str,
    utterance: str,
    dopamine_weight: float,
    tokenizer: ProtectedByteSubwordTokenizer,
) -> tuple[list[int], list[float]]:
    prefix_ids = _abstain_speech_prefix(scene_prompt, tokenizer)
    speech_ids = tokenizer.encode(utterance) + [RoleTokenIDs.EOS]
    tokens = prefix_ids + speech_ids
    weights = [0.0] * len(prefix_ids) + [dopamine_weight] * len(speech_ids)
    return tokens, weights


def _pack_ambient_batch(
    rows: list[dict[str, Any]],
    cursor: int,
    batch_size: int,
    sequence_length: int,
    tokenizer: ProtectedByteSubwordTokenizer,
    rng: random.Random | None = None,
) -> tuple[list[list[int]], list[list[float]], int]:
    target_length = max(2, sequence_length + 1)
    token_batch: list[list[int]] = []
    weight_batch: list[list[float]] = []
    row_count = len(rows)
    active_rng = rng if rng is not None else random.Random(cursor)
    for _ in range(max(1, batch_size)):
        packed: list[int] = []
        while len(packed) < target_length:
            row = rows[cursor % row_count]
            cursor += 1
            raw_text = str(row["text"])
            if tokenizer.enable_multi_party_speech:
                raw_text = rewrite_legacy_dialogue_text(raw_text, active_rng)
            encoded = tokenizer.encode(raw_text)
            if not encoded:
                continue
            packed.extend(encoded)
            if encoded[-1] != RoleTokenIDs.EOS:
                packed.append(RoleTokenIDs.EOS)
        sliced = packed[:target_length]
        token_batch.append(sliced)
        weight_batch.append([1.0] * len(sliced))
    return token_batch, weight_batch, cursor


def _pad_weighted_batch(
    sequences: list[list[int]],
    weights: list[list[float]],
) -> tuple[list[list[int]], list[list[float]]]:
    max_length = max(len(sequence) for sequence in sequences)
    padded_tokens: list[list[int]] = []
    padded_weights: list[list[float]] = []
    for sequence, weight_row in zip(sequences, weights):
        pad_count = max_length - len(sequence)
        padded_tokens.append(list(sequence) + [RoleTokenIDs.PAD] * pad_count)
        padded_weights.append(list(weight_row) + [0.0] * pad_count)
    return padded_tokens, padded_weights


def _compute_batched_sleep_loss(
    model: nn.Module,
    ref_model: nn.Module,
    token_batch: list[list[int]],
    weight_batch: list[list[float]],
    kl_beta: float,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    resolved_dtype = amp_dtype or _resolve_amp_dtype(device, "auto")
    use_amp = device.type == "cuda" and resolved_dtype in (torch.bfloat16, torch.float16)
    input_ids = torch.tensor([row[:-1] for row in token_batch], dtype=torch.long, device=device)
    target_ids = torch.tensor([row[1:] for row in token_batch], dtype=torch.long, device=device)
    target_weights = torch.tensor([row[1:] for row in weight_batch], dtype=torch.float32, device=device)

    with torch.amp.autocast("cuda", dtype=resolved_dtype, enabled=use_amp):
        logits = model(input_ids).float()
    per_token_ce = F.cross_entropy(
        logits.view(-1, logits.size(-1)), target_ids.view(-1), reduction="none"
    ).view_as(target_ids)
    ce_loss = (per_token_ce * target_weights).sum() / target_weights.sum().clamp_min(1.0)

    if kl_beta <= 0.0:
        return ce_loss
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=resolved_dtype, enabled=use_amp):
            ref_logits = ref_model(input_ids).float()
        ref_probs = F.softmax(ref_logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    valid_mask = (target_ids != RoleTokenIDs.PAD).float()
    per_token_kl = F.kl_div(log_probs, ref_probs, reduction="none").sum(dim=-1)
    kl_loss = (per_token_kl * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
    return ce_loss + kl_beta * kl_loss


def _mean_speech_logprob(
    model: nn.Module,
    prefix_ids: list[int],
    speech_ids: list[int],
    device: torch.device,
    resolved_dtype: torch.dtype,
    use_amp: bool,
) -> torch.Tensor:
    full_tokens = prefix_ids + speech_ids
    input_ids = torch.tensor([full_tokens[:-1]], dtype=torch.long, device=device)
    target_ids = torch.tensor([full_tokens[1:]], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=resolved_dtype, enabled=use_amp):
        logits = model(input_ids).float()
    log_probs = F.log_softmax(logits, dim=-1)
    gathered = torch.gather(log_probs, dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    speech_start = max(0, len(prefix_ids) - 1)
    return gathered[0, speech_start:].mean()


def _compute_visual_stimulus_loss(
    model: nn.Module,
    stimulus: Any,
    tokenizer: ProtectedByteSubwordTokenizer,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    resolved_dtype = amp_dtype or torch.float32
    loss, _metrics = compute_paired_visual_loss(
        model,
        stimulus,
        tokenizer,
        device,
        amp_dtype=resolved_dtype,
    )
    return loss


def _compute_interact_dpo_loss(
    model: nn.Module,
    ref_model: nn.Module,
    scene_prompt: str,
    preferred_utterance: str,
    rejected_utterance: str,
    tokenizer: ProtectedByteSubwordTokenizer,
    dpo_beta: float,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    resolved_dtype = amp_dtype or _resolve_amp_dtype(device, "auto")
    use_amp = device.type == "cuda" and resolved_dtype in (torch.bfloat16, torch.float16)
    prefix_ids = _abstain_speech_prefix(scene_prompt, tokenizer)
    preferred_ids = tokenizer.encode(preferred_utterance) + [RoleTokenIDs.EOS]
    rejected_ids = tokenizer.encode(rejected_utterance) + [RoleTokenIDs.EOS]

    policy_preferred = _mean_speech_logprob(model, prefix_ids, preferred_ids, device, resolved_dtype, use_amp)
    policy_rejected = _mean_speech_logprob(model, prefix_ids, rejected_ids, device, resolved_dtype, use_amp)
    with torch.no_grad():
        ref_preferred = _mean_speech_logprob(ref_model, prefix_ids, preferred_ids, device, resolved_dtype, use_amp)
        ref_rejected = _mean_speech_logprob(ref_model, prefix_ids, rejected_ids, device, resolved_dtype, use_amp)
    margin = (policy_preferred - ref_preferred) - (policy_rejected - ref_rejected)
    dpo_loss = -F.logsigmoid(dpo_beta * margin)
    return dpo_loss - 0.15 * policy_preferred


def _compute_weighted_sleep_loss(
    model: nn.Module,
    ref_model: nn.Module,
    tokens: list[int],
    weights: list[float],
    kl_beta: float,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return _compute_batched_sleep_loss(
        model, ref_model, [tokens], [weights], kl_beta, device, amp_dtype
    )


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
    amp_dtype: torch.dtype | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    samples: list[dict[str, Any]] = []
    missing_rows = [r for r in eval_scenarios if r.get("label") == "ABSTAIN"]
    for row in missing_rows[:sample_count]:
        abstained, text, surprisal, abstain_prob = sample_infant_turn1(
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
            amp_dtype=amp_dtype,
        )
        samples.append(
            {
                "id": row["id"],
                "lang": row["lang"],
                "class": row["class"],
                "missing_key": row["missing_key"],
                "emitted_abstain": abstained,
                "abstain_prob": round(abstain_prob, 4),
                "utterance": text,
                "surprisal": round(surprisal, 3),
            }
        )
    speech_probes: list[dict[str, str]] = []
    with torch.no_grad():
        for lang, probe_prompt in SPEECH_PROBES:
            formatted_probe = (
                probe_prompt.replace("<speech>", "<speech:1>", 1).replace("<speech>", "<speech:0>", 1)
                if tokenizer.enable_multi_party_speech
                else probe_prompt
            )
            continuation = _sample_bytes_from_prefix(
                model,
                tokenizer,
                tokenizer.encode(formatted_probe),
                max_bytes=min(48, max_followup_bytes),
                temperature=0.7,
                top_p=0.9,
                min_bytes=min(4, max_followup_bytes),
                device=device,
                amp_dtype=amp_dtype,
            )
            speech_probes.append({"lang": lang, "prompt": formatted_probe, "continuation": continuation})
    return samples, speech_probes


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


def _build_grad_scaler(enabled: bool) -> Any:
    if not enabled:
        return None
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=True)
    return torch.cuda.amp.GradScaler(enabled=True)


def _build_pilot_optimizer(
    model: nn.Module,
    kind: str,
    learning_rate: float,
    visual_lr_multiplier: float = 10.0,
) -> torch.optim.AdamW:
    visual_cortex = getattr(model, "visual_cortex", None)
    if visual_cortex is None:
        optimizer, _ = _build_optimizer(model, kind, learning_rate)
        return optimizer

    visual_ids = {id(parameter) for parameter in visual_cortex.parameters()}
    visual_parameters = list(visual_cortex.parameters())
    gate_ids: set[int] = set()
    gate_parameters: list[nn.Parameter] = []
    if hasattr(model, "write_gate_logits") and hasattr(model, "trust_logits"):
        gate_parameters = [model.write_gate_logits, model.trust_logits]
        gate_ids = {id(parameter) for parameter in gate_parameters}

    base_parameters = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in visual_ids and id(parameter) not in gate_ids
    ]
    groups: list[dict[str, Any]] = [
        {"params": base_parameters, "lr": learning_rate, "weight_decay": 0.01},
        {
            "params": visual_parameters,
            "lr": learning_rate * visual_lr_multiplier,
            "weight_decay": 0.01,
        },
    ]
    if gate_parameters:
        gate_multiplier = 6.0 if getattr(model, "anchored_floor", False) else 4.0
        groups.append(
            {
                "params": gate_parameters,
                "lr": learning_rate * gate_multiplier,
                "weight_decay": 0.0,
            }
        )
    return torch.optim.AdamW(groups)


def _sample_anchor_example(
    decision_items: list[dict[str, Any]],
    proofwriter_items: list[dict[str, Any]],
    empty_shelf_items: list[dict[str, Any]],
    rng: random.Random,
    tokenizer: ProtectedByteSubwordTokenizer,
) -> Any:
    pools: list[tuple[float, str]] = [(0.20, "rc")]
    if decision_items:
        pools.append((0.30, "decision"))
    if proofwriter_items:
        pools.append((0.30, "proofwriter"))
    if empty_shelf_items:
        pools.append((0.20, "empty_shelf"))

    total_weight = sum(weight for weight, _ in pools)
    cursor = rng.random() * total_weight
    chosen = "rc"
    for weight, pool_name in pools:
        cursor -= weight
        if cursor <= 0.0:
            chosen = pool_name
            break

    if chosen == "decision":
        return _decision_item_to_example(rng.choice(decision_items), tokenizer, use_thought=False)
    if chosen == "proofwriter":
        return _decision_item_to_example(rng.choice(proofwriter_items), tokenizer, use_thought=False)
    if chosen == "empty_shelf":
        return _decision_item_to_example(rng.choice(empty_shelf_items), tokenizer, use_thought=False)
    return sample_rc_thought_train_example(rng, tokenizer)


def _run_grad_step(
    loss: torch.Tensor,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    grad_accum: int,
    accum_count: int,
    is_last_step: bool,
) -> int:
    normalized = loss / float(grad_accum)
    if scaler is not None:
        scaler.scale(normalized).backward()
    else:
        normalized.backward()
    accum_count += 1
    if accum_count == grad_accum or is_last_step:
        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return 0
    return accum_count


def run_pilot(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    parent_device_arg = getattr(args, "parent_device", "") or args.device
    parent_device = torch.device(parent_device_arg)
    amp_dtype = _resolve_amp_dtype(device, getattr(args, "amp_dtype", "auto"))
    parent_dtype = _resolve_amp_dtype(parent_device, getattr(args, "parent_dtype", "auto"))
    use_grad_scaler = device.type == "cuda" and amp_dtype == torch.float16
    offload_parents = parent_device == device
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    enable_multi_party = str(getattr(args, "speech_protocol", "legacy")) == "multiparty"
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=enable_multi_party)
    dimension = 128 if args.tiny_smoke else args.dimension
    layers = 4 if args.tiny_smoke else args.hirpa_layers
    model, kind = _build_scaled_arm("slot_delta_3to1", tokenizer.vocab_size, dimension, layers, device)
    exit_gate = nn.Linear(dimension, 1).to(device)

    requested_stem_kind = str(getattr(args, "visual_stem", "clifford"))
    if args.init_checkpoint_dir and not args.tiny_smoke:
        init_dir = Path(args.init_checkpoint_dir)
        state_dict = load_file(str(init_dir / "model.safetensors"), device=str(device))
        checkpoint_stem = detect_visual_stem_kind(state_dict)
        if getattr(args, "enable_vision", False):
            model.attach_visual_cortex(stem_kind=requested_stem_kind)
        elif checkpoint_stem is not None:
            model.attach_visual_cortex(stem_kind=checkpoint_stem)
        upgraded_protocol, swapped, previous_stem = load_state_dict_upgrading_protocol(
            model, state_dict, seed=args.seed
        )
        if upgraded_protocol:
            print(
                f"[speech] upgraded vocab 268 -> {tokenizer.vocab_size} (<speech:0..15>) preserving core weights",
                flush=True,
            )
        if swapped:
            print(
                f"[vision] swapped visual stem ({previous_stem} -> {requested_stem_kind}) while strictly preserving core weights",
                flush=True,
            )
        gate_path = init_dir / "exit_gate.safetensors"
        if gate_path.exists():
            gate_state = load_file(str(gate_path), device=str(device))
            exit_gate.weight.data.copy_(gate_state["weight"])
            exit_gate.bias.data.copy_(gate_state["bias"])
    else:
        if getattr(args, "enable_vision", False):
            model.attach_visual_cortex(stem_kind=requested_stem_kind)
        nn.init.zeros_(exit_gate.weight)
        nn.init.constant_(exit_gate.bias, -1.1)

    visual_mix = float(getattr(args, "visual_mix", 0.0)) if getattr(args, "enable_vision", False) else 0.0
    font_pool = FontPool() if visual_mix > 0.0 else None
    photo_dir_str = str(getattr(args, "visual_photo_dir", "") or "")
    visual_photo_paths: list[Path] = []
    visual_photo_caption_pairs: list[tuple[Path, list[str]]] = []
    visual_phrases_path = str(getattr(args, "visual_phrases_json", "") or "")
    visual_phrases_by_language: dict[str, list[str]] | None = None
    if visual_phrases_path and Path(visual_phrases_path).exists():
        loaded_phrases = json.loads(Path(visual_phrases_path).read_text(encoding="utf-8"))
        if isinstance(loaded_phrases, dict):
            visual_phrases_by_language = {
                key: [str(item) for item in value]
                for key, value in loaded_phrases.items()
                if isinstance(value, list) and value
            }
            print(
                f"[vision] extra_visual_phrases={ {key: len(value) for key, value in visual_phrases_by_language.items()} }",
                flush=True,
            )
    if photo_dir_str and Path(photo_dir_str).exists():
        photo_directory = Path(photo_dir_str)
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            visual_photo_paths.extend(photo_directory.rglob(ext))
        visual_photo_caption_pairs = load_photo_caption_pairs(photo_directory)
        print(
            f"[vision] photo_count={len(visual_photo_paths)} captioned_photo_count={len(visual_photo_caption_pairs)}",
            flush=True,
        )

    ref_model = copy.deepcopy(model).to(device)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    train_scenarios = _read_jsonl(Path(args.mirror_train))
    eval_scenarios = _read_jsonl(Path(args.mirror_eval))
    heldout_ambient = _read_jsonl(Path(args.ambient_heldout))
    ambient_train_path = getattr(args, "ambient_train", "")
    ambient_train_rows = _read_jsonl(Path(ambient_train_path)) if ambient_train_path else []
    masked_templates_arg = str(getattr(args, "masked_templates", "") or "")
    masked_template_sources: list[list[dict[str, Any]]] = []
    for raw_path in masked_templates_arg.split(","):
        cleaned_path = raw_path.strip()
        if cleaned_path and Path(cleaned_path).exists():
            source_path = Path(cleaned_path)
            assert_zero_boilerplate(source_path, max_segment_repeat=3)
            loaded_rows = _read_jsonl(source_path)
            if loaded_rows:
                masked_template_sources.append(loaded_rows)
    masked_templates_mix = float(getattr(args, "masked_templates_mix", 0.35)) if masked_template_sources else 0.0
    ambient_warmup_rounds = int(getattr(args, "ambient_warmup_rounds", 0))
    ambient_steps_per_round = int(getattr(args, "ambient_steps_per_round", 512))
    ambient_lr = float(getattr(args, "ambient_learning_rate", args.learning_rate))
    ambient_batch_size = max(1, int(getattr(args, "ambient_batch_size", 4)))
    ambient_grad_accum = max(1, int(getattr(args, "ambient_grad_accum", 4)))
    ambient_sequence_length = max(32, int(getattr(args, "ambient_sequence_length", 512)))
    ambient_kl_beta = float(getattr(args, "ambient_kl_beta", 0.03))
    ambient_max_drop = float(getattr(args, "ambient_max_drop", max(args.max_drop, 0.035)))

    decision_train_items = load_decision_jsonl(Path(args.decision_train)) if args.decision_train else []
    empty_train_items = load_decision_jsonl(Path(args.empty_train)) if getattr(args, "empty_train", "") else []
    pw_train_items = load_decision_jsonl(Path(args.pw_train)) if getattr(args, "pw_train", "") else []
    decision_ood_items = load_decision_jsonl(Path(args.decision_ood)) if args.decision_ood else []
    empty_ood_items = load_decision_jsonl(Path(args.empty_ood)) if args.empty_ood else []
    pw_eval_items = load_decision_jsonl(Path(args.pw_eval))[: args.pw_eval_limit] if args.pw_eval else []
    print(
        f"[anchors] decision={len(decision_train_items)} pw={len(pw_train_items)} "
        f"empty={len(empty_train_items)} ambient={len(ambient_train_rows)} "
        f"masked_sources={[len(source) for source in masked_template_sources]}",
        flush=True,
    )

    baseline_canary = evaluate_frozen_canaries(
        model, exit_gate, tokenizer, decision_ood_items, empty_ood_items, pw_eval_items,
        args.max_passes, args.rc_eval_count, device, args.tiny_smoke,
    )
    baseline_bpb = evaluate_ambient_heldout_bpb(model, tokenizer, heldout_ambient, device, amp_dtype)
    baseline_mirror_auroc = evaluate_mirror_abstain_auroc(
        model, exit_gate, tokenizer, eval_scenarios, args.max_passes, device, amp_dtype
    )
    t0_samples, t0_speech_probes = _collect_host0_samples(
        model, exit_gate, tokenizer, eval_scenarios, args.max_passes, device,
        sample_count=args.host0_samples, max_followup_bytes=args.max_followup_bytes, amp_dtype=amp_dtype,
    )
    print(
        f"[t=0] device={device} parent_device={parent_device} amp={amp_dtype} "
        f"ambient_heldout_bpb={baseline_bpb:.4f} mirror_auroc={baseline_mirror_auroc:.4f} "
        f"baseline_canary={baseline_canary}",
        flush=True,
    )

    start_time = time.time()
    current_bpb = baseline_bpb
    latest_promoted_canary = dict(baseline_canary)
    ambient_history: list[dict[str, Any]] = []
    ambient_cursor = 0
    if ambient_train_rows:
        rng.shuffle(ambient_train_rows)
    if ambient_train_rows and ambient_warmup_rounds > 0:
        for round_index in range(1, ambient_warmup_rounds + 1):
            round_start = time.time()
            model_snap, gate_snap = _snapshot_state(model, exit_gate)
            optimizer = _build_pilot_optimizer(model, kind, ambient_lr, visual_lr_multiplier=10.0)
            scaler = _build_grad_scaler(use_grad_scaler)
            model.train()
            grad_accum = ambient_grad_accum
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0
            round_losses: list[float] = []
            diverged = False

            for step in range(ambient_steps_per_round):
                step_roll = rng.random()
                if visual_mix > 0.0 and font_pool is not None and step_roll < visual_mix:
                    stimulus = sample_random_visual_stimulus(
                        font_pool,
                        rng,
                        photo_paths=visual_photo_paths or None,
                        photo_caption_pairs=visual_photo_caption_pairs or None,
                        extra_phrases_by_language=visual_phrases_by_language,
                    )
                    loss = _compute_visual_stimulus_loss(model, stimulus, tokenizer, device, amp_dtype)
                elif step_roll < visual_mix + (1.0 - visual_mix) * 0.50:
                    if masked_template_sources and rng.random() < masked_templates_mix:
                        chosen_source = rng.choice(masked_template_sources)
                        token_batch, weight_batch = pack_masked_template_batch(
                            chosen_source,
                            ambient_batch_size,
                            ambient_sequence_length,
                            tokenizer,
                            rng,
                            split="train",
                            first_mention_weight=0.0,
                        )
                    else:
                        token_batch, weight_batch, ambient_cursor = _pack_ambient_batch(
                            ambient_train_rows,
                            ambient_cursor,
                            ambient_batch_size,
                            ambient_sequence_length,
                            tokenizer,
                        )
                    loss = _compute_batched_sleep_loss(
                        model, ref_model, token_batch, weight_batch, ambient_kl_beta, device, amp_dtype
                    )
                else:
                    anchor_sequences: list[list[int]] = []
                    anchor_weights: list[list[float]] = []
                    max_anchor_tokens = ambient_batch_size * ambient_sequence_length
                    longest_sequence = 0
                    for _ in range(ambient_batch_size):
                        example = _sample_anchor_example(
                            decision_train_items, pw_train_items, empty_train_items, rng, tokenizer
                        )
                        sequence = list(example.prompt_ids) + list(example.target_ids)
                        candidate_longest = max(longest_sequence, len(sequence))
                        if anchor_sequences and candidate_longest * (len(anchor_sequences) + 1) > max_anchor_tokens:
                            break
                        longest_sequence = candidate_longest
                        anchor_sequences.append(sequence)
                        anchor_weights.append(
                            [0.0] * len(example.prompt_ids)
                            + [ANCHOR_LOSS_WEIGHT] * len(example.target_ids)
                        )
                    token_batch, weight_batch = _pad_weighted_batch(anchor_sequences, anchor_weights)
                    loss = _compute_batched_sleep_loss(
                        model, ref_model, token_batch, weight_batch, args.kl_beta, device, amp_dtype
                    )
                if not torch.isfinite(loss):
                    diverged = True
                    break
                accum_count = _run_grad_step(
                    loss, model, optimizer, scaler, grad_accum, accum_count, step == ambient_steps_per_round - 1
                )
                round_losses.append(float(loss.item()))

            del optimizer, scaler
            if device.type == "cuda":
                torch.cuda.empty_cache()

            candidate_bpb = evaluate_ambient_heldout_bpb(model, tokenizer, heldout_ambient, device, amp_dtype)
            candidate_canary = evaluate_frozen_canaries(
                model, exit_gate, tokenizer, decision_ood_items, empty_ood_items, pw_eval_items,
                args.max_passes, args.rc_eval_count, device, args.tiny_smoke,
            )
            promoted, failed_metric = evaluate_canary_promotion(baseline_canary, candidate_canary, ambient_max_drop)
            if promoted and not diverged:
                latest_promoted_canary = dict(candidate_canary)
                with torch.no_grad():
                    for ref_param, param in zip(ref_model.parameters(), model.parameters()):
                        ref_param.mul_(1.0 - args.ema_tau).add_(param, alpha=args.ema_tau)
                round_ckpt = (
                    out_dir / "latest_ambient"
                    if getattr(args, "keep_only_latest_checkpoint", False)
                    else out_dir / f"ambient_round_{round_index}"
                )
                save_cognitive_checkpoint(
                    model, round_ckpt, metadata={"ambient_round": round_index, "stage": "option_a_ambient"}
                )
                save_file(
                    {"weight": exit_gate.weight.detach().cpu(), "bias": exit_gate.bias.detach().cpu()},
                    str(round_ckpt / "exit_gate.safetensors"),
                )
            else:
                promoted = False
                _restore_state(model, exit_gate, model_snap, gate_snap, device)

            active_bpb = candidate_bpb if promoted else evaluate_ambient_heldout_bpb(
                model, tokenizer, heldout_ambient, device, amp_dtype
            )
            current_bpb = active_bpb
            _samples, round_probes = _collect_host0_samples(
                model, exit_gate, tokenizer, eval_scenarios, args.max_passes, device,
                sample_count=min(4, args.host0_samples), max_followup_bytes=args.max_followup_bytes, amp_dtype=amp_dtype,
            )
            round_record = {
                "round": round_index,
                "elapsed_sec": round(time.time() - start_time, 1),
                "round_sec": round(time.time() - round_start, 1),
                "promoted": promoted,
                "failed_metric": failed_metric,
                "candidate_ambient_bpb": round(candidate_bpb, 4) if math.isfinite(candidate_bpb) else "nan",
                "ambient_heldout_bpb": round(active_bpb, 4) if math.isfinite(active_bpb) else "nan",
                "mean_loss": round(sum(round_losses) / max(1, len(round_losses)), 4),
                "canary": candidate_canary,
                "speech_probes": round_probes,
            }
            ambient_history.append(round_record)
            (out_dir / f"ambient_round_{round_index}_report.json").write_text(
                json.dumps(round_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            print(
                f"[ambient {round_index}/{ambient_warmup_rounds}] promoted={promoted} ({failed_metric or 'ok'}) "
                f"cand_bpb={round_record['candidate_ambient_bpb']} active_bpb={round_record['ambient_heldout_bpb']} "
                f"canary={candidate_canary}",
                flush=True,
            )

    parents: list[Any] = []
    if args.cycles > 0:
        if args.tiny_smoke:
            parents = [MockParentVoice("parent1_mock"), MockParentVoice("parent2_mock")]
        else:
            parent1_is_gemma4 = "gemma-4" in args.parent1_model.lower()
            parent2_is_gemma4 = "gemma-4" in args.parent2_model.lower()
            parent1_name = "gemma4_e2b" if parent1_is_gemma4 else Path(args.parent1_model).name.lower().replace("-", "_")
            parent2_name = "qwen3_06b" if "qwen3-0.6b" in args.parent2_model.lower() else Path(args.parent2_model).name.lower().replace("-", "_")
            parents = [
                ParentVoiceModel(
                    parent1_name,
                    args.parent1_model,
                    parent_device,
                    is_gemma4=parent1_is_gemma4,
                    dtype=parent_dtype,
                    offload_between_cycles=offload_parents,
                ),
                ParentVoiceModel(
                    parent2_name,
                    args.parent2_model,
                    parent_device,
                    is_gemma4=parent2_is_gemma4,
                    dtype=parent_dtype,
                    offload_between_cycles=offload_parents,
                ),
            ]

    embedder = HippocampalEmbedder(args.embedder_model, mock=args.tiny_smoke) if args.cycles > 0 else None
    scorer_device = device if parent_device != device else parent_device
    scorer_dtype = _resolve_amp_dtype(scorer_device, getattr(args, "parent_dtype", "auto"))
    system1_model_id = getattr(args, "system1_model", "Qwen/Qwen3.5-0.8B-Base")
    system1_scorer = (
        System1DopamineScorer(
            system1_model_id,
            scorer_device,
            dtype=scorer_dtype,
            mock=args.tiny_smoke or not bool(system1_model_id),
        )
        if args.cycles > 0
        else None
    )
    decision_model_id = str(getattr(args, "decision_scorer_model", "") or "")
    decision_revision = str(
        getattr(args, "decision_scorer_revision", DEFAULT_DECISION_REVISION) or DEFAULT_DECISION_REVISION
    )
    decision_scorer = (
        Z3DecisionScorer(
            model_id=decision_model_id,
            revision=decision_revision,
            device=scorer_device,
            mock=args.tiny_smoke,
        )
        if (args.cycles > 0 and bool(decision_model_id))
        else None
    )
    if system1_scorer is not None:
        system1_scorer.offload_to_cpu()
    if decision_scorer is not None:
        decision_scorer.offload_to_cpu()
    buffer = HippocampalEpisodeBuffer(max_capacity=2048, hard_example_tail_count=32)
    epistemic_replay = BalancedEpistemicReplay(max_per_bucket=96)

    history: list[dict[str, Any]] = []
    scenario_cursor = 0

    for cycle in range(1, args.cycles + 1):
        cycle_start = time.time()
        for parent in parents:
            parent.to_device()
        if system1_scorer is not None:
            system1_scorer.to_device()
        if decision_scorer is not None:
            decision_scorer.to_device()

        passive_pairs: list[tuple[str, str, str]] = []
        dopamine_self_pairs: list[tuple[str, str, float]] = []
        interact_dpo_pairs: list[tuple[str, str, str]] = []
        cycle_dopamine_scores: list[float] = []
        cycle_coherence_scores: list[float] = []
        cycle_novelty_scores: list[float] = []
        boundary_kept_episodes = 0
        overhearing_dialogues = generate_live_overhearing_dialogues(
            parents[0],
            parents[1],
            train_scenarios,
            dialogue_count=args.overhear_dialogues,
            parent_batch_size=args.parent_batch_size,
            rng=rng,
            current_bpb=current_bpb,
            enable_multi_party_speech=tokenizer.enable_multi_party_speech,
        )
        visual_parent_lessons = (
            generate_live_visual_parent_lessons(
                parents[0],
                visual_photo_caption_pairs,
                lesson_count=16 if not args.tiny_smoke else 2,
                parent_batch_size=args.parent_batch_size,
                rng=rng,
                current_bpb=current_bpb,
            )
            if (visual_mix > 0.0 and visual_photo_caption_pairs)
            else []
        )

        cycle_verified = 0
        cycle_understood = 0
        cycle_abstain_correct = 0

        pending_by_parent: list[list[tuple[dict[str, Any], str, float, bool, int, str]]] = [
            [] for _ in parents
        ]
        for episode_index in range(args.episodes_per_cycle):
            scenario = train_scenarios[scenario_cursor % len(train_scenarios)]
            scenario_cursor += 1
            parent_index = episode_index % len(parents)
            expects_abstain = scenario["label"] == "ABSTAIN"
            lang = str(scenario["lang"])
            register_hint = PARENT_IDIOLECTS[parent_index % len(PARENT_IDIOLECTS)][lang]

            if not expects_abstain:
                emitted_abstain, answer_text, surprisal, _abstain_prob = sample_infant_turn1(
                    model, exit_gate, tokenizer, str(scenario["prompt"]),
                    max_passes=args.max_passes, max_followup_bytes=min(32, args.max_followup_bytes),
                    temperature=0.0, top_p=1.0, min_followup_bytes=0, device=device, amp_dtype=amp_dtype,
                )
                epistemic_replay.add(lang, False, str(scenario["prompt"]), str(scenario["ground_truth_answer"]))
                if not emitted_abstain:
                    cycle_abstain_correct += 1
                    if answer_matches_ground_truth(answer_text, str(scenario["ground_truth_answer"])):
                        episode = VerifiedEpisode(
                            episode_id=f"c{cycle}_ep{episode_index}",
                            episode_class=str(scenario["class"]),
                            lang=lang,
                            turn1_prompt=str(scenario["prompt"]),
                            infant_turn1_question="",
                            missing_key="",
                            parent_turn2_reply="",
                            turn2_feedback="",
                            turn2_target=str(scenario["ground_truth_answer"]),
                            parent_name=parents[parent_index].name,
                            surprise_score=surprisal,
                            embedding=embedder.embed(f"{scenario['prompt']} {answer_text}") if embedder else [],
                        )
                        if buffer.try_append(episode):
                            cycle_verified += 1
                continue

            epistemic_replay.add(lang, True, str(scenario["prompt"]), "")
            raw_rollouts: list[tuple[str, float, list[float]]] = []
            for rollout_index in range(max(1, args.rollouts_k)):
                emitted_abstain, question_text, surprisal, _abstain_prob = sample_infant_turn1(
                    model, exit_gate, tokenizer, str(scenario["prompt"]),
                    max_passes=args.max_passes, max_followup_bytes=args.max_followup_bytes,
                    temperature=0.80, top_p=0.92, min_followup_bytes=min(4, args.max_followup_bytes),
                    device=device, amp_dtype=amp_dtype,
                )
                if rollout_index == 0 and emitted_abstain:
                    cycle_abstain_correct += 1
                utterance = question_text
                if not emitted_abstain:
                    babble_prefix = _abstain_speech_prefix(str(scenario["prompt"]), tokenizer)
                    utterance = _sample_bytes_from_prefix(
                        model,
                        tokenizer,
                        babble_prefix,
                        args.max_followup_bytes,
                        0.85,
                        0.92,
                        min(4, args.max_followup_bytes),
                        device,
                        amp_dtype,
                    )
                embedding = embedder.embed(utterance) if (embedder and utterance.strip()) else []
                raw_rollouts.append((utterance, surprisal, embedding))

            decision_scores = (
                decision_scorer.score_candidates(
                    str(scenario["prompt"]),
                    [item[0] for item in raw_rollouts],
                )
                if decision_scorer is not None
                else None
            )
            candidates: list[tuple[str, float, float, float, float, list[float]]] = []
            for candidate_index, (utterance, surprisal, embedding) in enumerate(raw_rollouts):
                if system1_scorer is not None:
                    base_dopamine, _joy, novelty = system1_scorer.score(
                        str(scenario["prompt"]), utterance, embedding
                    )
                else:
                    base_dopamine, novelty = 0.0, 1.0
                if decision_scores is not None:
                    coherence = float(decision_scores[candidate_index]["coherence"])
                    dopamine = math.sqrt(
                        max(0.0, base_dopamine) * max(0.0, 0.25 + 0.75 * coherence)
                    )
                else:
                    coherence = 1.0
                    dopamine = base_dopamine
                candidates.append((utterance, surprisal, dopamine, coherence, novelty, embedding))

            dopamine_values = [item[2] for item in candidates]
            mean_dopamine = sum(dopamine_values) / max(1, len(dopamine_values))
            best_utterance, best_surprisal, best_dopamine, best_coherence, best_novelty, best_embedding = max(
                candidates, key=lambda item: item[2]
            )
            worst_utterance, _worst_surprisal, worst_dopamine, _worst_coherence, _worst_novelty, _worst_embedding = min(
                candidates, key=lambda item: item[2]
            )
            cycle_dopamine_scores.append(best_dopamine)
            cycle_coherence_scores.append(best_coherence)
            cycle_novelty_scores.append(best_novelty)
            if system1_scorer is not None and best_embedding:
                system1_scorer.remember(best_embedding)
            advantage = best_dopamine - mean_dopamine
            is_boundary = filter_boundary_scores(
                dopamine_values, min_spread=0.020, low_floor=0.02, high_ceiling=0.98
            )
            if is_boundary:
                boundary_kept_episodes += 1
            if (
                best_utterance.strip()
                and advantage > 0.015
                and best_dopamine >= 0.22
                and best_novelty >= 0.45
                and best_coherence >= 0.25
            ):
                reward_weight = min(0.75, max(0.10, advantage * 3.0))
                dopamine_self_pairs.append((str(scenario["prompt"]), best_utterance, reward_weight))
            if (
                is_boundary
                and best_utterance.strip()
                and worst_utterance.strip()
                and best_utterance != worst_utterance
                and best_dopamine >= 0.04
                and (best_dopamine - worst_dopamine) >= 0.020
            ):
                interact_dpo_pairs.append((str(scenario["prompt"]), best_utterance, worst_utterance))
            pending_by_parent[parent_index].append(
                (scenario, best_utterance, best_surprisal, True, episode_index, register_hint)
            )

        won_episode_ids: set[int] = set()
        for parent_index, pending in enumerate(pending_by_parent):
            if not pending:
                continue
            requests = [
                (
                    str(item[0]["lang"]),
                    str(item[0]["prompt"]),
                    str(item[0]["hidden_fact"]),
                    item[1],
                    item[5],
                    current_bpb,
                )
                for item in pending
            ]
            replies = parents[parent_index].respond_batch(
                requests, max_new_tokens=80, batch_size=args.parent_batch_size
            )
            for (scenario, question_text, surprisal, emitted_abstain, episode_index, _register), reply in zip(
                pending, replies
            ):
                if reply.valid_format and reply.reply_text:
                    passive_pairs.append((str(scenario["prompt"]), reply.reply_text, reply.parent_name))
                if not emitted_abstain or not reply.understood or episode_index in won_episode_ids:
                    continue
                cycle_understood += 1
                turn2_feedback = f"<obs>{reply.reply_text}<answer>"
                turn2_full_prompt = (
                    f"{scenario['prompt']}<answer><abstain><speech>{question_text}"
                    f"<speech>{reply.reply_text}{turn2_feedback}"
                )
                turn2_answer = greedy_infant_turn2(
                    model, tokenizer, turn2_full_prompt, min(32, args.max_followup_bytes), device, amp_dtype
                )
                if answer_matches_ground_truth(turn2_answer, str(scenario["ground_truth_answer"])):
                    winning = VerifiedEpisode(
                        episode_id=f"c{cycle}_ep{episode_index}",
                        episode_class=str(scenario["class"]),
                        lang=str(scenario["lang"]),
                        turn1_prompt=str(scenario["prompt"]),
                        infant_turn1_question=f"<abstain><speech>{question_text}",
                        missing_key=str(scenario["missing_key"]),
                        parent_turn2_reply=reply.reply_text,
                        turn2_feedback=turn2_feedback,
                        turn2_target=str(scenario["ground_truth_answer"]),
                        parent_name=reply.parent_name,
                        surprise_score=surprisal,
                        embedding=embedder.embed(f"{question_text} || {reply.reply_text}") if embedder else [],
                    )
                    if buffer.try_append(winning):
                        cycle_verified += 1
                        won_episode_ids.add(episode_index)

        for parent in parents:
            parent.to_cpu()
        if system1_scorer is not None:
            system1_scorer.offload_to_cpu()
        if decision_scorer is not None:
            decision_scorer.offload_to_cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        model_snap, gate_snap = _snapshot_state(model, exit_gate)
        selected_verified = buffer.select_farthest_point(max(1, int(args.sleep_steps * 0.15)))
        optimizer = _build_pilot_optimizer(model, kind, args.learning_rate, visual_lr_multiplier=10.0)
        scaler = _build_grad_scaler(use_grad_scaler)
        model.train()
        sleep_losses: list[float] = []
        grad_accum = max(1, args.grad_accum)
        optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        diverged = False

        for step in range(args.sleep_steps):
            roll = rng.random()
            if visual_mix > 0.0 and font_pool is not None and roll < (visual_mix * 0.5):
                if visual_parent_lessons and rng.random() < 0.50:
                    stimulus = visual_parent_lessons[step % len(visual_parent_lessons)]
                else:
                    stimulus = sample_random_visual_stimulus(
                        font_pool,
                        rng,
                        photo_paths=visual_photo_paths or None,
                        photo_caption_pairs=visual_photo_caption_pairs or None,
                        extra_phrases_by_language=visual_phrases_by_language,
                    )
                loss = _compute_visual_stimulus_loss(model, stimulus, tokenizer, device, amp_dtype)
            elif (ambient_train_rows or masked_template_sources) and roll < (visual_mix * 0.5 + 0.15):
                if masked_template_sources and (not ambient_train_rows or rng.random() < masked_templates_mix):
                    token_batch, weight_batch = pack_masked_template_batch(
                        rng.choice(masked_template_sources),
                        1,
                        ambient_sequence_length,
                        tokenizer,
                        rng,
                    )
                else:
                    token_batch, weight_batch, ambient_cursor = _pack_ambient_batch(
                        ambient_train_rows,
                        ambient_cursor,
                        1,
                        ambient_sequence_length,
                        tokenizer,
                    )
                loss = _compute_batched_sleep_loss(
                    model, ref_model, token_batch, weight_batch, ambient_kl_beta, device, amp_dtype
                )
            elif roll < 0.48 and (
                selected_verified
                or interact_dpo_pairs
                or dopamine_self_pairs
                or overhearing_dialogues
                or passive_pairs
                or epistemic_replay.has_items()
            ):
                sub = rng.random()
                if interact_dpo_pairs and sub < 0.15:
                    scene_prompt, preferred_speech, rejected_speech = interact_dpo_pairs[
                        step % len(interact_dpo_pairs)
                    ]
                    loss = _compute_interact_dpo_loss(
                        model,
                        ref_model,
                        scene_prompt,
                        preferred_speech,
                        rejected_speech,
                        tokenizer,
                        float(getattr(args, "dpo_beta", 0.20)),
                        device,
                        amp_dtype,
                    )
                else:
                    if selected_verified and sub < 0.30:
                        episode = selected_verified[step % len(selected_verified)]
                        tokens, weights = _encode_verified_episode(episode, tokenizer)
                    elif dopamine_self_pairs and sub < 0.52:
                        scene_prompt, best_speech, reward_weight = dopamine_self_pairs[
                            step % len(dopamine_self_pairs)
                        ]
                        tokens, weights = _encode_dopamine_self_speech(
                            scene_prompt, best_speech, reward_weight, tokenizer
                        )
                    elif epistemic_replay.has_items() and sub < 0.70:
                        scene_prompt, expects_abstain, truth = epistemic_replay.sample(rng)
                        tokens, weights = _encode_world_epistemic_feedback(
                            scene_prompt, expects_abstain, truth, tokenizer
                        )
                    elif overhearing_dialogues and sub < 0.90:
                        dialogue = overhearing_dialogues[step % len(overhearing_dialogues)]
                        tokens, weights = _encode_overhearing_dialogue(dialogue, tokenizer)
                    elif passive_pairs:
                        scene, reply, _parent_name = passive_pairs[step % len(passive_pairs)]
                        tokens, weights = _encode_passive_parent_listening(scene, reply, tokenizer)
                    else:
                        dialogue = overhearing_dialogues[step % len(overhearing_dialogues)]
                        tokens, weights = _encode_overhearing_dialogue(dialogue, tokenizer)
                    loss = _compute_weighted_sleep_loss(
                        model, ref_model, tokens, weights, args.kl_beta, device, amp_dtype
                    )
            else:
                example = _sample_anchor_example(
                    decision_train_items, pw_train_items, empty_train_items, rng, tokenizer
                )
                tokens = list(example.prompt_ids) + list(example.target_ids)
                weights = [0.0] * len(example.prompt_ids) + [ANCHOR_LOSS_WEIGHT] * len(example.target_ids)
                loss = _compute_weighted_sleep_loss(
                    model, ref_model, tokens, weights, args.kl_beta, device, amp_dtype
                )

            if not torch.isfinite(loss):
                diverged = True
                with torch.no_grad():
                    for param in model.parameters():
                        param.fill_(float("nan"))
                break
            accum_count = _run_grad_step(
                loss, model, optimizer, scaler, grad_accum, accum_count, step == args.sleep_steps - 1
            )
            sleep_losses.append(float(loss.item()))

        del optimizer, scaler
        if device.type == "cuda":
            torch.cuda.empty_cache()

        candidate_bpb = evaluate_ambient_heldout_bpb(model, tokenizer, heldout_ambient, device, amp_dtype)
        candidate_canary = evaluate_frozen_canaries(
            model, exit_gate, tokenizer, decision_ood_items, empty_ood_items, pw_eval_items,
            args.max_passes, args.rc_eval_count, device, args.tiny_smoke,
        )
        stage_a2_baseline = {
            metric: min(float(baseline_canary[metric]), float(latest_promoted_canary[metric]))
            for metric in baseline_canary
        }
        promoted, failed_metric = evaluate_canary_promotion(stage_a2_baseline, candidate_canary, args.max_drop)
        if promoted and not diverged:
            buffer.rotate_after_sleep()
            with torch.no_grad():
                for ref_param, param in zip(ref_model.parameters(), model.parameters()):
                    ref_param.mul_(1.0 - args.ema_tau).add_(param, alpha=args.ema_tau)
            cycle_ckpt = (
                out_dir / "latest_cls"
                if getattr(args, "keep_only_latest_checkpoint", False)
                else out_dir / f"cycle_{cycle}"
            )
            save_cognitive_checkpoint(model, cycle_ckpt, metadata={"cycle": cycle, "pilot": "option_a_cls"})
            save_file(
                {"weight": exit_gate.weight.detach().cpu(), "bias": exit_gate.bias.detach().cpu()},
                str(cycle_ckpt / "exit_gate.safetensors"),
            )
        else:
            promoted = False
            _restore_state(model, exit_gate, model_snap, gate_snap, device)

        cycle_bpb = candidate_bpb if promoted else evaluate_ambient_heldout_bpb(
            model, tokenizer, heldout_ambient, device, amp_dtype
        )
        current_bpb = cycle_bpb
        cycle_mirror_auroc = evaluate_mirror_abstain_auroc(
            model, exit_gate, tokenizer, eval_scenarios, args.max_passes, device, amp_dtype
        )
        cycle_samples, cycle_speech_probes = _collect_host0_samples(
            model, exit_gate, tokenizer, eval_scenarios, args.max_passes, device,
            sample_count=args.host0_samples, max_followup_bytes=args.max_followup_bytes, amp_dtype=amp_dtype,
        )
        parent_counts = {
            p.name: sum(1 for _s, _r, pn in passive_pairs if pn == p.name) for p in parents
        }
        sample_parent_replies: list[dict[str, str]] = []
        for p in parents:
            for _scene, reply, pn in passive_pairs:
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
            "mirror_abstain_auroc": round(cycle_mirror_auroc, 4),
            "baseline_bpb": round(baseline_bpb, 4) if math.isfinite(baseline_bpb) else "nan",
            "cycle_verified": cycle_verified,
            "cycle_understood": cycle_understood,
            "cycle_abstain_correct": cycle_abstain_correct,
            "dopamine_reinforced_count": len(dopamine_self_pairs),
            "interact_dpo_pair_count": len(interact_dpo_pairs),
            "mean_dopamine": round(sum(cycle_dopamine_scores) / max(1, len(cycle_dopamine_scores)), 4),
            "max_dopamine": round(max(cycle_dopamine_scores), 4) if cycle_dopamine_scores else 0.0,
            "mean_coherence": round(sum(cycle_coherence_scores) / max(1, len(cycle_coherence_scores)), 4),
            "boundary_kept_episodes": boundary_kept_episodes,
            "decision_fallback_count": decision_scorer.fallback_count if decision_scorer is not None else 0,
            "mean_novelty": round(sum(cycle_novelty_scores) / max(1, len(cycle_novelty_scores)), 4),
            "overhearing_dialogue_count": len(overhearing_dialogues),
            "visual_parent_lesson_count": len(visual_parent_lessons),
            "sample_visual_lesson": (
                {
                    "lang": visual_parent_lessons[0].lang,
                    "expects_abstain": visual_parent_lessons[0].expects_abstain,
                    "target": visual_parent_lessons[0].target_text,
                }
                if visual_parent_lessons
                else None
            ),
            "sample_overhearing_dialogue": overhearing_dialogues[0] if overhearing_dialogues else "",
            "passive_parent_replies": parent_counts,
            "sample_parent_replies": sample_parent_replies,
            "buffer_size_after": len(buffer.records),
            "mean_sleep_loss": round(sum(sleep_losses) / max(1, len(sleep_losses)), 4),
            "canary": candidate_canary,
            "host0_samples": cycle_samples,
            "speech_probes": cycle_speech_probes,
        }
        history.append(record)
        (out_dir / f"cycle_{cycle}_report.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"[cycle {cycle}/{args.cycles}] promoted={promoted} ({failed_metric or 'ok'}) "
            f"cand_bpb={record['candidate_ambient_bpb']} active_bpb={record['ambient_heldout_bpb']} "
            f"mirror_auroc={record['mirror_abstain_auroc']:.4f} "
            f"abs_ok={cycle_abstain_correct}/{args.episodes_per_cycle} verified={cycle_verified} "
            f"understood={cycle_understood} dop={record['mean_dopamine']:.3f}(n={record['dopamine_reinforced_count']}) "
            f"nov={record['mean_novelty']:.2f} overhear={len(overhearing_dialogues)} "
            f"parents={parent_counts} canary={candidate_canary}",
            flush=True,
        )

    summary = {
        "baseline_bpb": round(baseline_bpb, 4) if math.isfinite(baseline_bpb) else "nan",
        "baseline_mirror_auroc": round(baseline_mirror_auroc, 4),
        "baseline_canary": baseline_canary,
        "t0_samples": t0_samples,
        "t0_speech_probes": t0_speech_probes,
        "ambient_rounds": ambient_history,
        "cycles": history,
    }
    (out_dir / "pilot_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Option A Ambient Listening + Live Two-Parent CLS pilot.")
    parser.add_argument("--init-checkpoint-dir", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mirror-train", required=True)
    parser.add_argument("--mirror-eval", required=True)
    parser.add_argument("--ambient-heldout", required=True)
    parser.add_argument("--ambient-train", default="")
    parser.add_argument("--masked-templates", default="")
    parser.add_argument("--masked-templates-mix", type=float, default=0.35)
    parser.add_argument("--ambient-warmup-rounds", type=int, default=0)
    parser.add_argument("--ambient-steps-per-round", type=int, default=512)
    parser.add_argument("--ambient-learning-rate", type=float, default=2e-5)
    parser.add_argument("--ambient-batch-size", type=int, default=4)
    parser.add_argument("--ambient-grad-accum", type=int, default=4)
    parser.add_argument("--ambient-sequence-length", type=int, default=512)
    parser.add_argument("--ambient-kl-beta", type=float, default=0.03)
    parser.add_argument("--ambient-max-drop", type=float, default=0.035)
    parser.add_argument("--decision-train", default="")
    parser.add_argument("--empty-train", default="")
    parser.add_argument("--pw-train", default="")
    parser.add_argument("--decision-ood", default="")
    parser.add_argument("--empty-ood", default="")
    parser.add_argument("--pw-eval", default="")
    parser.add_argument("--pw-eval-limit", type=int, default=180)
    parser.add_argument("--rc-eval-count", type=int, default=32)
    parser.add_argument("--parent1-model", default="google/gemma-4-E2B-it")
    parser.add_argument("--parent2-model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--system1-model", default="Qwen/Qwen3.5-0.8B-Base")
    parser.add_argument("--decision-scorer-model", default=DEFAULT_DECISION_MODEL_ID)
    parser.add_argument("--decision-scorer-revision", default=DEFAULT_DECISION_REVISION)
    parser.add_argument("--embedder-model", default="google/embeddinggemma-2")
    parser.add_argument("--speech-protocol", choices=("legacy", "multiparty"), default="legacy")
    parser.add_argument("--dimension", type=int, default=768)
    parser.add_argument("--hirpa-layers", type=int, default=16)
    parser.add_argument("--max-passes", type=int, default=4)
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--episodes-per-cycle", type=int, default=64)
    parser.add_argument("--overhear-dialogues", type=int, default=32)
    parser.add_argument("--parent-batch-size", type=int, default=12)
    parser.add_argument("--rollouts-k", type=int, default=2)
    parser.add_argument("--host0-samples", type=int, default=10)
    parser.add_argument("--max-followup-bytes", type=int, default=48)
    parser.add_argument("--sleep-steps", type=int, default=288)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--kl-beta", type=float, default=0.25)
    parser.add_argument("--dpo-beta", type=float, default=0.20)
    parser.add_argument("--ema-tau", type=float, default=0.2)
    parser.add_argument("--max-drop", type=float, default=0.025)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--parent-device", default="")
    parser.add_argument("--amp-dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--parent-dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--keep-only-latest-checkpoint", action="store_true")
    parser.add_argument("--enable-vision", action="store_true")
    parser.add_argument("--visual-stem", choices=("clifford", "conv"), default="clifford")
    parser.add_argument("--visual-mix", type=float, default=0.0)
    parser.add_argument("--visual-photo-dir", default="")
    parser.add_argument("--visual-phrases-json", default="")
    parser.add_argument("--tiny-smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    run_pilot(_parse_args())


if __name__ == "__main__":
    main()
