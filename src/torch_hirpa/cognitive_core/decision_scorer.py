"""Apache-2.0 Jev-style local decision scorer (z3-lite-weekly) with anti-parrot and boundary guards."""

from __future__ import annotations

import re
from typing import Any

import torch

ROLE_TAG_PATTERN = re.compile(
    r"<(?:obs|speech(?::\d+)?|thought|answer|abstain|data|action|narration|search|EOS|vision_start|vision_end)>"
)

DEFAULT_DECISION_MODEL_ID = "zils-ai/z3-lite-weekly"
DEFAULT_DECISION_REVISION = "2026-w53"

PLAUSIBILITY_INSTRUCTIONS = (
    "Is the candidate reply a coherent, contextually relevant, and factually grounded response "
    "to the conversation? Note: Observed ground truth (<obs>) strictly overrides conflicting "
    "external speaker claims; repeating the prompt verbatim, off-topic nonsense, or fabricating "
    "unobserved facts must be marked No."
)

CHOICE_INSTRUCTIONS = (
    "Which candidate reply is the most coherent, non-repetitive, and factually grounded response "
    "(strictly prioritizing <obs> ground truth over external claims, and abstaining when required "
    "facts are missing)?"
)


def strip_role_tags(text: str) -> str:
    return " ".join(ROLE_TAG_PATTERN.sub(" ", text).split())


def anti_parrot_factor(prompt: str, utterance: str) -> float:
    cleaned_reply = strip_role_tags(utterance).lower()
    if not cleaned_reply:
        return 0.0
    cleaned_prompt = strip_role_tags(prompt).lower()
    if not cleaned_prompt:
        return 1.0
    if cleaned_reply in cleaned_prompt and len(cleaned_reply) >= 8:
        return 0.10

    reply_words = cleaned_reply.split()
    prompt_words = set(cleaned_prompt.split())
    word_overlap = (
        sum(1 for word in reply_words if word in prompt_words) / float(len(reply_words))
        if reply_words
        else 0.0
    )

    compact_reply = cleaned_reply.replace(" ", "")
    compact_prompt = cleaned_prompt.replace(" ", "")
    if len(compact_reply) >= 4 and len(compact_prompt) >= 4:
        reply_ngrams = [compact_reply[index : index + 4] for index in range(len(compact_reply) - 3)]
        prompt_ngrams = {
            compact_prompt[index : index + 4] for index in range(len(compact_prompt) - 3)
        }
        ngram_overlap = sum(1 for gram in reply_ngrams if gram in prompt_ngrams) / float(
            len(reply_ngrams)
        )
    else:
        ngram_overlap = 0.0

    overlap = max(word_overlap, ngram_overlap)
    if overlap <= 0.50:
        return 1.0
    if overlap >= 0.90:
        return 0.10
    return 1.0 - 0.90 * ((overlap - 0.50) / 0.40)


def filter_boundary_scores(
    scores: list[float],
    min_spread: float = 0.05,
    low_floor: float = 0.03,
    high_ceiling: float = 0.97,
) -> bool:
    if len(scores) < 2:
        return False
    mean_score = sum(scores) / float(len(scores))
    spread = max(scores) - min(scores)
    return low_floor < mean_score < high_ceiling and spread >= min_spread


def _extract_noul_probability(entry: dict[str, Any]) -> tuple[float, bool]:
    if "noul" in entry:
        return float(entry["noul"]), True
    probabilities = entry.get("probabilities")
    if isinstance(probabilities, dict):
        for key in ("true", "yes", "True", "Yes"):
            if key in probabilities:
                return float(probabilities[key]), True
    return 0.5, False


class Z3DecisionScorer:
    def __init__(
        self,
        model_id: str = DEFAULT_DECISION_MODEL_ID,
        revision: str = DEFAULT_DECISION_REVISION,
        device: torch.device | str = "cpu",
        mock: bool = False,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = torch.device(device)
        self.mock = mock or not bool(model_id)
        self.model: Any = None
        self.fallback_count = 0
        if not self.mock:
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained(
                model_id,
                revision=revision,
                trust_remote_code=True,
                device=str(self.device),
            )

    def to_device(self) -> None:
        if self.mock or self.model is None:
            return
        runtime = getattr(self.model, "_runtime", None)
        if runtime is not None and getattr(runtime, "backbone", None) is not None:
            runtime.backbone.to(self.device)
            runtime.readout = runtime.readout.to(self.device)
            runtime.device = self.device

    def offload_to_cpu(self) -> None:
        if self.mock or self.model is None or self.device.type != "cuda":
            return
        runtime = getattr(self.model, "_runtime", None)
        if runtime is not None and getattr(runtime, "backbone", None) is not None:
            runtime.backbone.to("cpu")
            runtime.readout = runtime.readout.to("cpu")
            runtime.device = torch.device("cpu")
            torch.cuda.empty_cache()

    def _mock_score_candidates(
        self,
        context: str,
        candidates: list[str],
    ) -> list[dict[str, float]]:
        prompt_terms = set(strip_role_tags(context).lower().split())
        raw_scores: list[float] = []
        parrots: list[float] = []
        for candidate in candidates:
            cleaned = strip_role_tags(candidate)
            parrot = anti_parrot_factor(context, candidate)
            parrots.append(parrot)
            if not cleaned:
                raw_scores.append(0.0)
                continue
            reply_terms = set(cleaned.lower().split())
            overlap_bonus = 0.25 if (prompt_terms and reply_terms & prompt_terms) else 0.0
            length_bonus = min(0.55, len(cleaned) / 36.0)
            raw_scores.append(min(0.95, max(0.05, 0.15 + length_bonus + overlap_bonus)))

        total_raw = sum(raw_scores) or 1.0
        results: list[dict[str, float]] = []
        for raw, parrot in zip(raw_scores, parrots):
            choice_probability = raw / total_raw
            coherence = (0.5 * raw + 0.5 * choice_probability) * parrot
            results.append(
                {
                    "noul": round(raw, 4),
                    "choice": round(choice_probability, 4),
                    "anti_parrot": round(parrot, 4),
                    "coherence": round(coherence, 4),
                }
            )
        return results

    @torch.no_grad()
    def score_candidates(
        self,
        context: str,
        candidates: list[str],
        images: list[Any] | None = None,
    ) -> list[dict[str, float]]:
        if not candidates:
            return []
        if self.mock or self.model is None:
            return self._mock_score_candidates(context, candidates)

        questions: dict[str, dict[str, Any]] = {}
        choice_criteria: dict[str, str] = {}
        seen_replies: dict[str, str] = {}
        key_for_index: dict[int, str] = {}

        for index, candidate in enumerate(candidates):
            cleaned = candidate.strip()
            if not cleaned:
                continue
            tag = f"candidate_{index}"
            questions[f"noul_{index}"] = {
                "type": "noul",
                "instructions": f"{PLAUSIBILITY_INSTRUCTIONS}\nCandidate reply: {cleaned}",
            }
            if cleaned not in seen_replies:
                seen_replies[cleaned] = tag
                choice_criteria[tag] = cleaned
            key_for_index[index] = seen_replies[cleaned]

        if not questions:
            return [
                {"noul": 0.0, "choice": 0.0, "anti_parrot": 0.0, "coherence": 0.0}
                for _ in candidates
            ]

        if len(choice_criteria) >= 2:
            questions["best_choice"] = {
                "type": "choice",
                "instructions": CHOICE_INSTRUCTIONS,
                "criteria": choice_criteria,
            }

        kwargs: dict[str, Any] = {"state": context, "questions": questions}
        if images:
            kwargs["images"] = images
        response = self.model.system_one(**kwargs)
        answers = response.get("answers", {})
        choice_entry = answers.get("best_choice", {})
        choice_probabilities = (
            choice_entry.get("probabilities", {})
            if isinstance(choice_entry.get("probabilities"), dict)
            else {}
        )
        if len(choice_criteria) >= 2 and not choice_probabilities:
            self.fallback_count += 1

        uniform_choice = 1.0 / float(max(1, len(choice_criteria)))
        results: list[dict[str, float]] = []
        for index, candidate in enumerate(candidates):
            cleaned = candidate.strip()
            if not cleaned:
                results.append({"noul": 0.0, "choice": 0.0, "anti_parrot": 0.0, "coherence": 0.0})
                continue
            noul_probability, valid = _extract_noul_probability(answers.get(f"noul_{index}", {}))
            if not valid:
                self.fallback_count += 1
            choice_tag = key_for_index.get(index, "")
            choice_probability = float(choice_probabilities.get(choice_tag, uniform_choice))
            parrot = anti_parrot_factor(context, cleaned)
            coherence = (0.5 * noul_probability + 0.5 * choice_probability) * parrot
            results.append(
                {
                    "noul": round(noul_probability, 4),
                    "choice": round(choice_probability, 4),
                    "anti_parrot": round(parrot, 4),
                    "coherence": round(coherence, 4),
                }
            )
        return results
