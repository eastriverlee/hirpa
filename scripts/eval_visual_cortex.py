"""Held-out evaluation suite for HIRPA's built-in VisualCortexStem."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from scripts.run_25m_pure_pilot import _build_scaled_arm
from src.torch_hirpa.cognitive_core.elastic_loop import detect_elastic_loop
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.speech_protocol import detect_speech_protocol
from src.torch_hirpa.cognitive_core.vision import detect_visual_stem_kind
from src.torch_hirpa.cognitive_core.visual_stimuli import (
    FontPool,
    VisualStimulus,
    sample_multifont_text_stimulus,
    sample_shape_scene_stimulus,
)

HELDOUT_KO_VISUAL_PHRASES: tuple[str, ...] = (
    "초록 사다리",
    "하얀 접시",
    "차가운 물",
    "오래된 시계",
    "좁은 골목",
    "젖은 우비",
    "왼쪽 책장",
    "붉은 벽돌",
    "검은 고양이",
    "작은 나침반",
    "구름 낀 오후",
    "빈 유리병",
)

HELDOUT_EN_VISUAL_PHRASES: tuple[str, ...] = (
    "silver bridge",
    "quiet harbor",
    "white ceramic",
    "wooden ladder",
    "cold water",
    "old compass",
    "narrow alley",
    "empty bottle",
    "left shelf",
    "red brick",
    "cloudy afternoon",
    "iron lantern",
)


def compute_binary_auroc(scores: list[float], labels: list[int]) -> float:
    positives = [score for score, label in zip(scores, labels) if label == 1]
    negatives = [score for score, label in zip(scores, labels) if label == 0]
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / float(len(positives) * len(negatives))


def compute_character_f1(prediction: str, reference: str) -> float:
    predicted_clean = " ".join(prediction.strip().lower().split())
    reference_clean = " ".join(reference.strip().lower().split())
    if not predicted_clean or not reference_clean:
        return 0.0
    predicted_counts: dict[str, int] = {}
    for character in predicted_clean:
        predicted_counts[character] = predicted_counts.get(character, 0) + 1
    reference_counts: dict[str, int] = {}
    for character in reference_clean:
        reference_counts[character] = reference_counts.get(character, 0) + 1
    overlap = sum(
        min(count, reference_counts.get(character, 0))
        for character, count in predicted_counts.items()
    )
    if overlap == 0:
        return 0.0
    precision = overlap / float(len(predicted_clean))
    recall = overlap / float(len(reference_clean))
    return 2.0 * precision * recall / (precision + recall)


def _normalize_text(text: str) -> str:
    cleaned = (
        text.replace("<EOS>", "")
        .replace("<answer>", "")
        .replace("<abstain>", "")
        .replace("<speech>", "")
    )
    return " ".join(cleaned.strip().lower().split())


def _resolve_eval_amp_dtype(device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    major, _minor = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


@torch.no_grad()
def _score_visual_stimulus(
    model: nn.Module,
    stimulus: VisualStimulus,
    tokenizer: ProtectedByteSubwordTokenizer,
    device: torch.device,
    blind_image: bool = False,
) -> tuple[float, int, float]:
    prefix_ids = torch.tensor([tokenizer.encode(stimulus.prompt_prefix)], dtype=torch.long, device=device)
    target_tokens = (
        [RoleTokenIDs.ABSTAIN]
        if stimulus.expects_abstain
        else tokenizer.encode(stimulus.target_text) + [RoleTokenIDs.EOS]
    )
    suffix_prompt = tokenizer.encode(stimulus.prompt_suffix)
    suffix_full = suffix_prompt + target_tokens
    suffix_in = torch.tensor([suffix_full[:-1]], dtype=torch.long, device=device)
    target_tensor = torch.tensor([target_tokens], dtype=torch.long, device=device)
    image_tensor = (
        torch.zeros_like(stimulus.image_tensor) if blind_image else stimulus.image_tensor
    )
    image_batch = image_tensor.unsqueeze(0).to(device)
    amp_dtype = _resolve_eval_amp_dtype(device)

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        logits = model.forward_multimodal(prefix_ids, image_batch, suffix_in).float()
    first_answer_logits = logits[0, -len(target_tokens), :]
    abstain_probability = float(F.softmax(first_answer_logits, dim=-1)[RoleTokenIDs.ABSTAIN].item())

    answer_logits = logits[:, -len(target_tokens) :, :]
    total_nats = float(
        F.cross_entropy(
            answer_logits.reshape(-1, answer_logits.size(-1)),
            target_tensor.reshape(-1),
            reduction="sum",
        ).item()
    )
    return total_nats, len(target_tokens), abstain_probability


@torch.no_grad()
def _greedy_decode_visual(
    model: nn.Module,
    stimulus: VisualStimulus,
    tokenizer: ProtectedByteSubwordTokenizer,
    device: torch.device,
    max_bytes: int = 32,
) -> tuple[bool, str]:
    prefix_ids = torch.tensor([tokenizer.encode(stimulus.prompt_prefix)], dtype=torch.long, device=device)
    suffix_tokens = list(tokenizer.encode(stimulus.prompt_suffix))
    image_batch = stimulus.image_tensor.unsqueeze(0).to(device)

    amp_dtype = _resolve_eval_amp_dtype(device)
    generated: list[int] = []
    for step in range(max_bytes):
        suffix_tensor = torch.tensor([suffix_tokens + generated], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model.forward_multimodal(prefix_ids, image_batch, suffix_tensor)[0, -1].float()
        next_token = int(logits.argmax().item())
        if step == 0 and next_token == RoleTokenIDs.ABSTAIN:
            return True, "<abstain>"
        if next_token == RoleTokenIDs.EOS:
            break
        generated.append(next_token)
    return False, tokenizer.decode(generated)


def evaluate_visual_cortex(
    model: nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    device: torch.device,
    text_sample_count: int = 24,
    shape_sample_count: int = 24,
    seed: int = 2026,
    max_decode_bytes: int = 16,
    decode_limit: int = 12,
) -> dict[str, Any]:
    model.eval()
    rng = random.Random(seed)
    font_pool = FontPool()

    text_stimuli: list[VisualStimulus] = []
    for index in range(text_sample_count):
        lang = "ko" if (index % 2 == 0) else "en"
        occlude = index >= (text_sample_count // 2)
        phrases = list(HELDOUT_KO_VISUAL_PHRASES if lang == "ko" else HELDOUT_EN_VISUAL_PHRASES)
        text_stimuli.append(
            sample_multifont_text_stimulus(
                font_pool, rng, lang=lang, occlude=occlude, extra_phrases=phrases
            )
        )

    shape_stimuli: list[VisualStimulus] = []
    for index in range(shape_sample_count):
        lang = "ko" if (index % 2 == 0) else "en"
        occlude = index >= (shape_sample_count // 2)
        shape_stimuli.append(sample_shape_scene_stimulus(rng, lang=lang, occlude=occlude))

    all_stimuli = text_stimuli + shape_stimuli
    sighted_nats = 0.0
    blind_nats = 0.0
    total_tokens = 0
    text_sighted_nats = 0.0
    text_tokens = 0
    shape_sighted_nats = 0.0
    shape_tokens = 0

    abstain_scores: list[float] = []
    abstain_labels: list[int] = []
    abstain_correct = 0

    visible_text_exact = 0
    visible_text_f1_sum = 0.0
    visible_text_count = 0
    visible_shape_exact = 0
    visible_shape_count = 0
    sample_predictions: list[dict[str, Any]] = []

    for index, stimulus in enumerate(all_stimuli):
        nats, token_count, abstain_probability = _score_visual_stimulus(
            model, stimulus, tokenizer, device, blind_image=False
        )
        blind_item_nats, _, _ = _score_visual_stimulus(
            model, stimulus, tokenizer, device, blind_image=True
        )
        sighted_nats += nats
        blind_nats += blind_item_nats
        total_tokens += token_count
        if stimulus.kind == "visual_text_read":
            text_sighted_nats += nats
            text_tokens += token_count
        else:
            shape_sighted_nats += nats
            shape_tokens += token_count

        abstain_scores.append(abstain_probability)
        abstain_labels.append(1 if stimulus.expects_abstain else 0)

        predicted_abstain = abstain_probability >= 0.5
        if predicted_abstain == stimulus.expects_abstain:
            abstain_correct += 1

        if len(sample_predictions) < decode_limit:
            decoded_abstain, decoded_text = _greedy_decode_visual(
                model, stimulus, tokenizer, device, max_bytes=max_decode_bytes
            )
            if not stimulus.expects_abstain:
                normalized_prediction = _normalize_text(decoded_text)
                normalized_target = _normalize_text(stimulus.target_text)
                exact = normalized_prediction == normalized_target
                if stimulus.kind == "visual_text_read":
                    visible_text_count += 1
                    visible_text_exact += int(exact)
                    visible_text_f1_sum += compute_character_f1(normalized_prediction, normalized_target)
                else:
                    visible_shape_count += 1
                    visible_shape_exact += int(exact)
            sample_predictions.append(
                {
                    "kind": stimulus.kind,
                    "lang": stimulus.lang,
                    "expects_abstain": stimulus.expects_abstain,
                    "target": "<abstain>" if stimulus.expects_abstain else stimulus.target_text,
                    "prediction": decoded_text,
                    "decoded_abstain": decoded_abstain,
                    "abstain_probability": round(abstain_probability, 4),
                }
            )

    ln2 = math.log(2.0)
    sighted_bpb = sighted_nats / max(1, total_tokens) / ln2
    blind_bpb = blind_nats / max(1, total_tokens) / ln2
    return {
        "total_stimuli": len(all_stimuli),
        "sighted_bpb": round(sighted_bpb, 4),
        "blind_bpb": round(blind_bpb, 4),
        "blind_vs_sighted_bpb_gain": round(blind_bpb - sighted_bpb, 4),
        "unseen_text_bpb": round(text_sighted_nats / max(1, text_tokens) / ln2, 4),
        "shape_scene_bpb": round(shape_sighted_nats / max(1, shape_tokens) / ln2, 4),
        "unseen_text_exact_accuracy": round(visible_text_exact / max(1, visible_text_count), 4),
        "unseen_text_character_f1": round(visible_text_f1_sum / max(1, visible_text_count), 4),
        "shape_scene_exact_accuracy": round(visible_shape_exact / max(1, visible_shape_count), 4),
        "occlusion_abstain_auroc": round(compute_binary_auroc(abstain_scores, abstain_labels), 4),
        "occlusion_abstain_accuracy": round(abstain_correct / max(1, len(all_stimuli)), 4),
        "samples": sample_predictions,
    }


def load_visual_checkpoint(
    checkpoint_directory: Path,
    device: torch.device,
    fallback_dimension: int = 768,
    fallback_layers: int = 16,
) -> tuple[nn.Module, ProtectedByteSubwordTokenizer]:
    config_path = checkpoint_directory / "config.json"
    dimension = fallback_dimension
    layers = fallback_layers
    if config_path.exists():
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        config = payload.get("config", {})
        dimension = int(config.get("model_dimension", dimension))
        layers = int(config.get("physical_layer_count", layers))

    state_dict = load_file(str(checkpoint_directory / "model.safetensors"), device=str(device))
    speech_protocol = detect_speech_protocol(state_dict)
    tokenizer = ProtectedByteSubwordTokenizer(
        enable_multi_party_speech=(speech_protocol == "multiparty")
    )
    model, _kind = _build_scaled_arm("slot_delta_3to1", tokenizer.vocab_size, dimension, layers, device)
    stem_kind = detect_visual_stem_kind(state_dict)
    if stem_kind is None:
        raise RuntimeError(f"Checkpoint {checkpoint_directory} has no visual_cortex.* weights.")
    model.attach_visual_cortex(stem_kind=stem_kind)
    if detect_elastic_loop(state_dict):
        model.attach_elastic_loop()
    model.load_state_dict(state_dict, strict=True)
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HIRPA's built-in VisualCortexStem.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--text-samples", type=int, default=24)
    parser.add_argument("--shape-samples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-decode-bytes", type=int, default=16)
    parser.add_argument("--decode-limit", type=int, default=12)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    model, tokenizer = load_visual_checkpoint(args.checkpoint_dir, device)
    report = evaluate_visual_cortex(
        model,
        tokenizer,
        device,
        text_sample_count=args.text_samples,
        shape_sample_count=args.shape_samples,
        seed=args.seed,
        max_decode_bytes=args.max_decode_bytes,
        decode_limit=args.decode_limit,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
