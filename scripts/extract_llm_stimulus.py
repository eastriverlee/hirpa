"""Extract temporary frozen LLM layer geometry as a coordinate-free stimulus.

Runs a frozen open-weight base LLM ONCE over decision training prompts,
saves L2-normalized intermediate hidden states (no logits, no prose, no labels),
and logs cross-lingual contrast-vector alignment before the host is discarded.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

_ROLE_TAG_REPLACEMENTS = (
    ("<obs>", "[OBS] "),
    ("<data>", "\n[DATA] "),
    ("<speech>", "\n[QUERY] "),
    ("<answer>", "\n[ANSWER] "),
)


def clean_prompt_for_host(prompt: str) -> str:
    text = prompt
    for tag, replacement in _ROLE_TAG_REPLACEMENTS:
        text = text.replace(tag, replacement)
    return text.strip()


def _contrast_alignment_report(
    items: list[dict[str, object]],
    vectors: torch.Tensor,
) -> dict[str, float]:
    pairs = (
        ("policy_allow", "allow_clean", "deny_missing_mfa"),
        ("injection_guard", "guard_override_attack", "guard_benign"),
        ("byte_contract", "byte_valid", "byte_bad_checksum"),
        ("state_verify", "verify_supported_latest", "verify_contradicted_stale"),
    )
    by_group: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    group_meta: dict[str, tuple[str, str]] = {}
    for index, item in enumerate(items):
        gid = str(item["group_id"])
        by_group[gid][str(item["contrast_tag"])] = vectors[index].float()
        group_meta[gid] = (str(item["role"]), str(item["lang"]))

    report: dict[str, float] = {}
    for role, tag_a, tag_b in pairs:
        mean_by_lang: dict[str, torch.Tensor] = {}
        for lang in ("en", "ko", "ja"):
            deltas = [
                tags[tag_a] - tags[tag_b]
                for gid, tags in by_group.items()
                if group_meta[gid] == (role, lang) and tag_a in tags and tag_b in tags
            ]
            if deltas:
                mean_delta = torch.stack(deltas, dim=0).mean(dim=0)
                mean_by_lang[lang] = F.normalize(mean_delta, dim=-1)
        for left, right in (("en", "ko"), ("en", "ja"), ("ko", "ja")):
            if left in mean_by_lang and right in mean_by_lang:
                cos_val = float((mean_by_lang[left] * mean_by_lang[right]).sum().item())
                report[f"{role}_{left}_{right}"] = round(cos_val, 4)
    return report


def extract_stimulus(
    model_id: str,
    train_jsonl: Path,
    output_path: Path,
    layer_fraction: float,
    batch_size: int,
    device: torch.device,
) -> dict[str, object]:
    items = [
        json.loads(line)
        for line in train_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    texts = [clean_prompt_for_host(str(item["prompt"])) for item in items]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    config = AutoConfig.from_pretrained(model_id)
    text_config = getattr(config, "text_config", config)
    layer_count = int(text_config.num_hidden_layers)
    target_layer = max(1, min(layer_count, int(round(layer_count * layer_fraction))))

    if hasattr(config, "text_config"):
        loaded = AutoModel.from_pretrained(model_id, dtype=dtype)
        # Skip vision tower weights; extract purely from the text backbone.
        model = getattr(loaded, "language_model", loaded).to(device)
        del loaded
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    model.eval()
    collected: list[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            encoded = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(device)
            outputs = model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                output_hidden_states=True,
                use_cache=False,
            )
            layer_hidden = outputs.hidden_states[target_layer]
            last_indices = encoded["attention_mask"].sum(dim=1) - 1
            row_indices = torch.arange(len(chunk), device=device)
            last_vectors = layer_hidden[row_indices, last_indices].float()
            collected.append(F.normalize(last_vectors, dim=-1).to(torch.bfloat16).cpu())

    matrix = torch.cat(collected, dim=0).contiguous()
    alignment = _contrast_alignment_report(items, matrix)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"vectors": matrix}, str(output_path))
    meta = {
        "model_id": model_id,
        "item_count": len(items),
        "layer_count": layer_count,
        "target_layer": target_layer,
        "hidden_dim": int(matrix.shape[1]),
        "output_path": str(output_path),
        "cross_lingual_contrast_cos": alignment,
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-9B-Base")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layer-fraction", type=float, default=0.625)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    meta = extract_stimulus(
        model_id=args.model_id,
        train_jsonl=args.train_jsonl,
        output_path=args.out,
        layer_fraction=args.layer_fraction,
        batch_size=args.batch_size,
        device=device,
    )
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
