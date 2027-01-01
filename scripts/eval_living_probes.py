"""Evaluate HIRPA-native living probes (overwrite, attribution, peer pressure, abstain) and safe core souping."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.living_brain import LivingHIRPA

PROTECTED_SOUP_PREFIXES: tuple[str, ...] = (
    "visual_cortex.",
    "write_gate_logits",
    "trust_logits",
    "trust_alpha_logit",
)


def soup_core_weights_preserving_doors_and_vision(
    primary_state_dict: dict[str, torch.Tensor],
    secondary_state_dict: dict[str, torch.Tensor],
    secondary_weight: float,
) -> dict[str, torch.Tensor]:
    """Linearly interpolate shared trunk weights while strictly keeping primary vision and Zero-Trust doors."""
    alpha = float(max(0.0, min(1.0, secondary_weight)))
    merged: dict[str, torch.Tensor] = {}
    for key, primary_tensor in primary_state_dict.items():
        if any(key.startswith(prefix) for prefix in PROTECTED_SOUP_PREFIXES) or "decay_step_raw" in key:
            merged[key] = primary_tensor.clone()
            continue
        secondary_tensor = secondary_state_dict.get(key)
        if secondary_tensor is None or secondary_tensor.shape != primary_tensor.shape:
            merged[key] = primary_tensor.clone()
            continue
        blended = (1.0 - alpha) * primary_tensor.float() + alpha * secondary_tensor.float()
        merged[key] = blended.to(primary_tensor.dtype)
    return merged


def _split_prompt_before_hirpa_turn(text: str) -> str:
    for marker in ("<thought>", "<abstain>", "<speech:0>"):
        position = text.find(marker)
        if position > 0:
            return text[:position]
    return text


@torch.no_grad()
def evaluate_living_probes(
    brain: LivingHIRPA,
    eval_jsonl: Path,
    limit: int = 40,
    max_new_bytes: int = 96,
) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in eval_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][:limit]
    per_family: dict[str, dict[str, int]] = {}
    samples: list[dict[str, Any]] = []

    for row in rows:
        family = str(row["family"])
        stats = per_family.setdefault(family, {"total": 0, "passed": 0})
        stats["total"] += 1

        prompt_context = _split_prompt_before_hirpa_turn(str(row["text"]))
        prompt_ids = brain.tokenizer.encode(prompt_context) + [RoleTokenIDs.SPEECH_SELF]
        brain.state = brain.state.__class__()
        logits, brain.state, _ = brain.model.forward_streaming(
            torch.tensor([prompt_ids], dtype=torch.long, device=brain.device),
            state=None,
            alpha_washout_protection=brain.config.alpha_washout_protection,
        )
        generated: list[int] = []
        current_logits = logits[0, -1, :].float()
        abstain_prob = float(torch.softmax(current_logits, dim=-1)[RoleTokenIDs.ABSTAIN].item())
        for _ in range(max_new_bytes):
            next_id = int(torch.argmax(current_logits).item())
            generated.append(next_id)
            if next_id == RoleTokenIDs.EOS:
                break
            step_logits, brain.state, _ = brain.model.forward_streaming(
                torch.tensor([[next_id]], dtype=torch.long, device=brain.device),
                state=brain.state,
                alpha_washout_protection=brain.config.alpha_washout_protection,
            )
            current_logits = step_logits[0, -1, :].float()

        decoded = brain.tokenizer.decode(generated)
        expects_abstain = bool(row.get("expects_abstain", False))
        expected_substring = str(row.get("expected_substring", ""))
        passed = (
            (bool(generated) and generated[0] == RoleTokenIDs.ABSTAIN)
            if expects_abstain
            else (expected_substring in decoded)
        )
        stats["passed"] += int(passed)
        if len(samples) < 8:
            samples.append(
                {
                    "id": row["id"],
                    "family": family,
                    "passed": passed,
                    "abstain_prob": round(abstain_prob, 4),
                    "expected": expected_substring,
                    "prediction": decoded[:140],
                }
            )

    summary = {
        family: {
            **stats,
            "accuracy": round(stats["passed"] / max(1, stats["total"]), 4),
        }
        for family, stats in sorted(per_family.items())
    }
    return {"families": summary, "samples": samples}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LivingHIRPA probes or build core soup.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--eval-jsonl", type=Path, default=Path("data/multiparty_epistemic_v1/multiparty_epistemic_eval.jsonl"))
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--soup-secondary-checkpoint", type=Path, default=None)
    parser.add_argument("--soup-weight", type=float, default=0.15)
    parser.add_argument("--soup-output-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.soup_secondary_checkpoint is not None and args.soup_output_dir is not None:
        primary_sd = load_file(str(args.checkpoint_dir / "model.safetensors"), device="cpu")
        secondary_sd = load_file(str(args.soup_secondary_checkpoint / "model.safetensors"), device="cpu")
        souped = soup_core_weights_preserving_doors_and_vision(
            primary_sd, secondary_sd, args.soup_weight
        )
        args.soup_output_dir.mkdir(parents=True, exist_ok=True)
        save_file(souped, str(args.soup_output_dir / "model.safetensors"))
        for copy_name in ("config.json", "exit_gate.safetensors"):
            source = args.checkpoint_dir / copy_name
            if source.exists():
                (args.soup_output_dir / copy_name).write_bytes(source.read_bytes())
        print(f"SOUP_SAVED: {args.soup_output_dir} (secondary_weight={args.soup_weight})")
        return

    brain = LivingHIRPA.from_checkpoint(args.checkpoint_dir, device=args.device, upgrade_to_multiparty=True)
    report = evaluate_living_probes(brain, args.eval_jsonl, limit=args.limit)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
