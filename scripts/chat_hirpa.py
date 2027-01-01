"""Interactive local O(1)-streaming LivingHIRPA chat, vision, and sleep CLI."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from src.torch_hirpa.cognitive_core.living_brain import LivingBrainConfig, LivingHIRPA
from src.torch_hirpa.cognitive_core.visual_stimuli import pil_to_rgba_tensor


def _load_brain(args: argparse.Namespace) -> LivingHIRPA:
    device = torch.device(args.device)
    if args.snapshot_dir and (Path(args.snapshot_dir) / "manifest.json").exists():
        return LivingHIRPA.load(Path(args.snapshot_dir), device=device)
    if not args.checkpoint_dir:
        raise SystemExit("Provide either --snapshot-dir (existing brain.hirpa) or --checkpoint-dir.")
    config = LivingBrainConfig(
        speech_consolidation_mode=args.fork1_mode,
        persist_attention_kv=(args.fork3_mode == "3a"),
    )
    return LivingHIRPA.from_checkpoint(
        Path(args.checkpoint_dir),
        device=device,
        axioms_jsonl=Path(args.axioms_jsonl) if args.axioms_jsonl else None,
        config=config,
        upgrade_to_multiparty=args.upgrade_multiparty,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive LivingHIRPA runtime CLI.")
    parser.add_argument("--snapshot-dir", default="")
    parser.add_argument("--checkpoint-dir", default="")
    parser.add_argument("--axioms-jsonl", default="data/axioms/core_axioms_v1.jsonl")
    parser.add_argument("--upgrade-multiparty", action="store_true")
    parser.add_argument("--fork1-mode", choices=("attribution", "empty_shelf"), default="attribution")
    parser.add_argument("--fork3-mode", choices=("3a", "3b"), default="3a")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-bytes", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    brain = _load_brain(args)
    speaker_id = 1
    print(
        f"LivingHIRPA ready | protocol={'multiparty' if brain.tokenizer.enable_multi_party_speech else 'legacy'} "
        f"| bytes_lived={brain.state.bytes_lived} | sleep_cycles={brain.sleep_cycles} "
        f"| axioms={len(brain.axioms.probes)}",
        flush=True,
    )
    print("Commands: /obs <text> | /image <path> [question] | /speaker <1..15> | /sleep [nap|deep] | /save <dir> | /stats | /quit")

    while True:
        try:
            raw = input(f"[speaker:{speaker_id}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not raw:
            continue
        if raw == "/quit":
            break
        if raw == "/stats":
            print(
                f"bytes_lived={brain.state.bytes_lived} sleep_cycles={brain.sleep_cycles} "
                f"fresh={len(brain.episodic.fresh)} rehearsal={len(brain.episodic.rehearsal)}"
            )
            continue
        if raw.startswith("/speaker "):
            speaker_id = max(1, min(15, int(raw.split()[1])))
            print(f"Switched external speaker to <speech:{speaker_id}>")
            continue
        if raw.startswith("/save "):
            destination = Path(raw.split(maxsplit=1)[1].strip())
            brain.save(destination)
            print(f"Saved fixed-size brain snapshot to {destination}")
            continue
        if raw.startswith("/sleep"):
            parts = raw.split()
            budget = parts[1] if len(parts) > 1 else "nap"
            report = brain.sleep(budget=budget)
            print(f"SleepReport: {report}")
            continue
        if raw.startswith("/obs "):
            reaction = brain.react(
                raw[5:].strip(),
                channel="obs",
                max_new_bytes=args.max_bytes,
                temperature=args.temperature,
            )
        elif raw.startswith("/image "):
            parts = raw[7:].strip().split(maxsplit=1)
            image_tensor = pil_to_rgba_tensor(Image.open(parts[0]).convert("RGB"))
            question = parts[1] if len(parts) > 1 else "What do you see?"
            reaction = brain.react(
                question,
                image=image_tensor,
                speaker_id=speaker_id,
                max_new_bytes=args.max_bytes,
                temperature=args.temperature,
            )
        else:
            reaction = brain.react(
                raw,
                speaker_id=speaker_id,
                max_new_bytes=args.max_bytes,
                temperature=args.temperature,
            )
        print(
            f"[HIRPA p_abstain={reaction.abstain_probability:.3f} "
            f"surprise={reaction.telemetry.mean_surprise:.2f} "
            f"res={reaction.telemetry.deep_resonance:.2f}] {reaction.text}"
        )


if __name__ == "__main__":
    main()
