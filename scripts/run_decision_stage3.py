"""Stage 3 pure-Mojo Jev-style decision training with contrast-group batches.

Loads a Stage 2 checkpoint and mixes:
  - 50% pure-Mojo decision contrast groups (75% direct System 1, 25% `<thought>` System 2)
  - 40% Stage 1 Relational Carving replay (protects `<abstain>` and raw-byte gates)
  - 10% pure-Mojo multilingual script corpus (retains en/ko/ja byte literacy)

Evaluates System 1, confidence-gated System 2 escalation, all 10 `/goal` RC
gates, and zero-shot transfer onto the eval-only SWE-Decision subset.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file

from scripts.eval_decision_suite import evaluate_model_on_suite, load_decision_jsonl
from scripts.run_25m_pure_pilot import (
    _build_scaled_arm,
    _load_split_jsonl,
    _sample_balanced_by_lang,
    _train_accum_step,
)
from scripts.run_fortress_showdown import _build_optimizer, _learning_rate_for_step
from scripts.run_loop_pilot import _eval_rc_gates
from src.torch_hirpa.cognitive_core.checkpoint import save_cognitive_checkpoint
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
)
from src.torch_hirpa.cognitive_core.thought_tasks import (
    TokenizedTaskExample,
    sample_rc_thought_train_example,
)


def _load_decision_groups(
    path: Path,
) -> tuple[list[list[dict[str, object]]], dict[str, list[list[dict[str, object]]]]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for item in load_decision_jsonl(path):
        grouped[str(item["group_id"])].append(item)
    all_groups = list(grouped.values())
    by_role: dict[str, list[list[dict[str, object]]]] = defaultdict(list)
    for group in all_groups:
        by_role[str(group[0]["role"])].append(group)
    return all_groups, by_role


def _decision_item_to_example(
    item: dict[str, object],
    tokenizer: ProtectedByteSubwordTokenizer,
    use_thought: bool,
) -> TokenizedTaskExample:
    raw_prompt = str(item["prompt"])
    label = str(item["label"])
    thought = str(item.get("thought", ""))
    if use_thought and thought and raw_prompt.endswith("<answer>"):
        prompt_text = raw_prompt[: -len("<answer>")] + "<thought>"
        target_text = f"{thought}<answer>{label}<EOS>"
    else:
        prompt_text = raw_prompt
        target_text = f"{label}<EOS>"
    prompt_ids = tuple(tokenizer.encode(prompt_text))
    target_ids = tuple(tokenizer.encode(target_text))
    return TokenizedTaskExample(
        str(item["id"]),
        prompt_ids,
        target_ids,
        target_ids,
        uses_thought=use_thought,
    )


def _sample_decision_batch(
    by_role: dict[str, list[list[dict[str, object]]]],
    roles: list[str],
    target_count: int,
    thought_mix: float,
    tokenizer: ProtectedByteSubwordTokenizer,
    rng: random.Random,
) -> list[TokenizedTaskExample]:
    batch: list[TokenizedTaskExample] = []
    while len(batch) < target_count:
        role = rng.choice(roles)
        group = rng.choice(by_role[role])
        # Keep every sibling of a contrast group in the same step to defeat class priors.
        for item in group:
            use_thought = rng.random() < thought_mix
            batch.append(_decision_item_to_example(item, tokenizer, use_thought))
            if len(batch) >= target_count:
                break
    return batch


def run_stage3(
    arm_name: str,
    init_checkpoint_dir: str,
    decision_train_path: Path,
    decision_ood_path: Path,
    mojo_train_path: Path,
    swe_eval_path: Path,
    dimension: int,
    hirpa_layers: int,
    steps: int,
    batch_size: int,
    micro_batch_size: int,
    learning_rate: float,
    decision_fraction: float,
    replay_fraction: float,
    thought_mix: float,
    escalate_threshold: float,
    eval_count: int,
    seed: int,
    checkpoint_dir: str,
    device: torch.device,
) -> dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    use_bf16 = device.type == "cuda"
    tokenizer = ProtectedByteSubwordTokenizer()

    model, kind = _build_scaled_arm(arm_name, tokenizer.vocab_size, dimension, hirpa_layers, device)
    state_path = Path(init_checkpoint_dir) / "model.safetensors"
    model.load_state_dict(load_file(str(state_path), device=str(device)), strict=True)
    optimizer, rate_multipliers = _build_optimizer(model, kind, learning_rate)

    _all_groups, train_by_role = _load_decision_groups(decision_train_path)
    roles = sorted(train_by_role.keys())
    mojo_rows = _load_split_jsonl(mojo_train_path, tokenizer) if mojo_train_path.exists() else []
    mojo_by_lang: dict[str, list[TokenizedTaskExample]] = defaultdict(list)
    for lang, _axis, example in mojo_rows:
        mojo_by_lang[lang].append(example)
    mojo_langs = sorted(mojo_by_lang.keys())

    decision_count = max(4, int(round(batch_size * decision_fraction)))
    replay_count = max(2, int(round(batch_size * replay_fraction)))
    mojo_count = max(0, batch_size - decision_count - replay_count) if mojo_langs else 0
    if mojo_count == 0:
        replay_count = batch_size - decision_count

    min_length = 256 if use_bf16 else 0
    ood_items = load_decision_jsonl(decision_ood_path)
    ood_by_role: dict[str, list[dict[str, object]]] = defaultdict(list)
    for item in ood_items:
        ood_by_role[str(item["role"])].append(item)
    quick_ood_items: list[dict[str, object]] = []
    for role in sorted(ood_by_role.keys()):
        seen_groups: set[str] = set()
        for item in ood_by_role[role]:
            gid = str(item["group_id"])
            if gid not in seen_groups and len(seen_groups) >= 4:
                continue
            seen_groups.add(gid)
            quick_ood_items.append(item)
    start_time = time.monotonic()

    for step_index in range(steps):
        base_rate = _learning_rate_for_step(step_index, steps, learning_rate, "cosine")
        for group, multiplier in zip(optimizer.param_groups, rate_multipliers):
            group["lr"] = base_rate * multiplier

        batch = _sample_decision_batch(
            train_by_role, roles, decision_count, thought_mix, tokenizer, rng
        )
        batch.extend(sample_rc_thought_train_example(rng, tokenizer) for _ in range(replay_count))
        batch.extend(
            _sample_balanced_by_lang(mojo_by_lang, mojo_langs, rng) for _ in range(mojo_count)
        )
        loss_value = _train_accum_step(
            model, optimizer, batch, device, micro_batch_size, min_length, use_bf16
        )
        if (step_index + 1) % 200 == 0 or (step_index + 1) == steps:
            quick_ood = evaluate_model_on_suite(
                model, tokenizer, quick_ood_items, device=device
            )["overall"]
            print(
                f"[stage3 {arm_name}] step={step_index+1}/{steps} loss={loss_value:.4f} "
                f"quick_acc={quick_ood['accuracy']} quick_grp={quick_ood['group_consistency']} "
                f"quick_brier={quick_ood['brier_score']} mass={quick_ood['option_mass_mean']} "
                f"elapsed={time.monotonic()-start_time:.1f}s",
                flush=True,
            )

    train_seconds = round(time.monotonic() - start_time, 2)
    ood_sys1 = evaluate_model_on_suite(model, tokenizer, ood_items, device=device)
    ood_sys2 = evaluate_model_on_suite(
        model,
        tokenizer,
        ood_items,
        device=device,
        escalate_threshold=escalate_threshold,
        max_thought_tokens=32,
    )
    rc_gates = _eval_rc_gates(model, tokenizer, eval_count, seed, device)
    swe_report: dict[str, object] = {}
    if swe_eval_path.exists():
        swe_items = load_decision_jsonl(swe_eval_path)
        swe_report = evaluate_model_on_suite(model, tokenizer, swe_items, device=device)

    result: dict[str, object] = {
        "experiment": "decision_stage3_v1",
        "arm": arm_name,
        "seed": seed,
        "params": model.parameter_count(),
        "init_checkpoint": str(state_path),
        "steps": steps,
        "train_seconds": train_seconds,
        "thought_mix": thought_mix,
        "escalate_threshold": escalate_threshold,
        "rc_gates": rc_gates,
        "ood_system1": ood_sys1,
        "ood_system2_escalated": ood_sys2,
        "swe_decision_eval": swe_report,
    }
    if checkpoint_dir:
        save_cognitive_checkpoint(
            model, Path(checkpoint_dir) / f"{arm_name}_seed{seed}", metadata=result
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="slot_delta_3to1")
    parser.add_argument("--init-checkpoint-dir", required=True)
    parser.add_argument("--decision-train", type=Path, required=True)
    parser.add_argument("--decision-ood", type=Path, required=True)
    parser.add_argument("--mojo-train", type=Path, default=Path("data/loop/pure_mojo_train.jsonl"))
    parser.add_argument("--swe-eval", type=Path, default=Path("data/decision/swe_decision_test_eval.jsonl"))
    parser.add_argument("--dimension", type=int, default=512)
    parser.add_argument("--hirpa-layers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=4e-4)
    parser.add_argument("--decision-fraction", type=float, default=0.50)
    parser.add_argument("--replay-fraction", type=float, default=0.40)
    parser.add_argument("--thought-mix", type=float, default=0.25)
    parser.add_argument("--escalate-threshold", type=float, default=0.80)
    parser.add_argument("--eval-count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", default="")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    row = run_stage3(
        arm_name=args.arm,
        init_checkpoint_dir=args.init_checkpoint_dir,
        decision_train_path=args.decision_train,
        decision_ood_path=args.decision_ood,
        mojo_train_path=args.mojo_train,
        swe_eval_path=args.swe_eval,
        dimension=args.dimension,
        hirpa_layers=args.hirpa_layers,
        steps=args.steps,
        batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size,
        learning_rate=args.learning_rate,
        decision_fraction=args.decision_fraction,
        replay_fraction=args.replay_fraction,
        thought_mix=args.thought_mix,
        escalate_threshold=args.escalate_threshold,
        eval_count=args.eval_count,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        device=device,
    )
    print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
