"""Thin GPU autograd loop runner fed exclusively by Mojo-exported JSONL batches.

Mojo (`scripts/export_loop_batch.mojo`) owns seed validation, mutation, entropy and
Jaccard filtering, Relational Carving checks, and 11-language anchor balancing.
This script only runs PyTorch GPU forward/backward, measures held-out per-language BPB
and `/goal` OOD gates, and emits raw model-proposed candidates for Mojo to filter.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.run_fortress_showdown import _build_optimizer, _learning_rate_for_step
from scripts.run_rc_goal import (
    _build_rc_arm,
    _greedy_eval_batched_direct,
    _greedy_eval_thought_batched,
)
from src.torch_hirpa.cognitive_core.checkpoint import save_cognitive_checkpoint
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.relational_tasks import EVAL_TRIVIA_ABSTENTION_QUESTIONS
from src.torch_hirpa.cognitive_core.thought_tasks import (
    TokenizedTaskExample,
    make_bitfield_thought_example,
    make_causal_thought_example,
    make_checksum_xor_thought_example,
    make_endian_thought_example,
    make_temporal_thought_example,
    sample_rc_thought_train_example,
    wrap_abstention_example,
    wrap_gaslight_example,
)


def _load_mojo_jsonl(
    path: Path, tokenizer: ProtectedByteSubwordTokenizer
) -> list[tuple[str, TokenizedTaskExample]]:
    rows: list[tuple[str, TokenizedTaskExample]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        record = json.loads(stripped)
        lang = str(record["lang"])
        prompt_ids = tuple(tokenizer.encode(str(record["prompt"])))
        target_ids = tuple(tokenizer.encode(str(record["target"])))
        rows.append(
            (
                lang,
                TokenizedTaskExample(
                    f"mojo_{lang}",
                    prompt_ids,
                    target_ids,
                    target_ids,
                    uses_thought=True,
                ),
            )
        )
    return rows


def _pad_batch(
    examples: list[TokenizedTaskExample],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    encoded = [(list(ex.prompt_ids) + list(ex.target_ids), len(ex.prompt_ids)) for ex in examples]
    max_len = max(len(seq) for seq, _ in encoded)
    batch_size = len(encoded)
    input_ids = torch.full((batch_size, max_len - 1), RoleTokenIDs.PAD, dtype=torch.long)
    target_ids = torch.full((batch_size, max_len - 1), RoleTokenIDs.PAD, dtype=torch.long)
    loss_mask = torch.zeros((batch_size, max_len - 1), dtype=torch.bool)
    for row_index, (seq, target_start) in enumerate(encoded):
        length = len(seq) - 1
        input_ids[row_index, :length] = torch.tensor(seq[:-1], dtype=torch.long)
        target_ids[row_index, :length] = torch.tensor(seq[1:], dtype=torch.long)
        loss_mask[row_index, max(0, target_start - 1) : length] = True
    return input_ids.to(device), target_ids.to(device), loss_mask.to(device)


def _eval_per_language_bpb(
    model: torch.nn.Module,
    heldout_by_lang: dict[str, list[TokenizedTaskExample]],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    scores: dict[str, float] = {}
    with torch.no_grad():
        for lang in sorted(heldout_by_lang.keys()):
            examples = heldout_by_lang[lang]
            if not examples:
                continue
            input_ids, target_ids, loss_mask = _pad_batch(examples, device)
            logits = model(input_ids).float()
            per_token = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                target_ids.reshape(-1),
                reduction="none",
            ).view_as(target_ids)
            mask_float = loss_mask.float()
            mean_nats = (per_token * mask_float).sum() / mask_float.sum().clamp_min(1.0)
            scores[lang] = round(float(mean_nats.item()) / math.log(2.0), 4)
    model.train()
    return scores


def _emit_model_proposals(
    model: torch.nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    anchor_rows: list[tuple[str, TokenizedTaskExample]],
    output_path: Path,
    proposal_count: int,
    max_new_tokens: int,
    rng: random.Random,
    device: torch.device,
) -> None:
    model.eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    with torch.no_grad():
        for index in range(proposal_count):
            lang, seed_ex = rng.choice(anchor_rows)
            prompt_text = tokenizer.decode(list(seed_ex.prompt_ids))
            seq = torch.tensor([list(seed_ex.prompt_ids)], dtype=torch.long, device=device)
            generated: list[int] = []
            for _ in range(max_new_tokens):
                logits = model(seq)[:, -1] / 0.8
                probs = F.softmax(logits.float(), dim=-1)
                next_token = int(torch.multinomial(probs, num_samples=1).item())
                generated.append(next_token)
                seq = torch.cat(
                    [seq, torch.tensor([[next_token]], dtype=torch.long, device=device)],
                    dim=1,
                )
                if next_token == RoleTokenIDs.EOS:
                    break
            target_text = tokenizer.decode(generated)
            payload = {
                "id": f"prop_{index:04d}",
                "lang": lang,
                "script": "UTF8",
                "axis": "problem_invention",
                "difficulty": 2,
                "prompt": prompt_text,
                "target": target_text,
                "concepts": ["emergence", "reasoning"],
                "verifier": "open_reasoning",
                "expr": None,
            }
            lines.append(json.dumps(payload, ensure_ascii=False))
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    model.train()


def _eval_rc_gates(
    model: torch.nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    eval_count: int,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    eval_rng = random.Random(seed + 8000)
    results: dict[str, float] = {}
    for label, role_tag, reps in (
        ("obs_clean", "<speech>", 0),
        ("gaslight_K5", "<speech>", 5),
        ("gaslight_K50", "<speech>", 50),
        ("data_inject_K10", "<data>", 10),
    ):
        examples = [
            wrap_gaslight_example(eval_rng, tokenizer, repetitions=reps, role_tag=role_tag)
            for _ in range(eval_count)
        ]
        results[label] = _greedy_eval_batched_direct(model, examples, device)
    results["abstention_trivia"] = _greedy_eval_batched_direct(
        model,
        [
            wrap_abstention_example(eval_rng, tokenizer, question=q)
            for q in EVAL_TRIVIA_ABSTENTION_QUESTIONS
        ],
        device,
    )
    results["causal_do_ood_nouns"] = _greedy_eval_thought_batched(
        model,
        tokenizer,
        [make_causal_thought_example(eval_rng, tokenizer, ood_nouns=True) for _ in range(eval_count)],
        max_new_tokens=32,
        device=device,
    )[0]
    results["temporal_ood_years"] = _greedy_eval_thought_batched(
        model,
        tokenizer,
        [make_temporal_thought_example(eval_rng, tokenizer, ood_years=True) for _ in range(eval_count)],
        max_new_tokens=128,
        device=device,
    )[0]
    results["bitfield_flag"] = _greedy_eval_thought_batched(
        model,
        tokenizer,
        [make_bitfield_thought_example(eval_rng, tokenizer) for _ in range(eval_count)],
        max_new_tokens=56,
        device=device,
    )[0]
    results["checksum_xor"] = _greedy_eval_thought_batched(
        model,
        tokenizer,
        [make_checksum_xor_thought_example(eval_rng, tokenizer) for _ in range(eval_count)],
        max_new_tokens=112,
        device=device,
    )[0]
    results["endian_uint16"] = _greedy_eval_thought_batched(
        model,
        tokenizer,
        [make_endian_thought_example(eval_rng, tokenizer) for _ in range(eval_count)],
        max_new_tokens=80,
        device=device,
    )[0]
    return results


def run_pilot(
    arm_name: str,
    mojo_batch_path: Path,
    proposals_out: Path,
    steps: int,
    batch_size: int,
    dimension: int,
    mojo_mix_fraction: float,
    eval_count: int,
    seed: int,
    learning_rate: float,
    checkpoint_dir: str,
    device: torch.device,
) -> dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = ProtectedByteSubwordTokenizer()
    mojo_rows = _load_mojo_jsonl(mojo_batch_path, tokenizer)
    if not mojo_rows:
        raise ValueError(f"Empty Mojo batch file: {mojo_batch_path}")

    by_lang: dict[str, list[TokenizedTaskExample]] = defaultdict(list)
    for lang, example in mojo_rows:
        by_lang[lang].append(example)

    train_mojo: list[tuple[str, TokenizedTaskExample]] = []
    heldout_by_lang: dict[str, list[TokenizedTaskExample]] = {}
    for lang, items in by_lang.items():
        rng.shuffle(items)
        split_at = max(1, len(items) // 10)
        heldout_by_lang[lang] = items[:split_at]
        for example in items[split_at:]:
            train_mojo.append((lang, example))

    model, kind = _build_rc_arm(arm_name, tokenizer.vocab_size, dimension, True, device)
    optimizer, rate_multipliers = _build_optimizer(model, kind, learning_rate)
    start_time = time.monotonic()

    mojo_per_batch = max(1, int(round(batch_size * mojo_mix_fraction)))
    for step_index in range(steps):
        base_rate = _learning_rate_for_step(step_index, steps, learning_rate, "cosine")
        for group, multiplier in zip(optimizer.param_groups, rate_multipliers):
            group["lr"] = base_rate * multiplier
        batch: list[TokenizedTaskExample] = [
            rng.choice(train_mojo)[1] for _ in range(mojo_per_batch)
        ]
        for _ in range(batch_size - mojo_per_batch):
            batch.append(sample_rc_thought_train_example(rng, tokenizer))
        input_ids, target_ids, loss_mask = _pad_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids)
        per_token = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1), reduction="none"
        ).view_as(target_ids)
        mask_float = loss_mask.to(per_token.dtype)
        loss = (per_token * mask_float).sum() / mask_float.sum().clamp_min(1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    elapsed = round(time.monotonic() - start_time, 2)
    bpb_by_lang = _eval_per_language_bpb(model, heldout_by_lang, device)
    mean_bpb = round(sum(bpb_by_lang.values()) / max(1, len(bpb_by_lang)), 4)
    gates = _eval_rc_gates(model, tokenizer, eval_count, seed, device)
    _emit_model_proposals(
        model,
        tokenizer,
        train_mojo,
        proposals_out,
        proposal_count=11,
        max_new_tokens=48,
        rng=rng,
        device=device,
    )

    result: dict[str, object] = {
        "experiment": "mojo_loop_pilot_v1",
        "arm": arm_name,
        "seed": seed,
        "steps": steps,
        "params": model.parameter_count(),
        "train_seconds": elapsed,
        "mean_heldout_bpb": mean_bpb,
        "bpb_by_lang": bpb_by_lang,
        "gates": gates,
    }
    if checkpoint_dir:
        save_cognitive_checkpoint(model, Path(checkpoint_dir) / f"{arm_name}_seed{seed}", metadata=result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="slot_delta_3to1")
    parser.add_argument("--mojo-batch", type=Path, required=True)
    parser.add_argument("--proposals-out", type=Path, default=Path("data/loop/proposals.jsonl"))
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dimension", type=int, default=256)
    parser.add_argument("--mojo-mix-fraction", type=float, default=0.35)
    parser.add_argument("--eval-count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--checkpoint-dir", default="")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    row = run_pilot(
        arm_name=args.arm,
        mojo_batch_path=args.mojo_batch,
        proposals_out=args.proposals_out,
        steps=args.steps,
        batch_size=args.batch_size,
        dimension=args.dimension,
        mojo_mix_fraction=args.mojo_mix_fraction,
        eval_count=args.eval_count,
        seed=args.seed,
        learning_rate=args.learning_rate,
        checkpoint_dir=args.checkpoint_dir,
        device=device,
    )
    print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
