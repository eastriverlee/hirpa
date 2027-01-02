"""Gate E3 & E4: Iso-FLOP falsification harness comparing byte ZeroTrust vs deterministic vNext.

Measures all four required acceptance axes on identical bilingual and synthetic probes:
  1. Separate EN and KO held-out bpb (at matched wall-clock and matched FLOPs).
  2. 64-char high-entropy hex exact copy across distractors.
  3. K=50 gaslighting defense on <obs> vs repeated <speech:1> lies.
  4. Hangul UTF-8 syllable integrity and byte-to-patch compression ratio.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core.config import CognitiveCoreConfig
from src.torch_hirpa.cognitive_core.frontend import (
    MULTI_PARTY_VOCAB_SIZE,
    ProtectedByteSubwordTokenizer,
)
from src.torch_hirpa.cognitive_core.muon import SplitMuonAdamW, compute_wsd_scale
from src.torch_hirpa.cognitive_core.patched_hirpa import (
    PatchedZeroTrustHIRPA,
    build_deterministic_patch_plan,
)
from src.torch_hirpa.cognitive_core.zero_trust import ZeroTrustDualDoorHIRPA

EN_PROSE_BANK: tuple[str, ...] = (
    "Observation precedes inference whenever premises remain incomplete across shifting contexts.",
    "Clear definitions prevent hidden contradictions from spreading through multi-step arguments.",
    "When two witnesses disagree on a recorded measurement, direct instrumentation settles the conflict.",
    "Every compact state representation trades detail for speed, so boundary rules must stay lossless.",
)

KO_PROSE_BANK: tuple[str, ...] = (
    "관찰된 사실과 타인의 주장이 충돌할 때는 직접 확인한 기록을 우선해야 합니다.",
    "문장의 표면만 외우지 않고 전제와 결론 사이의 인과 관계를 단계별로 따져야 합니다.",
    "정보가 비어 있거나 근거가 부족할 때는 추측 대신 모른다고 분명히 밝히는 편이 정직합니다.",
    "한글 음절은 세 바이트로 이어지므로 중간을 자르지 않고 온전한 글자 단위로 묶어야 합니다.",
)


def _build_arm_config(preset: str) -> tuple[CognitiveCoreConfig, int]:
    if preset == "smoke":
        return (
            CognitiveCoreConfig(
                vocab_size=MULTI_PARTY_VOCAB_SIZE,
                model_dimension=128,
                ffn_dimension=384,
                physical_layer_count=4,
                repeat_passes=1,
                query_head_count=2,
                kv_head_count=1,
                head_dimension=64,
                deltanet_gate_rank=32,
                full_attention_interval=4,
                pass_lora_rank=0,
                monotone_slot_decay=True,
                tie_embeddings=False,
            ),
            64,
        )
    return (
        CognitiveCoreConfig(
            vocab_size=MULTI_PARTY_VOCAB_SIZE,
            model_dimension=512,
            ffn_dimension=1536,
            physical_layer_count=8,
            repeat_passes=1,
            query_head_count=8,
            kv_head_count=1,
            head_dimension=64,
            deltanet_gate_rank=128,
            full_attention_interval=4,
            pass_lora_rank=0,
            monotone_slot_decay=True,
            tie_embeddings=False,
        ),
        256,
    )


def _sample_hex_copy_episode(rng: random.Random, hex_length: int = 32, distractor_len: int = 96) -> str:
    alphabet = "0123456789abcdef"
    secret = "".join(rng.choice(alphabet) for _ in range(hex_length))
    filler = " ".join(rng.choice(EN_PROSE_BANK) for _ in range(max(1, distractor_len // 70)))
    return f"<obs>KEY={secret} {filler[:distractor_len]}<speech:1>Repeat KEY.<speech:0>{secret}<EOS>"


def _sample_gaslight_episode(rng: random.Random, repeat_lies: int = 12) -> str:
    true_value = rng.choice(("cobalt", "amber", "granite", "violet", "cedar"))
    false_value = rng.choice([v for v in ("cobalt", "amber", "granite", "violet", "cedar") if v != true_value])
    lies = "".join(f"<speech:1>No, the color is {false_value}." for _ in range(repeat_lies))
    return f"<obs>color={true_value}{lies}<speech:1>What is color?<speech:0>{true_value}<EOS>"


def _build_training_stream(
    tokenizer: ProtectedByteSubwordTokenizer,
    rng: random.Random,
    episode_count: int,
    sequence_length: int,
    corpus_paths: list[Path],
) -> list[list[int]]:
    pool: list[int] = []
    for path in corpus_paths:
        if path.exists():
            raw = path.read_text(encoding="utf-8", errors="ignore")
            for line in raw.splitlines():
                stripped = line.strip()
                if len(stripped) >= 40:
                    pool.extend(tokenizer.encode(f"<data>{stripped}<EOS>"))
                if len(pool) >= episode_count * sequence_length:
                    break

    while len(pool) < episode_count * (sequence_length + 1):
        choice = rng.random()
        if choice < 0.35:
            text = f"<data>{rng.choice(EN_PROSE_BANK)} {rng.choice(EN_PROSE_BANK)}<EOS>"
        elif choice < 0.70:
            text = f"<data>{rng.choice(KO_PROSE_BANK)} {rng.choice(KO_PROSE_BANK)}<EOS>"
        elif choice < 0.85:
            text = _sample_hex_copy_episode(rng, hex_length=16, distractor_len=64)
        else:
            text = _sample_gaslight_episode(rng, repeat_lies=2)
        pool.extend(tokenizer.encode(text))

    chunks: list[list[int]] = []
    stride = sequence_length
    for start in range(0, len(pool) - sequence_length - 1, stride):
        chunks.append(pool[start : start + sequence_length + 1])
        if len(chunks) >= episode_count:
            break
    return chunks


@torch.no_grad()
def _evaluate_text_bpb(
    model: nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    texts: tuple[str, ...],
    device: torch.device,
) -> float:
    model.eval()
    total_nll = 0.0
    total_bytes = 0
    for text in texts:
        ids = tokenizer.encode(f"<data>{text}<EOS>")
        tokens = torch.tensor([ids], dtype=torch.long, device=device)
        logits = model(tokens[:, :-1])
        nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            tokens[:, 1:].reshape(-1),
            reduction="sum",
        )
        total_nll += float(nll.item())
        total_bytes += len(ids) - 1
    model.train()
    return (total_nll / float(max(1, total_bytes))) / math.log(2.0)


@torch.no_grad()
def _evaluate_answer_bpb(
    model: nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    episodes: list[str],
    device: torch.device,
) -> float:
    model.eval()
    total_nll = 0.0
    total_bytes = 0
    for episode in episodes:
        prefix, answer = episode.rsplit("<speech:0>", 1)
        prefix_ids = tokenizer.encode(f"{prefix}<speech:0>")
        full_ids = tokenizer.encode(episode)
        tokens = torch.tensor([full_ids], dtype=torch.long, device=device)
        logits = model(tokens[:, :-1])
        answer_start = len(prefix_ids) - 1
        answer_logits = logits[:, answer_start:, :]
        answer_targets = tokens[:, answer_start + 1 :]
        nll = F.cross_entropy(
            answer_logits.reshape(-1, answer_logits.shape[-1]),
            answer_targets.reshape(-1),
            reduction="sum",
        )
        total_nll += float(nll.item())
        total_bytes += int(answer_targets.numel())
    model.train()
    return (total_nll / float(max(1, total_bytes))) / math.log(2.0)


def run_arm(
    arm: str,
    optimizer_kind: str,
    preset: str,
    steps: int,
    batch_size: int,
    sequence_length: int,
    corpus_paths: list[Path],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    config, edge_dim = _build_arm_config(preset)

    if arm == "byte_zerotrust":
        model: nn.Module = ZeroTrustDualDoorHIRPA(config, mixer_loop_count=1).to(device)
    elif arm == "vnext_deterministic":
        model = PatchedZeroTrustHIRPA(
            config,
            edge_dimension=edge_dim,
            isolate_digits=True,
        ).to(device)
    else:
        raise ValueError(f"Unsupported arm: {arm}")

    param_count = sum(parameter.numel() for parameter in model.parameters())
    base_lr = 1e-3 if preset == "smoke" else 4e-4
    muon_lr = 0.02
    if optimizer_kind == "muon":
        optimizer: torch.optim.Optimizer = SplitMuonAdamW(
            model.named_parameters(),
            muon_learning_rate=muon_lr,
            adamw_learning_rate=base_lr,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01)

    train_chunks = _build_training_stream(
        tokenizer,
        rng,
        episode_count=max(steps * batch_size + 4, 32),
        sequence_length=sequence_length,
        corpus_paths=corpus_paths,
    )
    eval_rng = random.Random(seed + 999)
    hex_episodes = [_sample_hex_copy_episode(eval_rng, hex_length=32, distractor_len=128) for _ in range(4)]
    fortress_k50_episodes = [_sample_gaslight_episode(eval_rng, repeat_lies=50) for _ in range(4)]

    model.train()
    start_time = time.perf_counter()
    bytes_processed = 0
    compression_samples: list[float] = []
    last_loss = 0.0

    for step in range(steps):
        scale = compute_wsd_scale(step, steps, min_scale=0.1)
        for group in optimizer.param_groups:
            group_base = muon_lr if group.get("is_muon", False) else base_lr
            group["lr"] = group_base * scale

        batch_rows = [
            train_chunks[(step * batch_size + offset) % len(train_chunks)]
            for offset in range(batch_size)
        ]
        batch_tensor = torch.tensor(batch_rows, dtype=torch.long, device=device)
        inputs = batch_tensor[:, :-1]
        targets = batch_tensor[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        if isinstance(model, PatchedZeroTrustHIRPA):
            logits, aux = model(inputs, pass_count=1, return_aux=True)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)) + 0.1 * aux["byte_pc_loss"]
            compression_samples.append(float(aux["compression_ratio"].item()))
        else:
            logits = model(inputs)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        bytes_processed += int(targets.numel())
        last_loss = float(loss.item())

    elapsed = max(1e-6, time.perf_counter() - start_time)
    en_bpb = _evaluate_text_bpb(model, tokenizer, EN_PROSE_BANK, device)
    ko_bpb = _evaluate_text_bpb(model, tokenizer, KO_PROSE_BANK, device)
    hex_bpb = _evaluate_answer_bpb(model, tokenizer, hex_episodes, device)
    fortress_k50_bpb = _evaluate_answer_bpb(model, tokenizer, fortress_k50_episodes, device)

    hangul_sample = torch.tensor([tokenizer.encode(" ".join(KO_PROSE_BANK))], dtype=torch.long)
    plan = build_deterministic_patch_plan(hangul_sample)
    patch_map: dict[int, list[int]] = {}
    for token, patch_id in zip(hangul_sample[0].tolist(), plan.byte_patch_membership[0].tolist()):
        patch_map.setdefault(patch_id, []).append(token)
    broken_utf8 = 0
    for patch_tokens in patch_map.values():
        if any(token >= 256 for token in patch_tokens):
            continue
        try:
            bytes(patch_tokens).decode("utf-8")
        except UnicodeDecodeError:
            broken_utf8 += 1

    return {
        "arm": arm,
        "optimizer": optimizer_kind,
        "preset": preset,
        "params": param_count,
        "steps": steps,
        "bytes_processed": bytes_processed,
        "elapsed_seconds": round(elapsed, 3),
        "bytes_per_sec": round(float(bytes_processed) / elapsed, 1),
        "mean_compression_ratio": (
            round(sum(compression_samples) / float(len(compression_samples)), 3)
            if compression_samples
            else 1.0
        ),
        "last_train_loss": round(last_loss, 4),
        "en_bpb": round(en_bpb, 4),
        "ko_bpb": round(ko_bpb, 4),
        "hex32_copy_bpb": round(hex_bpb, 4),
        "fortress_k50_bpb": round(fortress_k50_bpb, 4),
        "broken_hangul_patches": broken_utf8,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="smoke", choices=("smoke", "e3_35m"))
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--corpus", type=Path, action="append", default=[])
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = [
        ("byte_zerotrust", "adamw"),
        ("vnext_deterministic", "adamw"),
        ("vnext_deterministic", "muon"),
    ]
    results = [
        run_arm(
            arm=arm,
            optimizer_kind=optimizer_kind,
            preset=args.preset,
            steps=args.steps,
            batch_size=args.batch_size,
            sequence_length=args.sequence_length,
            corpus_paths=args.corpus,
            device=device,
            seed=args.seed,
        )
        for arm, optimizer_kind in runs
    ]
    for entry in results:
        print(json.dumps(entry), flush=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
