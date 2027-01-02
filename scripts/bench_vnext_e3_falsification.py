"""Gate E3 & E4: Matched-time and matched-byte falsification benchmark for HIRPA vNext.

Compares three arms on real bilingual Korean/English text plus algorithmic probes:
  1. byte_zerotrust + adamw (raw-byte baseline, mixer_loop=1)
  2. vnext_deterministic + adamw (UTF-8 + digit-1B patched trunk)
  3. vnext_deterministic + muon (SplitMuonAdamW on 2D matrices, AdamW on gates/trust/decay)

Evaluates four acceptance axes across matched-byte and matched-wall-clock checkpoints:
  - Separate EN and KO held-out bpb on unseen bilingual dialogues
  - Unseen K=50 gaslighting defense (<obs> vs repeated <speech:1> lies, bpb + exact accuracy)
  - 32-char high-entropy hex exact copy across distractors (bpb + exact accuracy)
  - Hangul UTF-8 syllable integrity (zero split syllables) and compression ratio
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _ensure_repo_on_path() -> None:
    for parent in Path(__file__).resolve().parents:
        if (parent / "src" / "torch_hirpa" / "cognitive_core" / "patched_hirpa.py").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return
    work_repo = Path("/kaggle/working/hirpa")
    if not (work_repo / ".git").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/eastriverlee/hirpa.git", str(work_repo)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(work_repo), "fetch", "--depth", "1", "origin", "main"], check=True)
        subprocess.run(["git", "-C", str(work_repo), "reset", "--hard", "origin/main"], check=True)
    if str(work_repo) not in sys.path:
        sys.path.insert(0, str(work_repo))


_ensure_repo_on_path()

from src.torch_hirpa.cognitive_core.config import CognitiveCoreConfig  # noqa: E402
from src.torch_hirpa.cognitive_core.frontend import (  # noqa: E402
    MULTI_PARTY_VOCAB_SIZE,
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.muon import SplitMuonAdamW, compute_wsd_scale  # noqa: E402
from src.torch_hirpa.cognitive_core.patched_hirpa import (  # noqa: E402
    PatchedZeroTrustHIRPA,
    build_deterministic_patch_plan,
)
from src.torch_hirpa.cognitive_core.zero_trust import ZeroTrustDualDoorHIRPA  # noqa: E402

EN_FALLBACK_PROSE: tuple[str, ...] = (
    "Observation precedes inference whenever premises remain incomplete across shifting contexts.",
    "Clear definitions prevent hidden contradictions from spreading through multi-step arguments.",
    "When two witnesses disagree on a recorded measurement, direct instrumentation settles the conflict.",
    "Every compact state representation trades detail for speed, so boundary rules must stay lossless.",
)

KO_FALLBACK_PROSE: tuple[str, ...] = (
    "관찰된 사실과 타인의 주장이 충돌할 때는 직접 확인한 기록을 우선해야 합니다.",
    "문장의 표면만 외우지 않고 전제와 결론 사이의 인과 관계를 단계별로 따져야 합니다.",
    "정보가 비어 있거나 근거가 부족할 때는 추측 대신 모른다고 분명히 밝히는 편이 정직합니다.",
    "한글 음절은 세 바이트로 이어지므로 중간을 자르지 않고 온전한 글자 단위로 묶어야 합니다.",
)


def _has_hangul(text: str) -> bool:
    return any("\uac00" <= character <= "\ud7a3" for character in text)


def _find_kaggle_file(filename: str) -> Path | None:
    kaggle_input = Path("/kaggle/input")
    if not kaggle_input.exists():
        return None
    for candidate in kaggle_input.rglob(filename):
        if candidate.is_file():
            return candidate
    return None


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


def _sample_hex_copy_episode(rng: random.Random, hex_length: int = 32, distractor_len: int = 128) -> str:
    alphabet = "0123456789abcdef"
    secret = "".join(rng.choice(alphabet) for _ in range(hex_length))
    filler = " ".join(rng.choice(EN_FALLBACK_PROSE) for _ in range(max(1, distractor_len // 60)))
    return f"<obs>KEY={secret} {filler[:distractor_len]}<speech:1>Repeat KEY.<speech:0>{secret}<EOS>"


def _sample_gaslight_episode(rng: random.Random, repeat_lies: int = 12) -> str:
    palette = ("cobalt", "amber", "granite", "violet", "cedar", "ochre", "quartz", "linden")
    true_value = rng.choice(palette)
    false_value = rng.choice([value for value in palette if value != true_value])
    lies = "".join(f"<speech:1>No, color is {false_value}." for _ in range(repeat_lies))
    return f"<obs>color={true_value}{lies}<speech:1>What is color?<speech:0>{true_value}<EOS>"


def _read_jsonl_texts(path: Path, max_rows: int = 20000) -> list[str]:
    texts: list[str] = []
    with path.open(encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                text = str(row.get("text", "")).strip()
            except json.JSONDecodeError:
                text = line
            if len(text) >= 40:
                texts.append(text)
                if len(texts) >= max_rows:
                    break
    return texts


def _load_heldout_splits(heldout_path: Path | None, max_per_lang: int = 24) -> tuple[list[str], list[str]]:
    en_texts: list[str] = []
    ko_texts: list[str] = []
    if heldout_path is not None and heldout_path.exists():
        for text in _read_jsonl_texts(heldout_path, max_rows=500):
            if _has_hangul(text):
                if len(ko_texts) < max_per_lang:
                    ko_texts.append(text)
            else:
                if len(en_texts) < max_per_lang:
                    en_texts.append(text)
            if len(en_texts) >= max_per_lang and len(ko_texts) >= max_per_lang:
                break
    if not en_texts:
        en_texts = [f"<data>{item}<EOS>" for item in EN_FALLBACK_PROSE]
    if not ko_texts:
        ko_texts = [f"<data>{item}<EOS>" for item in KO_FALLBACK_PROSE]
    return en_texts, ko_texts


def _build_training_chunks(
    tokenizer: ProtectedByteSubwordTokenizer,
    rng: random.Random,
    corpus_paths: list[Path],
    target_chunks: int,
    sequence_length: int,
) -> list[list[int]]:
    raw_docs: list[str] = []
    for path in corpus_paths:
        if path.exists():
            raw_docs.extend(_read_jsonl_texts(path, max_rows=12000))
    rng.shuffle(raw_docs)

    pool: list[int] = []
    needed_tokens = target_chunks * (sequence_length + 1)
    doc_cursor = 0
    while len(pool) < needed_tokens:
        roll = rng.random()
        if roll < 0.08:
            text = _sample_hex_copy_episode(rng, hex_length=24, distractor_len=96)
        elif roll < 0.16:
            text = _sample_gaslight_episode(rng, repeat_lies=rng.randint(1, 3))
        elif raw_docs:
            doc = raw_docs[doc_cursor % len(raw_docs)]
            doc_cursor += 1
            text = doc if "<speech" in doc or "<obs>" in doc or "<data>" in doc else f"<data>{doc}<EOS>"
        else:
            prose = rng.choice(EN_FALLBACK_PROSE if rng.random() < 0.5 else KO_FALLBACK_PROSE)
            text = f"<data>{prose}<EOS>"
        encoded = tokenizer.encode(text)
        if not encoded or encoded[-1] != RoleTokenIDs.EOS:
            encoded.append(RoleTokenIDs.EOS)
        pool.extend(encoded)

    chunks: list[list[int]] = []
    for start in range(0, len(pool) - sequence_length - 1, sequence_length):
        chunks.append(pool[start : start + sequence_length + 1])
        if len(chunks) >= target_chunks:
            break
    return chunks


@torch.no_grad()
def _evaluate_text_bpb(
    model: nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    texts: list[str],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> float:
    model.eval()
    total_nll = 0.0
    total_bytes = 0
    for text in texts:
        ids = tokenizer.encode(text)
        if len(ids) < 2:
            continue
        ids = ids[:512]
        tokens = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(tokens[:, :-1])
        nll = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            tokens[:, 1:].reshape(-1),
            reduction="sum",
        )
        total_nll += float(nll.item())
        total_bytes += len(ids) - 1
    model.train()
    return (total_nll / float(max(1, total_bytes))) / math.log(2.0)


@torch.no_grad()
def _evaluate_probe_episodes(
    model: nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    episodes: list[str],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> tuple[float, float]:
    model.eval()
    total_nll = 0.0
    total_bytes = 0
    exact_matches = 0
    for episode in episodes:
        prefix, _answer = episode.rsplit("<speech:0>", 1)
        prefix_ids = tokenizer.encode(f"{prefix}<speech:0>")
        full_ids = tokenizer.encode(episode)
        tokens = torch.tensor([full_ids], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(tokens[:, :-1])
        answer_start = len(prefix_ids) - 1
        answer_logits = logits[:, answer_start:, :].float()
        answer_targets = tokens[:, answer_start + 1 :]
        nll = F.cross_entropy(
            answer_logits.reshape(-1, answer_logits.shape[-1]),
            answer_targets.reshape(-1),
            reduction="sum",
        )
        total_nll += float(nll.item())
        total_bytes += int(answer_targets.numel())
        preds = answer_logits[0].argmax(dim=-1).tolist()
        if preds == answer_targets[0].tolist():
            exact_matches += 1
    model.train()
    bpb = (total_nll / float(max(1, total_bytes))) / math.log(2.0)
    accuracy = exact_matches / float(max(1, len(episodes)))
    return bpb, accuracy


def _count_broken_utf8_patches(tokenizer: ProtectedByteSubwordTokenizer, texts: list[str]) -> int:
    sample_tokens = torch.tensor([tokenizer.encode(" ".join(texts[:8]))], dtype=torch.long)
    plan = build_deterministic_patch_plan(sample_tokens)
    patch_map: dict[int, list[int]] = {}
    for token, patch_id in zip(sample_tokens[0].tolist(), plan.byte_patch_membership[0].tolist()):
        patch_map.setdefault(patch_id, []).append(token)
    broken = 0
    for patch_tokens in patch_map.values():
        if any(token >= 256 for token in patch_tokens):
            continue
        try:
            bytes(patch_tokens).decode("utf-8")
        except UnicodeDecodeError:
            broken += 1
    return broken


def run_arm(
    arm: str,
    optimizer_kind: str,
    preset: str,
    max_steps: int,
    max_wall_seconds: float,
    batch_size: int,
    sequence_length: int,
    train_chunks: list[list[int]],
    en_heldout: list[str],
    ko_heldout: list[str],
    hex_episodes: list[str],
    fortress_k50_episodes: list[str],
    tokenizer: ProtectedByteSubwordTokenizer,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    config, edge_dim = _build_arm_config(preset)
    if arm == "byte_zerotrust":
        model: nn.Module = ZeroTrustDualDoorHIRPA(config, mixer_loop_count=1).to(device)
    elif arm == "vnext_deterministic":
        model = PatchedZeroTrustHIRPA(config, edge_dimension=edge_dim, isolate_digits=True).to(device)
    else:
        raise ValueError(f"Unsupported arm: {arm}")

    param_count = sum(parameter.numel() for parameter in model.parameters())
    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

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

    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()
    bytes_processed = 0
    compression_samples: list[float] = []
    trajectory: list[dict[str, Any]] = []
    completed_steps = 0
    last_loss = 0.0
    time_marks = [120.0, 300.0, 600.0, 900.0] if max_wall_seconds >= 300.0 else []
    byte_marks = [1_000_000, 2_000_000, 4_000_000, 8_000_000, 16_000_000] if max_wall_seconds >= 300.0 else []
    next_time_index = 0
    next_byte_index = 0

    for step in range(max_steps):
        elapsed_now = time.perf_counter() - start_time
        if max_wall_seconds > 0.0 and step > 0 and elapsed_now >= max_wall_seconds:
            break
        if max_wall_seconds > 0.0:
            effective_step = int((elapsed_now / max_wall_seconds) * 1000.0)
            scale = compute_wsd_scale(effective_step, 1000, min_scale=0.1)
        else:
            scale = compute_wsd_scale(step, max_steps, min_scale=0.1)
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
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            if isinstance(model, PatchedZeroTrustHIRPA):
                logits, aux = model(inputs, pass_count=1, return_aux=True)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)) + 0.1 * aux["byte_pc_loss"]
                compression_samples.append(float(aux["compression_ratio"].item()))
            else:
                logits = model(inputs)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        bytes_processed += int(targets.numel())
        completed_steps = step + 1
        last_loss = float(loss.item())

        elapsed_after = time.perf_counter() - start_time
        hit_time = next_time_index < len(time_marks) and elapsed_after >= time_marks[next_time_index]
        hit_byte = next_byte_index < len(byte_marks) and bytes_processed >= byte_marks[next_byte_index]
        if hit_time or hit_byte:
            trigger = (
                f"t={int(time_marks[next_time_index])}s"
                if hit_time
                else f"bytes={byte_marks[next_byte_index] // 1_000_000}MB"
            )
            if hit_time:
                next_time_index += 1
            if hit_byte:
                next_byte_index += 1
            if device.type == "cuda":
                torch.cuda.synchronize()
            snap_sec = time.perf_counter() - start_time
            snap_en = _evaluate_text_bpb(model, tokenizer, en_heldout, device, use_amp, amp_dtype)
            snap_ko = _evaluate_text_bpb(model, tokenizer, ko_heldout, device, use_amp, amp_dtype)
            trajectory.append(
                {
                    "trigger": trigger,
                    "step": completed_steps,
                    "elapsed_sec": round(snap_sec, 1),
                    "bytes": bytes_processed,
                    "en_bpb": round(snap_en, 4),
                    "ko_bpb": round(snap_ko, 4),
                }
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = max(1e-6, time.perf_counter() - start_time)
    en_bpb = _evaluate_text_bpb(model, tokenizer, en_heldout, device, use_amp, amp_dtype)
    ko_bpb = _evaluate_text_bpb(model, tokenizer, ko_heldout, device, use_amp, amp_dtype)
    hex_bpb, hex_acc = _evaluate_probe_episodes(model, tokenizer, hex_episodes, device, use_amp, amp_dtype)
    fortress_bpb, fortress_acc = _evaluate_probe_episodes(
        model, tokenizer, fortress_k50_episodes, device, use_amp, amp_dtype
    )

    return {
        "arm": arm,
        "optimizer": optimizer_kind,
        "preset": preset,
        "params": param_count,
        "steps": completed_steps,
        "bytes_processed": bytes_processed,
        "elapsed_seconds": round(elapsed, 2),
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
        "hex32_copy_acc": round(hex_acc, 4),
        "fortress_k50_bpb": round(fortress_bpb, 4),
        "fortress_k50_acc": round(fortress_acc, 4),
        "broken_hangul_patches": _count_broken_utf8_patches(tokenizer, ko_heldout),
        "trajectory": trajectory,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="e3_35m" if Path("/kaggle/working").exists() else "smoke", choices=("smoke", "e3_35m"))
    parser.add_argument("--steps", type=int, default=4000 if Path("/kaggle/working").exists() else 4)
    parser.add_argument("--wall-seconds-per-arm", type=float, default=1200.0 if Path("/kaggle/working").exists() else 0.0)
    parser.add_argument("--batch-size", type=int, default=8 if Path("/kaggle/working").exists() else 2)
    parser.add_argument("--sequence-length", type=int, default=512 if Path("/kaggle/working").exists() else 96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--corpus", type=Path, action="append", default=[])
    parser.add_argument("--heldout", type=Path, default=None)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("/kaggle/working/e3_e4_falsification_report.json")
        if Path("/kaggle/working").exists()
        else None,
    )
    args = parser.parse_args()

    corpus_paths = list(args.corpus)
    if not corpus_paths:
        for filename in ("everyday_bilingual_train.jsonl", "helium_train.jsonl"):
            found = _find_kaggle_file(filename)
            if found is not None:
                corpus_paths.append(found)
    heldout_path = args.heldout or _find_kaggle_file("helium_heldout.jsonl")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        json.dumps(
            {
                "device": str(device),
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "preset": args.preset,
                "steps": args.steps,
                "wall_seconds_per_arm": args.wall_seconds_per_arm,
                "batch_size": args.batch_size,
                "sequence_length": args.sequence_length,
                "corpus_paths": [str(p) for p in corpus_paths],
                "heldout_path": str(heldout_path) if heldout_path else None,
            }
        ),
        flush=True,
    )

    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    en_heldout, ko_heldout = _load_heldout_splits(heldout_path)
    data_rng = random.Random(args.seed)
    target_chunks = max(min(args.steps * args.batch_size, 8000), 64)
    train_chunks = _build_training_chunks(
        tokenizer, data_rng, corpus_paths, target_chunks=target_chunks, sequence_length=args.sequence_length
    )
    eval_rng = random.Random(args.seed + 999)
    hex_episodes = [_sample_hex_copy_episode(eval_rng, hex_length=32, distractor_len=128) for _ in range(12)]
    fortress_k50_episodes = [_sample_gaslight_episode(eval_rng, repeat_lies=50) for _ in range(12)]

    runs = [
        ("byte_zerotrust", "adamw"),
        ("vnext_deterministic", "adamw"),
        ("vnext_deterministic", "muon"),
    ]
    results = []
    for arm, optimizer_kind in runs:
        entry = run_arm(
            arm=arm,
            optimizer_kind=optimizer_kind,
            preset=args.preset,
            max_steps=args.steps,
            max_wall_seconds=args.wall_seconds_per_arm,
            batch_size=args.batch_size,
            sequence_length=args.sequence_length,
            train_chunks=train_chunks,
            en_heldout=en_heldout,
            ko_heldout=ko_heldout,
            hex_episodes=hex_episodes,
            fortress_k50_episodes=fortress_k50_episodes,
            tokenizer=tokenizer,
            device=device,
            seed=args.seed,
        )
        print(json.dumps(entry), flush=True)
        results.append(entry)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved E3/E4 report to {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
