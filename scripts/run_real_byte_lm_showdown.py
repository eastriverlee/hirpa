"""Real-corpus byte-level LM showdown: Transformer ruler vs HIRPA v2 vs SN-HIRPA.

Uses strictly non-overlapping stratified 90/10 splits per domain from the repo itself:
  - English technical prose (`architecture.md`)
  - Korean UTF-8 prose (`architecture.ko.md`)
  - Python source (`src/**/*.py`)
  - Mojo source (`src/**/*.mojo`)

Zero external downloads, zero tokenizer (raw UTF-8 bytes 0..255 + 12 role tokens),
reports per-domain held-out bits-per-byte (BPB), overall BPB, compression ratio,
throughput, and saves safetensors checkpoints plus live generated samples.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core import (
    HIRPAv2,
    HybridCognitiveCore,
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
    SurprisalNativeHIRPA,
    local_probe_config,
    save_cognitive_checkpoint,
)

DOMAINS = ("english", "korean", "python", "mojo")


def load_domain_bytes(repo_root: str | Path) -> dict[str, bytes]:
    root = Path(repo_root)
    english = (root / "architecture.md").read_bytes()
    korean = (root / "architecture.ko.md").read_bytes()
    python_bytes = b"\n\n".join(
        path.read_bytes() for path in sorted((root / "src").rglob("*.py"))
    )
    mojo_bytes = b"\n\n".join(
        path.read_bytes() for path in sorted((root / "src").rglob("*.mojo"))
    )
    return {
        "english": english,
        "korean": korean,
        "python": python_bytes,
        "mojo": mojo_bytes,
    }


def split_domain_bytes(
    corpus: dict[str, bytes],
    eval_fraction: float = 0.1,
    gap_bytes: int = 512,
) -> tuple[dict[str, bytes], dict[str, bytes]]:
    train_splits: dict[str, bytes] = {}
    eval_splits: dict[str, bytes] = {}
    for domain, raw in corpus.items():
        total = len(raw)
        split_at = int(total * (1.0 - eval_fraction))
        eval_start = min(total, split_at + gap_bytes)
        if eval_start >= total:
            split_at = max(1, int(total * 0.8))
            eval_start = split_at
        train_splits[domain] = raw[:split_at]
        eval_splits[domain] = raw[eval_start:]
    return train_splits, eval_splits


def _sample_window_batch(
    train_splits: dict[str, bytes],
    sequence_length: int,
    batch_size: int,
    rng: random.Random,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    input_rows: list[list[int]] = []
    target_rows: list[list[int]] = []
    for _ in range(batch_size):
        domain = rng.choice(DOMAINS)
        data = train_splits[domain]
        span = sequence_length + 1
        if len(data) <= span:
            chunk = list(data) + [RoleTokenIDs.EOS] * max(0, span - len(data))
            chunk = chunk[:span]
        else:
            start = rng.randint(0, len(data) - span)
            chunk = list(data[start : start + span])
        input_rows.append(chunk[:-1])
        target_rows.append(chunk[1:])
    return (
        torch.tensor(input_rows, dtype=torch.long, device=device),
        torch.tensor(target_rows, dtype=torch.long, device=device),
    )


def _build_arm(
    arm_name: str, vocab_size: int, dimension: int, byte_dimension: int, device: torch.device
) -> tuple[torch.nn.Module, str]:
    if arm_name == "b_swa_hc1_ruler":
        cfg = local_probe_config(
            local_mixer="swa",
            frontend="subword",
            vocab_size=vocab_size,
            model_dimension=dimension,
            physical_layer_count=4,
            repeat_passes=2,
            hyper_connection_lanes=1,
            full_attention_interval=4,
        )
        return HybridCognitiveCore(cfg).to(device), "ruler"
    cfg = local_probe_config(
        local_mixer="deltanet",
        frontend="subword",
        vocab_size=vocab_size,
        model_dimension=dimension,
        physical_layer_count=4,
        repeat_passes=2,
        macro_slot_count=4,
        control_bus_dimension=max(16, dimension // 2),
        full_attention_interval=4,
    )
    if arm_name == "hirpa_v2_3to1_subword":
        return HIRPAv2(cfg).to(device), "hirpa"
    if arm_name == "sn_hirpa_no_bits":
        return (
            SurprisalNativeHIRPA(
                cfg,
                byte_dimension=byte_dimension,
                max_chunk_len=4,
                surprisal_margin=0.0,
                use_bit_features=False,
            ).to(device),
            "sn",
        )
    raise ValueError(f"Unknown arm: {arm_name!r}")


def _evaluate_split_bpb(
    model: torch.nn.Module,
    kind: str,
    data: bytes,
    sequence_length: int,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[float, float, float]:
    span = sequence_length + 1
    windows: list[list[int]] = []
    for start in range(0, len(data) - span + 1, sequence_length):
        windows.append(list(data[start : start + span]))
    if not windows:
        return float("nan"), 1.0, 0.0

    model.eval()
    total_nats = 0.0
    total_bytes = 0
    ratios: list[float] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.monotonic()
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = windows[start : start + batch_size]
            inputs = torch.tensor([row[:-1] for row in batch], dtype=torch.long, device=device)
            targets = torch.tensor([row[1:] for row in batch], dtype=torch.long, device=device)
            if kind == "ruler":
                logits = model(inputs)
                ratios.append(1.0)
            else:
                logits, aux = model(inputs, return_aux=True)
                ratios.append(float(aux.get("compression_ratio", logits.new_ones(())).item()))
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum"
            )
            total_nats += float(loss_sum.item())
            total_bytes += int(targets.numel())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.monotonic() - start_time) * 1000.0
    model.train()
    bpb = (total_nats / max(1, total_bytes)) / math.log(2.0)
    return bpb, sum(ratios) / max(1, len(ratios)), elapsed_ms


def _generate_sample(
    model: torch.nn.Module,
    prompt_text: str,
    max_new_bytes: int,
    device: torch.device,
) -> str:
    tokens = list(prompt_text.encode("utf-8"))
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_bytes):
            input_ids = torch.tensor([tokens[-512:]], dtype=torch.long, device=device)
            logits = model(input_ids)[0, -1, :256]
            next_byte = int(logits.argmax().item())
            tokens.append(next_byte)
    model.train()
    return bytes(tokens[len(prompt_text.encode("utf-8")) :]).decode("utf-8", errors="replace")


def run_arm(
    arm_name: str,
    train_splits: dict[str, bytes],
    eval_splits: dict[str, bytes],
    steps: int,
    batch_size: int,
    sequence_length: int,
    dimension: int,
    byte_dimension: int,
    byte_pc_weight: float,
    seed: int,
    device: torch.device,
    checkpoint_dir: str = "",
) -> dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    vocab_size = ProtectedByteSubwordTokenizer().vocab_size
    model, kind = _build_arm(arm_name, vocab_size, dimension, byte_dimension, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps), eta_min=2e-4)

    start_time = time.monotonic()
    running_nats = 0.0
    running_count = 0
    for step_index in range(steps):
        inputs, targets = _sample_window_batch(
            train_splits, sequence_length, batch_size, rng, device
        )
        optimizer.zero_grad(set_to_none=True)
        if kind == "ruler":
            logits = model(inputs)
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            loss = ce_loss
        elif kind == "hirpa":
            logits, aux = model(inputs, return_aux=True)
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            loss = ce_loss + 0.01 * aux["surprise_loss"]
        else:
            logits, aux = model(inputs, return_aux=True)
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            loss = ce_loss + byte_pc_weight * aux["byte_pc_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step_index >= max(0, steps - 50):
            running_nats += float(ce_loss.item())
            running_count += 1

    train_seconds = time.monotonic() - start_time
    train_bpb_tail = (running_nats / max(1, running_count)) / math.log(2.0)

    eval_bpbs: list[float] = []
    ratios: list[float] = []
    total_eval_ms = 0.0
    result: dict[str, object] = {
        "experiment": "real_byte_lm_showdown",
        "arm": arm_name,
        "seed": seed,
        "params": model.parameter_count(),
        "sequence_length": sequence_length,
        "steps": steps,
        "train_seconds": round(train_seconds, 2),
        "train_bytes_per_sec": round((steps * batch_size * sequence_length) / max(1e-6, train_seconds), 1),
        "train_bpb_tail": round(train_bpb_tail, 4),
    }
    for domain in DOMAINS:
        bpb, ratio, eval_ms = _evaluate_split_bpb(
            model, kind, eval_splits[domain], sequence_length, device
        )
        result[f"{domain}_bpb"] = round(bpb, 4)
        total_eval_ms += eval_ms
        if not math.isnan(bpb):
            eval_bpbs.append(bpb)
            ratios.append(ratio)

    result["overall_eval_bpb"] = round(sum(eval_bpbs) / max(1, len(eval_bpbs)), 4)
    result["eval_compression_ratio"] = round(sum(ratios) / max(1, len(ratios)), 3)
    result["eval_ms"] = round(total_eval_ms, 1)
    result["sample_en"] = _generate_sample(model, "### 2. Core Architecture\n", 80, device)
    result["sample_ko"] = _generate_sample(model, "### 2. 핵심 아키텍처\n", 80, device)
    result["sample_mojo"] = _generate_sample(model, "def gated_deltanet(", 80, device)

    if checkpoint_dir:
        saved = save_cognitive_checkpoint(
            model,
            f"{checkpoint_dir}/{arm_name}_seed{seed}",
            metadata={k: v for k, v in result.items() if not k.startswith("sample_")},
        )
        result["checkpoint_path"] = str(saved)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--dimension", type=int, default=256)
    parser.add_argument("--byte-dimension", type=int, default=128)
    parser.add_argument("--byte-pc-weight", type=float, default=0.05)
    parser.add_argument("--seeds", default="42")
    parser.add_argument(
        "--arms",
        default="b_swa_hc1_ruler,hirpa_v2_3to1_subword,sn_hirpa_no_bits",
    )
    parser.add_argument("--checkpoint-dir", default="")
    parser.add_argument("--device", default="auto")
    arguments = parser.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if arguments.device == "auto"
        else arguments.device
    )
    corpus = load_domain_bytes(arguments.repo_root)
    train_splits, eval_splits = split_domain_bytes(
        corpus, eval_fraction=0.1, gap_bytes=arguments.sequence_length
    )
    split_summary = {
        domain: {"train_bytes": len(train_splits[domain]), "eval_bytes": len(eval_splits[domain])}
        for domain in DOMAINS
    }
    print(json.dumps({"event": "split_summary", "splits": split_summary}), flush=True)

    seeds = [int(value) for value in arguments.seeds.split(",") if value.strip()]
    arms = [value.strip() for value in arguments.arms.split(",") if value.strip()]
    for seed in seeds:
        for arm in arms:
            row = run_arm(
                arm_name=arm,
                train_splits=train_splits,
                eval_splits=eval_splits,
                steps=arguments.steps,
                batch_size=arguments.batch_size,
                sequence_length=arguments.sequence_length,
                dimension=arguments.dimension,
                byte_dimension=arguments.byte_dimension,
                byte_pc_weight=arguments.byte_pc_weight,
                seed=seed,
                device=device,
                checkpoint_dir=arguments.checkpoint_dir,
            )
            print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
