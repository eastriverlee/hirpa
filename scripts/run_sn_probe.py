"""Probe comparing Raw 1:1, fixed H-Net+ATDC (bits), and SN-HIRPA (no bits / bits).

Two suites:
  1. `nonce`: train 32..512B, evaluate 128B/512B/1024B/2048B exact match + 2048B eval ms.
  2. `mixed`: English + Korean UTF-8 + code + raw binary packet headers (0x00..0xFF),
     reporting bits-per-byte (BPB) and raw-byte bit-flag accuracy.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time

import torch
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core import (
    HIRPAv2,
    HNetHIRPA,
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
    SurprisalNativeHIRPA,
    local_probe_config,
    save_cognitive_checkpoint,
    upload_checkpoint_to_hf,
)
from src.torch_hirpa.cognitive_core.benchmarks import make_nonce_fact_example
from src.torch_hirpa.cognitive_core.byte_tasks import (
    make_bitfield_flag_example,
    sample_byte_architecture_example,
)

_ENGLISH_SNIPPETS = (
    "<narration>The small cache holds four lines. On a miss, the core reads from memory.<EOS>",
    "<speech>A pointer stores an address in bytes rather than the value itself.<EOS>",
    "<narration>Big endian places the most significant byte first in the stream.<EOS>",
    "<speech>Every instruction stream begins as raw bytes inside executable segments.<EOS>",
)
_KOREAN_SNIPPETS = (
    "<narration>작은 캐시는 네 줄을 저장하고 미스가 나면 메모리에서 다시 읽는다.<EOS>",
    "<speech>포인터는 값 자체가 아니라 바이트 단위의 주소를 저장한다.<EOS>",
    "<narration>모든 실행 파일과 패킷은 결국 바이트 배열로 표현된다.<EOS>",
    "<speech>비트 플래그는 한 바이트 안의 여러 상태를 동시에 담는다.<EOS>",
)
_CODE_SNIPPETS = (
    "<data>def mask_flag(byte: int, bit: int) -> int: return (byte >> bit) & 1<EOS>",
    "<data>uint16_t len = (buf[0] << 8) | buf[1]; if (len > 64) return -1;<EOS>",
    "<data>for i in range(n): total = (total + values[i]) & 0xff<EOS>",
    "<data>struct Header { uint8_t magic; uint8_t flags; uint16_t length; };<EOS>",
)


def _build_arm(
    arm_name: str,
    vocab_size: int,
    dimension: int,
    byte_dimension: int,
    device: torch.device,
    max_chunk_len: int = 4,
    surprisal_margin: float = 0.0,
) -> tuple[torch.nn.Module, str]:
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
    if arm_name == "hnet_atdc_3to1_bits":
        return HNetHIRPA(cfg, use_bit_features=True, target_ratio=3.0).to(device), "hnet"
    if arm_name == "hnet_atdc_3to1":
        return HNetHIRPA(cfg, use_bit_features=False, target_ratio=3.0).to(device), "hnet"
    if arm_name == "sn_hirpa_no_bits":
        return (
            SurprisalNativeHIRPA(
                cfg,
                byte_dimension=byte_dimension,
                max_chunk_len=max_chunk_len,
                surprisal_margin=surprisal_margin,
                use_bit_features=False,
            ).to(device),
            "sn",
        )
    if arm_name == "sn_hirpa_bits":
        return (
            SurprisalNativeHIRPA(
                cfg,
                byte_dimension=byte_dimension,
                max_chunk_len=max_chunk_len,
                surprisal_margin=surprisal_margin,
                use_bit_features=True,
            ).to(device),
            "sn",
        )
    raise ValueError(f"Unknown arm: {arm_name!r}")


def _pad_token_sequences(
    sequences: list[tuple[list[int], int]], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(seq) for seq, _ in sequences)
    batch_size = len(sequences)
    input_ids = torch.full((batch_size, max_len - 1), RoleTokenIDs.PAD, dtype=torch.long)
    target_ids = torch.full((batch_size, max_len - 1), RoleTokenIDs.PAD, dtype=torch.long)
    loss_mask = torch.zeros((batch_size, max_len - 1), dtype=torch.bool)
    for row_index, (seq, target_start) in enumerate(sequences):
        length = len(seq) - 1
        input_ids[row_index, :length] = torch.tensor(seq[:-1], dtype=torch.long)
        target_ids[row_index, :length] = torch.tensor(seq[1:], dtype=torch.long)
        loss_mask[row_index, max(0, target_start - 1) : length] = True
    return input_ids.to(device), target_ids.to(device), loss_mask.to(device)


def _pad_text_pairs(
    tokenizer: ProtectedByteSubwordTokenizer,
    pairs: list[tuple[str, str]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    encoded = [
        (tokenizer.encode(prompt) + tokenizer.encode(answer), len(tokenizer.encode(prompt)))
        for prompt, answer in pairs
    ]
    return _pad_token_sequences(encoded, device)


def _masked_ce(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    per_token = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
    ).view_as(targets)
    mask_float = mask.to(per_token.dtype)
    return (per_token * mask_float).sum() / mask_float.sum().clamp_min(1.0)


def _forward_and_loss(
    model: torch.nn.Module,
    kind: str,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    progress: float,
    byte_pc_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if kind == "hirpa":
        logits, aux = model(input_ids, return_aux=True)
        loss = _masked_ce(logits, target_ids, loss_mask) + 0.01 * aux["surprise_loss"]
        return loss, aux
    if kind == "hnet":
        current_ratio = 1.0 + progress * (3.0 - 1.0)
        logits, aux = model(input_ids, return_aux=True, current_target_ratio=current_ratio)
        loss = (
            _masked_ce(logits, target_ids, loss_mask)
            + 0.01 * aux["surprise_loss"]
            + 0.03 * aux["ratio_loss"]
        )
        return loss, aux
    logits, aux = model(input_ids, return_aux=True)
    loss = _masked_ce(logits, target_ids, loss_mask) + byte_pc_weight * aux["byte_pc_loss"]
    return loss, aux


def _eval_nonce_length(
    model: torch.nn.Module,
    kind: str,
    tokenizer: ProtectedByteSubwordTokenizer,
    distractor_chars: int,
    eval_count: int,
    seed: int,
    device: torch.device,
    batch_size: int = 16,
) -> tuple[float, float, float, float, float]:
    rng = random.Random(seed)
    examples = [
        make_nonce_fact_example(rng, distractor_chars=distractor_chars) for _ in range(eval_count)
    ]
    model.eval()
    losses: list[float] = []
    hits: list[float] = []
    ratios: list[float] = []
    overflows: list[float] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.monotonic()
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            pairs = [(ex.prompt, ex.target) for ex in batch]
            input_ids, target_ids, loss_mask = _pad_text_pairs(tokenizer, pairs, device)
            logits, aux = model(input_ids, return_aux=True)
            ratios.append(float(aux.get("compression_ratio", logits.new_ones(())).item()))
            overflows.append(float(aux.get("overflow_fraction", logits.new_zeros(())).item()))
            per_token = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1), reduction="none"
            ).view_as(target_ids)
            preds = logits.argmax(dim=-1)
            for row_index in range(len(batch)):
                mask = loss_mask[row_index]
                losses.append(float(per_token[row_index][mask].mean().item()))
                hits.append(
                    float((preds[row_index][mask] == target_ids[row_index][mask]).all().item())
                )
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.monotonic() - start_time) * 1000.0
    model.train()
    return (
        sum(losses) / max(1, len(losses)),
        sum(hits) / max(1, len(hits)),
        sum(ratios) / max(1, len(ratios)),
        sum(overflows) / max(1, len(overflows)),
        elapsed_ms,
    )


def run_nonce_probe(
    arm_name: str,
    steps: int,
    batch_size: int,
    dimension: int,
    byte_dimension: int,
    eval_count: int,
    seed: int,
    device: torch.device,
    max_chunk_len: int = 4,
    surprisal_margin: float = 0.0,
    byte_pc_weight: float = 0.05,
) -> dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = ProtectedByteSubwordTokenizer()
    model, kind = _build_arm(
        arm_name, tokenizer.vocab_size, dimension, byte_dimension, device,
        max_chunk_len=max_chunk_len, surprisal_margin=surprisal_margin,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)

    start_time = time.monotonic()
    curriculum_steps = max(1, steps // 2)
    last_aux: dict[str, torch.Tensor] = {}
    for step_index in range(steps):
        progress = min(1.0, float(step_index) / float(curriculum_steps))
        max_dist = int(64 + progress * (512 - 64))
        batch = [
            make_nonce_fact_example(rng, distractor_chars=rng.randint(32, max_dist))
            for _ in range(batch_size)
        ]
        input_ids, target_ids, loss_mask = _pad_text_pairs(
            tokenizer, [(ex.prompt, ex.target) for ex in batch], device
        )
        optimizer.zero_grad(set_to_none=True)
        loss, last_aux = _forward_and_loss(
            model, kind, input_ids, target_ids, loss_mask, progress,
            byte_pc_weight=byte_pc_weight,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    elapsed = time.monotonic() - start_time
    result: dict[str, object] = {
        "experiment": "sn_nonce_probe",
        "arm": arm_name,
        "seed": seed,
        "params": model.parameter_count(),
        "train_seconds": round(elapsed, 2),
        "last_skip_gate": round(
            float(last_aux["local_skip_gate"].item()) if "local_skip_gate" in last_aux else 0.0, 4
        ),
    }
    if hasattr(model, "bit_gate") and model.bit_gate is not None:
        result["bit_gate_tanh"] = round(float(torch.tanh(model.bit_gate).item()), 4)
    for length in (128, 512, 1024, 2048):
        loss_val, exact_val, ratio_val, overflow_val, eval_ms = _eval_nonce_length(
            model,
            kind=kind,
            tokenizer=tokenizer,
            distractor_chars=length,
            eval_count=eval_count,
            seed=seed + 10000 + length,
            device=device,
        )
        result[f"loss_{length}B"] = round(loss_val, 4)
        result[f"exact_{length}B"] = round(exact_val, 4)
        result[f"ratio_{length}B"] = round(ratio_val, 3)
        if overflow_val > 0.0:
            result[f"overflow_{length}B"] = round(overflow_val, 4)
        result[f"eval_ms_{length}B"] = round(eval_ms, 1)
    return result


def _make_binary_flag_example(rng: random.Random) -> tuple[list[int], int]:
    return make_bitfield_flag_example(rng).as_supervised_sequence()


def _sample_mixed_example(
    tokenizer: ProtectedByteSubwordTokenizer, rng: random.Random, domain: str | None = None
) -> tuple[list[int], int]:
    chosen = domain or rng.choice(("english", "korean", "code", "binary_flag"))
    if chosen == "binary_flag":
        return _make_binary_flag_example(rng)
    pool = {
        "english": _ENGLISH_SNIPPETS,
        "korean": _KOREAN_SNIPPETS,
        "code": _CODE_SNIPPETS,
    }[chosen]
    tokens = tokenizer.encode(rng.choice(pool))
    return tokens, 1


def _eval_mixed_domain(
    model: torch.nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    domain: str,
    eval_count: int,
    seed: int,
    device: torch.device,
) -> tuple[float, float]:
    rng = random.Random(seed)
    examples = [_sample_mixed_example(tokenizer, rng, domain=domain) for _ in range(eval_count)]
    model.eval()
    losses: list[float] = []
    exact_hits: list[float] = []
    with torch.no_grad():
        for start in range(0, len(examples), 16):
            batch = examples[start : start + 16]
            input_ids, target_ids, loss_mask = _pad_token_sequences(batch, device)
            logits = model(input_ids)
            per_token = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1), reduction="none"
            ).view_as(target_ids)
            preds = logits.argmax(dim=-1)
            for row_index in range(len(batch)):
                mask = loss_mask[row_index]
                losses.append(float(per_token[row_index][mask].mean().item()) / math.log(2.0))
                exact_hits.append(
                    float((preds[row_index][mask] == target_ids[row_index][mask]).all().item())
                )
    model.train()
    return sum(losses) / max(1, len(losses)), sum(exact_hits) / max(1, len(exact_hits))


def run_mixed_probe(
    arm_name: str,
    steps: int,
    batch_size: int,
    dimension: int,
    byte_dimension: int,
    eval_count: int,
    seed: int,
    device: torch.device,
    max_chunk_len: int = 4,
    surprisal_margin: float = 0.0,
    byte_pc_weight: float = 0.05,
) -> dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = ProtectedByteSubwordTokenizer()
    model, kind = _build_arm(
        arm_name, tokenizer.vocab_size, dimension, byte_dimension, device,
        max_chunk_len=max_chunk_len, surprisal_margin=surprisal_margin,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)

    start_time = time.monotonic()
    curriculum_steps = max(1, steps // 2)
    last_aux: dict[str, torch.Tensor] = {}
    for step_index in range(steps):
        progress = min(1.0, float(step_index) / float(curriculum_steps))
        batch = [_sample_mixed_example(tokenizer, rng) for _ in range(batch_size)]
        input_ids, target_ids, loss_mask = _pad_token_sequences(batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss, last_aux = _forward_and_loss(
            model, kind, input_ids, target_ids, loss_mask, progress,
            byte_pc_weight=byte_pc_weight,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    elapsed = time.monotonic() - start_time
    result: dict[str, object] = {
        "experiment": "sn_mixed_byte_binary",
        "arm": arm_name,
        "seed": seed,
        "params": model.parameter_count(),
        "train_seconds": round(elapsed, 2),
        "last_ratio": round(
            float(last_aux["compression_ratio"].item()) if "compression_ratio" in last_aux else 1.0,
            3,
        ),
    }
    if hasattr(model, "bit_gate") and model.bit_gate is not None:
        result["bit_gate_tanh"] = round(float(torch.tanh(model.bit_gate).item()), 4)
    for domain in ("english", "korean", "code", "binary_flag"):
        bpb, exact = _eval_mixed_domain(
            model, tokenizer, domain, eval_count, seed + 20000, device
        )
        result[f"{domain}_bpb"] = round(bpb, 4)
        if domain == "binary_flag":
            result["binary_flag_acc"] = round(exact, 4)
    return result


def _eval_arch_family(
    model: torch.nn.Module,
    family: str,
    eval_count: int,
    seed: int,
    device: torch.device,
) -> tuple[float, float]:
    rng = random.Random(seed)
    examples = [
        sample_byte_architecture_example(rng, family=family).as_supervised_sequence()
        for _ in range(eval_count)
    ]
    model.eval()
    losses: list[float] = []
    exact_hits: list[float] = []
    with torch.no_grad():
        for start in range(0, len(examples), 16):
            batch = examples[start : start + 16]
            input_ids, target_ids, loss_mask = _pad_token_sequences(batch, device)
            logits = model(input_ids)
            per_token = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1), reduction="none"
            ).view_as(target_ids)
            preds = logits.argmax(dim=-1)
            for row_index in range(len(batch)):
                mask = loss_mask[row_index]
                losses.append(float(per_token[row_index][mask].mean().item()))
                exact_hits.append(
                    float((preds[row_index][mask] == target_ids[row_index][mask]).all().item())
                )
    model.train()
    return sum(losses) / max(1, len(losses)), sum(exact_hits) / max(1, len(exact_hits))


def run_arch_probe(
    arm_name: str,
    steps: int,
    batch_size: int,
    dimension: int,
    byte_dimension: int,
    eval_count: int,
    seed: int,
    device: torch.device,
    max_chunk_len: int = 4,
    surprisal_margin: float = 0.0,
    byte_pc_weight: float = 0.05,
    checkpoint_dir: str = "",
    hf_repo: str = "",
) -> dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = ProtectedByteSubwordTokenizer()
    model, kind = _build_arm(
        arm_name, tokenizer.vocab_size, dimension, byte_dimension, device,
        max_chunk_len=max_chunk_len, surprisal_margin=surprisal_margin,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)

    start_time = time.monotonic()
    curriculum_steps = max(1, steps // 2)
    for step_index in range(steps):
        progress = min(1.0, float(step_index) / float(curriculum_steps))
        batch = [
            sample_byte_architecture_example(rng).as_supervised_sequence()
            for _ in range(batch_size)
        ]
        input_ids, target_ids, loss_mask = _pad_token_sequences(batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss, _aux = _forward_and_loss(
            model, kind, input_ids, target_ids, loss_mask, progress,
            byte_pc_weight=byte_pc_weight,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    elapsed = time.monotonic() - start_time
    result: dict[str, object] = {
        "experiment": "byte_architecture_probe",
        "arm": arm_name,
        "seed": seed,
        "params": model.parameter_count(),
        "train_seconds": round(elapsed, 2),
    }
    if hasattr(model, "bit_gate") and model.bit_gate is not None:
        result["bit_gate_tanh"] = round(float(torch.tanh(model.bit_gate).item()), 4)
    for family in ("endian_uint16", "bitfield_flag", "checksum_xor", "struct_field_slice"):
        family_loss, family_exact = _eval_arch_family(
            model, family, eval_count, seed + 30000, device
        )
        result[f"{family}_loss"] = round(family_loss, 4)
        result[f"{family}_acc"] = round(family_exact, 4)
    if checkpoint_dir:
        saved_path = save_cognitive_checkpoint(
            model, f"{checkpoint_dir}/{arm_name}_seed{seed}", metadata=result
        )
        result["checkpoint_path"] = str(saved_path)
        if hf_repo:
            result["hf_url"] = upload_checkpoint_to_hf(saved_path, hf_repo)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="nonce,mixed")
    parser.add_argument("--nonce-steps", type=int, default=800)
    parser.add_argument("--mixed-steps", type=int, default=600)
    parser.add_argument("--arch-steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dimension", type=int, default=256)
    parser.add_argument("--byte-dimension", type=int, default=96)
    parser.add_argument("--max-chunk-len", type=int, default=4)
    parser.add_argument("--surprisal-margin", type=float, default=0.0)
    parser.add_argument("--byte-pc-weight", type=float, default=0.05)
    parser.add_argument("--eval-count", type=int, default=128)
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--checkpoint-dir", default="")
    parser.add_argument("--hf-repo", default="")
    parser.add_argument(
        "--arms",
        default="hirpa_v2_3to1_subword,hnet_atdc_3to1_bits,sn_hirpa_no_bits,sn_hirpa_bits",
    )
    parser.add_argument("--device", default="auto")
    arguments = parser.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if arguments.device == "auto"
        else arguments.device
    )
    suites = {item.strip() for item in arguments.suite.split(",") if item.strip()}
    seeds = [int(value) for value in arguments.seeds.split(",") if value.strip()]
    arms = [value.strip() for value in arguments.arms.split(",") if value.strip()]

    for seed in seeds:
        for arm in arms:
            if "nonce" in suites:
                print(
                    json.dumps(
                        run_nonce_probe(
                            arm_name=arm,
                            steps=arguments.nonce_steps,
                            batch_size=arguments.batch_size,
                            dimension=arguments.dimension,
                            byte_dimension=arguments.byte_dimension,
                            eval_count=arguments.eval_count,
                            seed=seed,
                            device=device,
                            max_chunk_len=arguments.max_chunk_len,
                            surprisal_margin=arguments.surprisal_margin,
                            byte_pc_weight=arguments.byte_pc_weight,
                        )
                    ),
                    flush=True,
                )
            if "mixed" in suites:
                print(
                    json.dumps(
                        run_mixed_probe(
                            arm_name=arm,
                            steps=arguments.mixed_steps,
                            batch_size=arguments.batch_size,
                            dimension=arguments.dimension,
                            byte_dimension=arguments.byte_dimension,
                            eval_count=arguments.eval_count,
                            seed=seed,
                            device=device,
                            max_chunk_len=arguments.max_chunk_len,
                            surprisal_margin=arguments.surprisal_margin,
                            byte_pc_weight=arguments.byte_pc_weight,
                        )
                    ),
                    flush=True,
                )
            if "arch" in suites:
                print(
                    json.dumps(
                        run_arch_probe(
                            arm_name=arm,
                            steps=arguments.arch_steps,
                            batch_size=arguments.batch_size,
                            dimension=arguments.dimension,
                            byte_dimension=arguments.byte_dimension,
                            eval_count=arguments.eval_count,
                            seed=seed,
                            device=device,
                            max_chunk_len=arguments.max_chunk_len,
                            surprisal_margin=arguments.surprisal_margin,
                            byte_pc_weight=arguments.byte_pc_weight,
                            checkpoint_dir=arguments.checkpoint_dir,
                            hf_repo=arguments.hf_repo,
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
