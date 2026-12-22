"""Experiment suite: (1) Cross-Surface LeJEPA+SIGReg Logic Transfer & (2) High-Power Nonce Retention.

Experiment 1 — Language-Agnostic Logic Transfer:
  - Trains on `symbolic` + `english` across all 3 logic families, PLUS
    `korean` ONLY on `state_vm` & `transitivity` (so Hangul byte embeddings
    are not cold/random, while `causal_do` in Korean is 100% HELD OUT!).
  - Evaluates exact-match on 128 OOD-variable examples per split:
      * sym_ood (seen surface, unseen vars)
      * en_ood (seen surface, unseen vars)
      * ko_seen_families_ood (Korean seen families, unseen vars)
      * ko_unseen_causal_do (Korean HELD-OUT logic family + unseen vars!)
      * cosine_sym_en / cosine_sym_ko_causal (latent alignment check!)
  - Compares `CE only` vs `CE + LeJEPA + SIGReg (lamb=0.02)` on BOTH
    `hirpa_v2_3to1_subword` and `hirpa_v2_pure_dn_patch` (`FA=0`).

Experiment 2 — High-Power Long-Range Nonce Retention (length extrapolation):
  - Trains on distractor length randomly sampled in [64, 512].
  - Evaluates 128 held-out examples each at 128B, 512B, and 1024B across 2 seeds.
  - Compares `hirpa_v2_3to1_subword`, `hirpa_v2_pure_dn_patch`,
    `b_dn_hc1_subword`, and `b_swa_hc1_patch`.
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core import (
    HIRPAv2,
    HybridCognitiveCore,
    ProtectedByteSubwordTokenizer,
    local_probe_config,
)
from src.torch_hirpa.cognitive_core.benchmarks import (
    encode_supervised_example,
    make_nonce_fact_example,
)
from src.torch_hirpa.cognitive_core.frontend import RoleTokenIDs
from src.torch_hirpa.cognitive_core.jepa import (
    LeJEPAAlignmentLoss,
    pool_last_valid_latent,
)
from src.torch_hirpa.cognitive_core.logic_tasks import (
    IsomorphicLogicExample,
    build_isomorphic_logic_dataset,
)


def _build_model(arm_name: str, vocab_size: int, dimension: int, device: torch.device):
    if arm_name == "hirpa_v2_3to1_subword":
        cfg = local_probe_config(
            local_mixer="deltanet", frontend="subword", vocab_size=vocab_size,
            model_dimension=dimension, physical_layer_count=4, repeat_passes=2,
            macro_slot_count=4, control_bus_dimension=max(16, dimension // 2),
            full_attention_interval=4,
        )
        return HIRPAv2(cfg).to(device), True
    if arm_name == "hirpa_v2_pure_dn_patch":
        cfg = local_probe_config(
            local_mixer="deltanet", frontend="byte_patch", vocab_size=vocab_size,
            model_dimension=dimension, physical_layer_count=4, repeat_passes=2,
            macro_slot_count=4, control_bus_dimension=max(16, dimension // 2),
            full_attention_interval=0,
        )
        return HIRPAv2(cfg).to(device), True
    if arm_name == "b_dn_hc1_subword":
        cfg = local_probe_config(
            local_mixer="deltanet", frontend="subword", vocab_size=vocab_size,
            model_dimension=dimension, physical_layer_count=4, repeat_passes=2,
            hyper_connection_lanes=1, full_attention_interval=4,
        )
        return HybridCognitiveCore(cfg).to(device), False
    if arm_name == "b_dn_hc1_pure_dn":
        cfg = local_probe_config(
            local_mixer="deltanet", frontend="subword", vocab_size=vocab_size,
            model_dimension=dimension, physical_layer_count=4, repeat_passes=2,
            hyper_connection_lanes=1, full_attention_interval=0,
        )
        return HybridCognitiveCore(cfg).to(device), False
    if arm_name == "b_swa_hc1_patch":
        cfg = local_probe_config(
            local_mixer="swa", frontend="byte_patch", vocab_size=vocab_size,
            model_dimension=dimension, physical_layer_count=4, repeat_passes=2,
            hyper_connection_lanes=1, full_attention_interval=4,
        )
        return HybridCognitiveCore(cfg).to(device), False
    raise ValueError(f"Unknown arm: {arm_name}")


def _pad_prompts(
    prompt_sequences: list[list[int]], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(seq) for seq in prompt_sequences)
    input_ids = torch.full((len(prompt_sequences), max_len), RoleTokenIDs.PAD, dtype=torch.long)
    pad_mask = torch.zeros((len(prompt_sequences), max_len), dtype=torch.bool)
    for row_index, seq in enumerate(prompt_sequences):
        input_ids[row_index, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        pad_mask[row_index, : len(seq)] = True
    return input_ids.to(device), pad_mask.to(device)


def _pad_supervised(
    tokenizer: ProtectedByteSubwordTokenizer,
    pairs: list[tuple[str, str]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    encoded: list[tuple[list[int], int]] = []
    for prompt, answer in pairs:
        prompt_ids = tokenizer.encode(prompt)
        answer_ids = tokenizer.encode(answer)
        encoded.append((prompt_ids + answer_ids, len(prompt_ids)))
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


def _masked_ce(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    per_token = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
    ).view_as(targets)
    mask_float = mask.to(per_token.dtype)
    return (per_token * mask_float).sum() / mask_float.sum().clamp_min(1.0)


def _forward_hidden_any(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    decoupled_mid: bool = False,
) -> torch.Tensor:
    if isinstance(model, HIRPAv2):
        hidden, _local, aux = model.forward_hidden(
            input_ids, return_mid_hidden=decoupled_mid
        )
        if decoupled_mid and "mid_hidden" in aux:
            return aux["mid_hidden"]
        return hidden
    assert isinstance(model, HybridCognitiveCore)
    hidden, _local = model.forward_hidden(input_ids, return_mid_hidden=decoupled_mid)
    return hidden


def _eval_logic_split(
    model: torch.nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    examples: list[IsomorphicLogicExample],
    surface: str,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[float, float]:
    model.eval()
    losses: list[float] = []
    exact_hits: list[float] = []
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            pairs = [(ex.prompt_for_surface(surface), ex.answer) for ex in batch]
            input_ids, target_ids, loss_mask = _pad_supervised(tokenizer, pairs, device)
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


def _strip_answer_tag(prompt: str) -> str:
    return prompt[:-len("<answer>")] if prompt.endswith("<answer>") else prompt


def _pool_prompt_mean(hidden_states: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
    weights = pad_mask.to(hidden_states.dtype).unsqueeze(-1)
    return (hidden_states * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def _eval_cosine_alignment(
    model: torch.nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    examples: list[IsomorphicLogicExample],
    surface_a: str,
    surface_b: str,
    device: torch.device,
    decoupled_mid: bool = False,
) -> tuple[float, float]:
    model.eval()
    matched_scores: list[float] = []
    mismatched_scores: list[float] = []
    with torch.no_grad():
        for start in range(0, len(examples), 32):
            batch = examples[start : start + 32]
            if len(batch) < 2:
                continue
            ids_a, mask_a = _pad_prompts(
                [tokenizer.encode(_strip_answer_tag(ex.prompt_for_surface(surface_a))) for ex in batch],
                device,
            )
            ids_b, mask_b = _pad_prompts(
                [tokenizer.encode(_strip_answer_tag(ex.prompt_for_surface(surface_b))) for ex in batch],
                device,
            )
            lat_a = _pool_prompt_mean(
                _forward_hidden_any(model, ids_a, decoupled_mid=decoupled_mid), mask_a
            )
            lat_b = _pool_prompt_mean(
                _forward_hidden_any(model, ids_b, decoupled_mid=decoupled_mid), mask_b
            )
            matched = F.cosine_similarity(lat_a, lat_b, dim=-1)
            mismatched = F.cosine_similarity(lat_a, torch.roll(lat_b, shifts=1, dims=0), dim=-1)
            matched_scores.extend(matched.detach().cpu().tolist())
            mismatched_scores.extend(mismatched.detach().cpu().tolist())
    model.train()
    mean_matched = sum(matched_scores) / max(1, len(matched_scores))
    mean_gap = mean_matched - (sum(mismatched_scores) / max(1, len(mismatched_scores)))
    return mean_matched, mean_gap


def run_jepa_experiment(
    arm_name: str,
    use_jepa: bool,
    steps: int,
    batch_size: int,
    dimension: int,
    device: torch.device,
    seed: int,
    eval_count: int = 128,
    jepa_weight: float = 1.0,
) -> dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = ProtectedByteSubwordTokenizer()
    model, has_fep = _build_model(arm_name, tokenizer.vocab_size, dimension, device)
    jepa_loss_fn = (
        LeJEPAAlignmentLoss(model_dimension=dimension, projection_dimension=64, lamb=0.02).to(device)
        if use_jepa
        else None
    )
    params = list(model.parameters()) + (
        list(jepa_loss_fn.parameters()) if jepa_loss_fn is not None else []
    )
    optimizer = torch.optim.AdamW(params, lr=2e-3, weight_decay=0.01)

    train_pool = build_isomorphic_logic_dataset(count_per_family=256, seed=seed, ood=False)
    ood_all = build_isomorphic_logic_dataset(count_per_family=eval_count, seed=seed + 777, ood=True)
    ood_seen_fams = [ex for ex in ood_all if ex.family != "causal_do"][:eval_count]
    ood_causal_do = [ex for ex in ood_all if ex.family == "causal_do"][:eval_count]
    ood_eval = ood_all[:eval_count]

    start_time = time.monotonic()
    last_jepa = 0.0
    last_inv = 0.0
    last_sigreg = 0.0
    jepa_warmup_steps = max(1, steps // 3)
    for step_index in range(steps):
        batch = [rng.choice(train_pool) for _ in range(batch_size)]
        # Supervised views: symbolic + english for all families; Korean ONLY for
        # state_vm & transitivity (`causal_do` in Korean stays 100% held out).
        supervised_pairs: list[tuple[str, str]] = []
        for ex in batch:
            supervised_pairs.append((ex.symbolic_prompt, ex.answer))
            supervised_pairs.append((ex.english_prompt, ex.answer))
            if ex.family != "causal_do":
                supervised_pairs.append((ex.korean_prompt, ex.answer))

        input_ids, target_ids, loss_mask = _pad_supervised(tokenizer, supervised_pairs, device)
        optimizer.zero_grad(set_to_none=True)
        if has_fep:
            logits, aux = model(input_ids, return_aux=True)
            loss = _masked_ce(logits, target_ids, loss_mask) + 0.01 * aux["surprise_loss"]
        else:
            logits = model(input_ids)
            loss = _masked_ce(logits, target_ids, loss_mask)

        if jepa_loss_fn is not None:
            # Decoupled mid-pass JEPA alignment with linear warmup so CE
            # stabilizes before latent geometry pressure ramps in.
            ramp = min(1.0, float(step_index + 1) / float(jepa_warmup_steps))
            sym_ids, sym_mask = _pad_prompts(
                [tokenizer.encode(_strip_answer_tag(ex.symbolic_prompt)) for ex in batch], device
            )
            en_ids, en_mask = _pad_prompts(
                [tokenizer.encode(_strip_answer_tag(ex.english_prompt)) for ex in batch], device
            )
            lat_sym = _pool_prompt_mean(
                _forward_hidden_any(model, sym_ids, decoupled_mid=True), sym_mask
            )
            lat_en = _pool_prompt_mean(
                _forward_hidden_any(model, en_ids, decoupled_mid=True), en_mask
            )
            lejepa_loss, inv_loss, reg_loss = jepa_loss_fn(torch.stack([lat_sym, lat_en], dim=0))

            seen_ko = [ex for ex in batch if ex.family != "causal_do"]
            if len(seen_ko) >= 2:
                ko_sym_ids, ko_sym_mask = _pad_prompts(
                    [tokenizer.encode(_strip_answer_tag(ex.symbolic_prompt)) for ex in seen_ko], device
                )
                ko_ids, ko_mask = _pad_prompts(
                    [tokenizer.encode(_strip_answer_tag(ex.korean_prompt)) for ex in seen_ko], device
                )
                lat_ks = _pool_prompt_mean(
                    _forward_hidden_any(model, ko_sym_ids, decoupled_mid=True), ko_sym_mask
                )
                lat_ko = _pool_prompt_mean(
                    _forward_hidden_any(model, ko_ids, decoupled_mid=True), ko_mask
                )
                lejepa_ko, inv_ko, reg_ko = jepa_loss_fn(torch.stack([lat_ks, lat_ko], dim=0))
                lejepa_loss = 0.5 * (lejepa_loss + lejepa_ko)
                inv_loss = 0.5 * (inv_loss + inv_ko)
                reg_loss = 0.5 * (reg_loss + reg_ko)
            loss = loss + (jepa_weight * ramp) * lejepa_loss
            last_jepa = float(lejepa_loss.item())
            last_inv = float(inv_loss.item())
            last_sigreg = float(reg_loss.item())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()

    elapsed = time.monotonic() - start_time
    sym_loss, sym_acc = _eval_logic_split(model, tokenizer, ood_eval, "symbolic", device)
    en_loss, en_acc = _eval_logic_split(model, tokenizer, ood_eval, "english", device)
    ko_seen_loss, ko_seen_acc = _eval_logic_split(model, tokenizer, ood_seen_fams, "korean", device)
    ko_zs_loss, ko_zs_acc = _eval_logic_split(model, tokenizer, ood_causal_do, "korean", device)
    cos_sym_en, cos_gap_sym_en = _eval_cosine_alignment(
        model, tokenizer, ood_eval[:64], "symbolic", "english", device, decoupled_mid=True
    )
    cos_sym_ko_zs, cos_gap_sym_ko_zs = _eval_cosine_alignment(
        model, tokenizer, ood_causal_do[:64], "symbolic", "korean", device, decoupled_mid=True
    )
    return {
        "experiment": "jepa_cross_surface",
        "arm": arm_name,
        "use_jepa": use_jepa,
        "seed": seed,
        "seconds": round(elapsed, 2),
        "last_jepa_loss": round(last_jepa, 4),
        "last_inv_loss": round(last_inv, 4),
        "last_sigreg_loss": round(last_sigreg, 4),
        "sym_ood_acc": round(sym_acc, 4),
        "en_ood_acc": round(en_acc, 4),
        "ko_seen_ood_acc": round(ko_seen_acc, 4),
        "ko_unseen_causal_do_acc": round(ko_zs_acc, 4),
        "ko_unseen_causal_do_loss": round(ko_zs_loss, 4),
        "sym_ood_loss": round(sym_loss, 4),
        "en_ood_loss": round(en_loss, 4),
        "ko_seen_ood_loss": round(ko_seen_loss, 4),
        "cos_sym_en": round(cos_sym_en, 4),
        "cos_gap_sym_en": round(cos_gap_sym_en, 4),
        "cos_sym_ko_unseen_causal": round(cos_sym_ko_zs, 4),
        "cos_gap_sym_ko_unseen_causal": round(cos_gap_sym_ko_zs, 4),
    }


def _eval_nonce_length(
    model: torch.nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    distractor_chars: int,
    eval_count: int,
    seed: int,
    device: torch.device,
    batch_size: int = 16,
) -> tuple[float, float]:
    rng = random.Random(seed)
    examples = [make_nonce_fact_example(rng, distractor_chars=distractor_chars) for _ in range(eval_count)]
    model.eval()
    losses: list[float] = []
    hits: list[float] = []
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            pairs = [(ex.prompt, ex.target) for ex in batch]
            input_ids, target_ids, loss_mask = _pad_supervised(tokenizer, pairs, device)
            logits = model(input_ids)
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
    model.train()
    return sum(losses) / max(1, len(losses)), sum(hits) / max(1, len(hits))


def run_nonce_experiment(
    arm_name: str,
    steps: int,
    batch_size: int,
    dimension: int,
    device: torch.device,
    seed: int,
    eval_count: int = 128,
) -> dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = ProtectedByteSubwordTokenizer()
    model, has_fep = _build_model(arm_name, tokenizer.vocab_size, dimension, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)

    start_time = time.monotonic()
    for step in range(steps):
        # Smooth curriculum across [64, 512] so model learns copying across varying distances.
        progress = min(1.0, step / max(1, steps // 2))
        max_dist = int(64 + progress * (512 - 64))
        batch = [
            make_nonce_fact_example(rng, distractor_chars=rng.randint(32, max_dist))
            for _ in range(batch_size)
        ]
        pairs = [(ex.prompt, ex.target) for ex in batch]
        input_ids, target_ids, loss_mask = _pad_supervised(tokenizer, pairs, device)
        optimizer.zero_grad(set_to_none=True)
        if has_fep:
            logits, aux = model(input_ids, return_aux=True)
            loss = _masked_ce(logits, target_ids, loss_mask) + 0.01 * aux["surprise_loss"]
        else:
            logits = model(input_ids)
            loss = _masked_ce(logits, target_ids, loss_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    elapsed = time.monotonic() - start_time
    result: dict[str, object] = {
        "experiment": "nonce_extrapolation",
        "arm": arm_name,
        "seed": seed,
        "params": model.parameter_count(),
        "seconds": round(elapsed, 2),
    }
    for length in (128, 512, 1024):
        loss_val, exact_val = _eval_nonce_length(
            model, tokenizer, distractor_chars=length,
            eval_count=eval_count, seed=seed + 10000 + length, device=device,
        )
        result[f"loss_{length}B"] = round(loss_val, 4)
        result[f"exact_{length}B"] = round(exact_val, 4)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jepa-steps", type=int, default=500)
    parser.add_argument("--nonce-steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dimension", type=int, default=256)
    parser.add_argument("--eval-count", type=int, default=128)
    parser.add_argument("--seeds", default="42,43")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--jepa-weight", type=float, default=0.25)
    parser.add_argument("--jepa-arms", default="hirpa_v2_3to1_subword,hirpa_v2_pure_dn_patch")
    parser.add_argument(
        "--nonce-arms",
        default="hirpa_v2_3to1_subword,hirpa_v2_pure_dn_patch,b_dn_hc1_subword,b_swa_hc1_patch",
    )
    parser.add_argument("--skip-jepa", action="store_true")
    parser.add_argument("--skip-nonce", action="store_true")
    arguments = parser.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if arguments.device == "auto"
        else arguments.device
    )
    seeds = [int(s) for s in arguments.seeds.split(",") if s.strip()]
    jepa_arms = [a.strip() for a in arguments.jepa_arms.split(",") if a.strip()]
    nonce_arms = [a.strip() for a in arguments.nonce_arms.split(",") if a.strip()]

    if not arguments.skip_jepa:
        for arm in jepa_arms:
            for use_jepa in (False, True):
                row = run_jepa_experiment(
                    arm_name=arm,
                    use_jepa=use_jepa,
                    steps=arguments.jepa_steps,
                    batch_size=arguments.batch_size,
                    dimension=arguments.dimension,
                    device=device,
                    seed=seeds[0],
                    eval_count=arguments.eval_count,
                    jepa_weight=arguments.jepa_weight,
                )
                print(json.dumps(row), flush=True)

    if not arguments.skip_nonce:
        for seed in seeds:
            for arm in nonce_arms:
                row = run_nonce_experiment(
                    arm_name=arm,
                    steps=arguments.nonce_steps,
                    batch_size=arguments.batch_size,
                    dimension=arguments.dimension,
                    device=device,
                    seed=seed,
                    eval_count=arguments.eval_count,
                )
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
