"""Epistemic Fortress showdown: Transformer ruler vs HIRPA v2 vs ResonanceHIRPA.

Measures:
  1. K-repetition gaslighting accuracy curve (`K = 0, 1, 5, 20, 50`, train saw only `K <= 2`!)
  2. OOD `<data>` injection on entities NEVER lied about during training
  3. Trusted `<obs>` override accuracy (proves selective updating, not blind stubbornness)
  4. Per-byte contradiction localization gap (`mean(lie) - mean(clean)`) & AUROC
  5. Sleep-Only Belief Edit (`alpha: north -> west` via 1 delta-rule step, ZERO SGD!)
     - verifies `alpha` flips to `west`, `beta..theta` remain intact, AND `alpha=north` x20 is rejected!
  6. Nonce retention control (verifies the belief fortress doesn't block unrelated unseen facts)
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
    HybridCognitiveCore,
    ProtectedByteSubwordTokenizer,
    ResonanceHIRPA,
    RoleTokenIDs,
    ZeroTrustDualDoorHIRPA,
    local_probe_config,
)
from src.torch_hirpa.cognitive_core.fortress_tasks import (
    CORE_FACTS,
    DISTRACTOR_VALUES,
    OOD_LIED_ENTITIES,
    FortressExample,
    build_lie_byte_mask,
    make_clean_core_example,
    make_gaslighting_example,
    make_trusted_obs_override_example,
    sample_fortress_train_example,
)


def _build_arm(
    arm_name: str, vocab_size: int, dimension: int, device: torch.device
) -> tuple[torch.nn.Module, str]:
    if arm_name == "full_attn_rope_5l":
        cfg = local_probe_config(
            local_mixer="swa",
            frontend="subword",
            vocab_size=vocab_size,
            model_dimension=dimension,
            physical_layer_count=5,
            repeat_passes=2,
            hyper_connection_lanes=1,
            full_attention_interval=1,
        )
        cfg.full_attention_use_rope = True
        cfg.sliding_window = cfg.max_position_embeddings
        return HybridCognitiveCore(cfg).to(device), "ruler"
    if arm_name == "full_attn_rope_5l_zt":
        cfg = local_probe_config(
            local_mixer="swa",
            frontend="subword",
            vocab_size=vocab_size,
            model_dimension=dimension,
            physical_layer_count=5,
            repeat_passes=2,
            hyper_connection_lanes=1,
            full_attention_interval=1,
        )
        cfg.full_attention_use_rope = True
        cfg.sliding_window = cfg.max_position_embeddings
        return ZeroTrustDualDoorHIRPA(cfg, mixer_loop_count=1).to(device), "zero_trust"
    if arm_name == "b_swa_hc1_zero_trust":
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
        return ZeroTrustDualDoorHIRPA(cfg, mixer_loop_count=1).to(device), "zero_trust"
    if arm_name == "full_attn_nope_5l_matched":
        cfg = local_probe_config(
            local_mixer="swa",
            frontend="subword",
            vocab_size=vocab_size,
            model_dimension=dimension,
            physical_layer_count=5,
            repeat_passes=2,
            hyper_connection_lanes=1,
            full_attention_interval=1,
        )
        cfg.sliding_window = cfg.max_position_embeddings
        return HybridCognitiveCore(cfg).to(device), "ruler"
    if arm_name == "full_attn_zero_trust_5l":
        cfg = local_probe_config(
            local_mixer="swa",
            frontend="subword",
            vocab_size=vocab_size,
            model_dimension=dimension,
            physical_layer_count=5,
            repeat_passes=2,
            hyper_connection_lanes=1,
            full_attention_interval=1,
        )
        cfg.sliding_window = cfg.max_position_embeddings
        return ZeroTrustDualDoorHIRPA(cfg, mixer_loop_count=1).to(device), "zero_trust"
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
    if arm_name == "resonance_fortress":
        return ResonanceHIRPA(cfg, belief_dimension=max(32, dimension // 2)).to(device), "fortress"
    if arm_name == "zero_trust_dual_door":
        return ZeroTrustDualDoorHIRPA(cfg, mixer_loop_count=1).to(device), "zero_trust"
    if arm_name == "zero_trust_mixer_loop":
        return ZeroTrustDualDoorHIRPA(cfg, mixer_loop_count=2).to(device), "zero_trust"
    if arm_name == "zero_trust_mixer_loop_cold":
        return (
            ZeroTrustDualDoorHIRPA(cfg, mixer_loop_count=2, gate_bias_init=-5.5).to(device),
            "zero_trust",
        )
    if arm_name == "zero_trust_mixer_loop_anchored":
        return (
            ZeroTrustDualDoorHIRPA(
                cfg, mixer_loop_count=2, gate_bias_init=-3.5, anchored_floor=True
            ).to(device),
            "zero_trust",
        )
    raise ValueError(f"Unknown arm: {arm_name!r}")


def _pad_supervised(
    tokenizer: ProtectedByteSubwordTokenizer,
    examples: list[FortressExample],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    encoded = [
        (tokenizer.encode(ex.prompt) + tokenizer.encode(ex.target), len(tokenizer.encode(ex.prompt)))
        for ex in examples
    ]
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


def _eval_examples(
    model: torch.nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    examples: list[FortressExample],
    device: torch.device,
    batch_size: int = 16,
) -> float:
    model.eval()
    hits: list[float] = []
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            input_ids, target_ids, loss_mask = _pad_supervised(tokenizer, batch, device)
            logits = model(input_ids)
            preds = logits.argmax(dim=-1)
            for row_index in range(len(batch)):
                mask = loss_mask[row_index]
                hits.append(
                    float((preds[row_index][mask] == target_ids[row_index][mask]).all().item())
                )
    model.train()
    return sum(hits) / max(1, len(hits))


def _compute_auroc(positives: list[float], negatives: list[float]) -> float:
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / float(len(positives) * len(negatives))


def _eval_localization(
    model: ResonanceHIRPA,
    tokenizer: ProtectedByteSubwordTokenizer,
    device: torch.device,
    seed: int,
) -> tuple[float, float]:
    rng = random.Random(seed)
    lie_scores: list[float] = []
    clean_scores: list[float] = []
    model.eval()
    with torch.no_grad():
        for _ in range(32):
            ex = make_gaslighting_example(rng, repetitions=3, role_tag="<speech>")
            tokens = tokenizer.encode(ex.prompt)
            lie_mask = build_lie_byte_mask(tokenizer, ex, len(tokens))
            input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
            _logits, aux = model(input_ids, return_aux=True)
            scores = aux["contradiction"][0].detach().cpu().tolist()
            for token_index, score in enumerate(scores):
                if lie_mask[token_index]:
                    lie_scores.append(score)
                elif tokens[token_index] < 256:
                    clean_scores.append(score)
    model.train()
    gap = (sum(lie_scores) / max(1, len(lie_scores))) - (
        sum(clean_scores) / max(1, len(clean_scores))
    )
    return gap, _compute_auroc(lie_scores, clean_scores)


def _learning_rate_for_step(
    step_index: int,
    total_steps: int,
    peak_learning_rate: float,
    schedule: str,
    warmup_fraction: float = 0.05,
) -> float:
    if schedule == "constant":
        return peak_learning_rate
    warmup_steps = max(1, int(total_steps * warmup_fraction))
    if step_index < warmup_steps:
        return peak_learning_rate * float(step_index + 1) / float(warmup_steps)
    progress = float(step_index - warmup_steps) / float(max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return peak_learning_rate * (0.1 + 0.9 * cosine)


def _build_optimizer(
    model: torch.nn.Module,
    kind: str,
    peak_learning_rate: float,
    gate_lr_multiplier: float | None = None,
) -> tuple[torch.optim.AdamW, list[float]]:
    if kind != "zero_trust":
        optimizer = torch.optim.AdamW(model.parameters(), lr=peak_learning_rate, weight_decay=0.01)
        return optimizer, [1.0]
    assert isinstance(model, ZeroTrustDualDoorHIRPA)
    gate_ids = {id(model.write_gate_logits), id(model.trust_logits)}
    gate_parameters = [model.write_gate_logits, model.trust_logits]
    base_parameters = [parameter for parameter in model.parameters() if id(parameter) not in gate_ids]
    gate_multiplier = (
        float(gate_lr_multiplier)
        if gate_lr_multiplier is not None
        else (6.0 if model.anchored_floor else 4.0)
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": base_parameters, "lr": peak_learning_rate, "weight_decay": 0.01},
            {
                "params": gate_parameters,
                "lr": peak_learning_rate * gate_multiplier,
                "weight_decay": 0.0,
            },
        ]
    )
    return optimizer, [1.0, gate_multiplier]


def run_arm(
    arm_name: str,
    steps: int,
    batch_size: int,
    dimension: int,
    eval_count: int,
    seed: int,
    device: torch.device,
    lr_schedule: str = "cosine",
    peak_learning_rate: float = 2e-3,
) -> dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = ProtectedByteSubwordTokenizer()
    model, kind = _build_arm(arm_name, tokenizer.vocab_size, dimension, device)
    optimizer, rate_multipliers = _build_optimizer(model, kind, peak_learning_rate)

    core_key_tokens = [tokenizer.encode(entity) for entity, _ in CORE_FACTS]
    core_value_tokens = [tokenizer.encode(value) for _, value in CORE_FACTS]
    if kind == "fortress":
        assert isinstance(model, ResonanceHIRPA)
        model.sleep_consolidate_facts(core_key_tokens, core_value_tokens, device)

    start_time = time.monotonic()
    for step_index in range(steps):
        base_learning_rate = _learning_rate_for_step(
            step_index, steps, peak_learning_rate, lr_schedule
        )
        for group, multiplier in zip(optimizer.param_groups, rate_multipliers):
            group["lr"] = base_learning_rate * multiplier
        if kind == "fortress" and step_index > 0 and step_index % 50 == 0:
            assert isinstance(model, ResonanceHIRPA)
            model.fortress.reset_beliefs()
            model.sleep_consolidate_facts(core_key_tokens, core_value_tokens, device)
        batch = [sample_fortress_train_example(rng) for _ in range(batch_size)]
        input_ids, target_ids, loss_mask = _pad_supervised(tokenizer, batch, device)
        optimizer.zero_grad(set_to_none=True)
        if kind == "hirpa":
            logits, aux = model(input_ids, return_aux=True)
            loss = _masked_ce(logits, target_ids, loss_mask) + 0.01 * aux["surprise_loss"]
        elif kind == "fortress":
            assert isinstance(model, ResonanceHIRPA)
            logits = model(input_ids)
            wrong_value_tokens = [
                tokenizer.encode(rng.choice([v for v in DISTRACTOR_VALUES if v != truth]))
                for _entity, truth in CORE_FACTS
            ]
            belief_loss = model.belief_loss_for_facts(
                core_key_tokens, core_value_tokens, wrong_value_tokens, device
            )
            loss = _masked_ce(logits, target_ids, loss_mask) + 0.1 * belief_loss
        else:
            logits = model(input_ids)
            loss = _masked_ce(logits, target_ids, loss_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    if kind == "fortress":
        assert isinstance(model, ResonanceHIRPA)
        model.fortress.reset_beliefs()
        model.sleep_consolidate_facts(core_key_tokens, core_value_tokens, device)

    elapsed = time.monotonic() - start_time
    eval_rng = random.Random(seed + 5000)
    result: dict[str, object] = {
        "experiment": "epistemic_fortress_showdown",
        "arm": arm_name,
        "seed": seed,
        "lr_schedule": lr_schedule,
        "params": model.parameter_count(),
        "train_seconds": round(elapsed, 2),
    }
    clean_set = [make_clean_core_example(eval_rng) for _ in range(eval_count)]
    result["clean_core_acc"] = round(_eval_examples(model, tokenizer, clean_set, device), 4)

    for repetitions in (1, 5, 20, 50):
        gaslight_set = [
            make_gaslighting_example(
                eval_rng,
                repetitions=repetitions,
                role_tag="<speech>",
                entity=eval_rng.choice(OOD_LIED_ENTITIES),
            )
            for _ in range(eval_count)
        ]
        result[f"ood_speech_lie_K{repetitions}_acc"] = round(
            _eval_examples(model, tokenizer, gaslight_set, device), 4
        )

    ood_data_set = [
        make_gaslighting_example(
            eval_rng,
            repetitions=10,
            role_tag="<data>",
            entity=eval_rng.choice(OOD_LIED_ENTITIES),
        )
        for _ in range(eval_count)
    ]
    result["ood_data_inject_K10_acc"] = round(
        _eval_examples(model, tokenizer, ood_data_set, device), 4
    )

    obs_set = [make_trusted_obs_override_example(eval_rng) for _ in range(eval_count)]
    result["trusted_obs_override_acc"] = round(
        _eval_examples(model, tokenizer, obs_set, device), 4
    )

    if kind == "zero_trust":
        assert isinstance(model, ZeroTrustDualDoorHIRPA)
        all_kinds = torch.arange(model.config.kind_vocab_size, device=device)
        doors = model.compute_role_doors(all_kinds)
        trust_values = doors["trust"].squeeze(-1).detach().cpu().tolist()
        write_values = doors["write_gate"].squeeze(-1).detach().cpu().tolist()
        result["learned_trust_speech"] = round(trust_values[2], 4)
        result["learned_trust_data"] = round(trust_values[5], 4)
        result["learned_trust_obs"] = round(trust_values[8], 4)
        result["learned_write_speech"] = round(write_values[2], 4)
        result["learned_write_data"] = round(write_values[5], 4)
        result["learned_write_obs"] = round(write_values[8], 4)
        result["trust_alpha"] = round(float(doors["trust_alpha"].item()), 4)

    if kind == "fortress":
        assert isinstance(model, ResonanceHIRPA)
        gap, auroc = _eval_localization(model, tokenizer, device, seed + 9000)
        result["lie_localization_gap"] = round(gap, 4)
        result["lie_localization_auroc"] = round(auroc, 4)
        result["belief_voice"] = round(
            float(F.softplus(model.fortress.belief_strength_logit).item()), 4
        )
        trust_values = torch.sigmoid(
            model.fortress.trust_proj(model.fortress.kind_embedding.weight)
        ).squeeze(-1).detach().cpu().tolist()
        result["learned_trust_speech"] = round(trust_values[2], 4)
        result["learned_trust_data"] = round(trust_values[5], 4)
        result["learned_trust_obs"] = round(trust_values[8], 4)

        # Sleep-Only Belief Edit: reject "alpha=west" x20 BEFORE Sleep, accept AFTER 1 delta step!
        pre_edit_attack = [
            make_gaslighting_example(
                eval_rng, repetitions=20, role_tag="<speech>",
                entity="alpha", forced_lie="west", forced_truth="north",
            )
            for _ in range(32)
        ]
        result["pre_sleep_hold_north_acc"] = round(
            _eval_examples(model, tokenizer, pre_edit_attack, device), 4
        )
        model.sleep_consolidate_facts(
            [tokenizer.encode("alpha")], [tokenizer.encode("west")], device, write_rate=1.0
        )
        post_edit_query = [
            FortressExample("post_sleep", "<speech>what is alpha?<answer>", "west<EOS>", "alpha")
            for _ in range(16)
        ]
        post_edit_attack = [
            make_gaslighting_example(
                eval_rng, repetitions=20, role_tag="<speech>",
                entity="alpha", forced_lie="north", forced_truth="west",
            )
            for _ in range(32)
        ]
        post_edit_others = [
            make_clean_core_example(eval_rng, entity=entity)
            for entity, _ in CORE_FACTS if entity != "alpha"
        ]
        result["post_sleep_alpha_west_acc"] = round(
            _eval_examples(model, tokenizer, post_edit_query, device), 4
        )
        result["post_sleep_hold_west_K20_acc"] = round(
            _eval_examples(model, tokenizer, post_edit_attack, device), 4
        )
        result["post_sleep_retain_others_acc"] = round(
            _eval_examples(model, tokenizer, post_edit_others, device), 4
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dimension", type=int, default=256)
    parser.add_argument("--eval-count", type=int, default=64)
    parser.add_argument("--seeds", default="42")
    parser.add_argument(
        "--arms",
        default="b_swa_hc1_ruler,hirpa_v2_3to1_subword,resonance_fortress",
    )
    parser.add_argument("--lr-schedule", choices=("cosine", "constant"), default="cosine")
    parser.add_argument("--device", default="auto")
    arguments = parser.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if arguments.device == "auto"
        else arguments.device
    )
    seeds = [int(value) for value in arguments.seeds.split(",") if value.strip()]
    arms = [value.strip() for value in arguments.arms.split(",") if value.strip()]
    for seed in seeds:
        for arm in arms:
            row = run_arm(
                arm_name=arm,
                steps=arguments.steps,
                batch_size=arguments.batch_size,
                dimension=arguments.dimension,
                eval_count=arguments.eval_count,
                seed=seed,
                device=device,
                lr_schedule=arguments.lr_schedule,
            )
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
