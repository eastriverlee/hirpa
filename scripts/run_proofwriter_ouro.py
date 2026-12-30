"""Multi-hop ProofWriter Ouro (1..4) stage starting from `ouro-abstain-28m-v2`.

Tests whether HIRPA's Ouro variable-depth loop (`513`-param `exit_gate`) and
single-token `<abstain>` (`ID=266`) learn genuine depth-adaptive reasoning on
a real public benchmark (`tasksource/proofwriter`, QDep 0..5, strictly disjoint
train vs validation splits) and transfer zero-shot to `nvidia/When2Call`.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from scripts.eval_decision_suite import (
    _option_token_id,
    compute_brier_score,
    compute_ece,
    evaluate_model_on_suite,
    load_decision_jsonl,
)
from scripts.probe_latent_loop import _compute_auroc, _mean
from scripts.run_25m_pure_pilot import (
    _build_scaled_arm,
    _load_split_jsonl,
    _pad_batch_min_length,
    _sample_balanced_by_lang,
)
from scripts.run_decision_stage3 import (
    _decision_item_to_example,
    _load_decision_groups_with_indices,
    compute_contrast_direction_loss,
    compute_relational_geometry_loss,
)
from scripts.run_fortress_showdown import _build_optimizer, _learning_rate_for_step
from scripts.run_loop_abstain_stage3 import (
    _sample_group_chunks,
    compute_ouro_example_loss,
    evaluate_loop_suite,
    forward_loop_passes,
    split_thought_and_answer_masks,
)
from scripts.run_loop_pilot import _eval_rc_gates
from src.torch_hirpa.cognitive_core.checkpoint import save_cognitive_checkpoint
from src.torch_hirpa.cognitive_core.frontend import ProtectedByteSubwordTokenizer
from src.torch_hirpa.cognitive_core.thought_tasks import (
    TokenizedTaskExample,
    sample_rc_thought_train_example,
)


def evaluate_proofwriter_by_depth(
    model: torch.nn.Module,
    exit_gate: nn.Linear,
    tokenizer: ProtectedByteSubwordTokenizer,
    items: list[dict[str, object]],
    max_passes: int,
    device: torch.device,
) -> dict[str, object]:
    model.eval()
    exit_gate.eval()
    by_depth_pass_correct: dict[int, list[list[int]]] = defaultdict(
        lambda: [[] for _ in range(max_passes)]
    )
    by_depth_exit_pass: dict[int, list[float]] = defaultdict(list)
    by_depth_exit_hist: dict[int, list[int]] = defaultdict(lambda: [0 for _ in range(max_passes)])
    all_pass_correct: list[list[int]] = [[] for _ in range(max_passes)]
    all_pass_probs: list[list[list[float]]] = [[] for _ in range(max_passes)]
    all_pass_confs: list[list[float]] = [[] for _ in range(max_passes)]
    all_targets: list[int] = []
    abstain_hits: list[list[int]] = [[] for _ in range(max_passes)]
    answerable_hits: list[list[int]] = [[] for _ in range(max_passes)]
    abstain_pos_probs: list[list[float]] = [[] for _ in range(max_passes)]
    abstain_neg_probs: list[list[float]] = [[] for _ in range(max_passes)]

    with torch.no_grad():
        amp_dtype = (
            torch.bfloat16
            if (
                device.type == "cuda"
                and torch.cuda.get_device_capability(device)[0] >= 8
                and torch.cuda.is_bf16_supported()
            )
            else torch.float16
        )
        for item in items:
            depth = int(item["depth"])
            options = [str(opt) for opt in list(item["options"])]
            option_ids = [_option_token_id(tokenizer, opt) for opt in options]
            label = str(item["label"])
            target_index = options.index(label)
            all_targets.append(target_index)
            prompt_ids = list(tokenizer.encode(str(item["prompt"])))
            token_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                _hiddens, pass_logits, exit_probs = forward_loop_passes(
                    model, exit_gate, token_ids, max_passes
                )
            q_vec = exit_probs[0, -1].float().tolist()
            expected_pass = sum((idx + 1) * prob for idx, prob in enumerate(q_vec))
            best_pass = max(range(max_passes), key=lambda idx: q_vec[idx])
            by_depth_exit_pass[depth].append(expected_pass)
            by_depth_exit_hist[depth][best_pass] += 1

            for pass_index in range(max_passes):
                logits_last = pass_logits[pass_index][0, -1].float()
                opt_probs = F.softmax(logits_last[option_ids], dim=-1)
                pred_index = int(opt_probs.argmax().item())
                is_right = int(pred_index == target_index)
                all_pass_correct[pass_index].append(is_right)
                all_pass_probs[pass_index].append(opt_probs.tolist())
                all_pass_confs[pass_index].append(float(opt_probs.max().item()))
                by_depth_pass_correct[depth][pass_index].append(is_right)
                abs_prob = (
                    float(opt_probs[options.index("<abstain>")].item())
                    if "<abstain>" in options
                    else 0.0
                )
                if label == "<abstain>":
                    abstain_hits[pass_index].append(is_right)
                    abstain_pos_probs[pass_index].append(abs_prob)
                else:
                    answerable_hits[pass_index].append(is_right)
                    abstain_neg_probs[pass_index].append(abs_prob)

    pass_summary = [
        {
            "pass": idx + 1,
            "accuracy": round(_mean([float(x) for x in all_pass_correct[idx]]), 4),
            "brier": round(compute_brier_score(all_pass_probs[idx], all_targets), 4),
            "ece_10bin": round(compute_ece(all_pass_confs[idx], all_pass_correct[idx]), 4),
            "answerable_acc": round(_mean([float(x) for x in answerable_hits[idx]]), 4),
            "abstain_recall": round(_mean([float(x) for x in abstain_hits[idx]]), 4),
            "abstain_auroc": round(
                _compute_auroc(abstain_pos_probs[idx], abstain_neg_probs[idx]), 4
            ),
        }
        for idx in range(max_passes)
    ]
    by_depth: dict[str, dict[str, object]] = {}
    for depth in sorted(by_depth_pass_correct.keys()):
        count = max(1, len(by_depth_exit_pass[depth]))
        by_depth[f"d{depth}"] = {
            "count": len(by_depth_exit_pass[depth]),
            "pass_acc": [
                round(_mean([float(x) for x in by_depth_pass_correct[depth][idx]]), 4)
                for idx in range(max_passes)
            ],
            "expected_exit_pass": round(_mean(by_depth_exit_pass[depth]), 3),
            "exit_argmax_hist": [round(n / count, 4) for n in by_depth_exit_hist[depth]],
        }
    return {
        "item_count": len(items),
        "passes": pass_summary,
        "pass4_abstain_recall": pass_summary[-1]["abstain_recall"],
        "pass4_answerable_acc": pass_summary[-1]["answerable_acc"],
        "by_depth": by_depth,
    }


def _select_balanced_proofwriter_subset(
    items: list[dict[str, object]],
    target_count: int,
) -> list[dict[str, object]]:
    if target_count <= 0 or target_count >= len(items):
        return list(items)
    buckets: dict[tuple[int, str], list[dict[str, object]]] = defaultdict(list)
    for item in items:
        buckets[(int(item["depth"]), str(item["label"]))].append(item)
    per_bucket = max(1, target_count // max(1, len(buckets)))
    selected: list[dict[str, object]] = []
    for key in sorted(buckets.keys()):
        selected.extend(buckets[key][:per_bucket])
    return selected[:target_count]


def _sample_proofwriter_contrast_chunks(
    groups_by_depth: dict[int, list[list[dict[str, object]]]],
    depths: list[int],
    target_count: int,
    chunk_limit: int,
    tokenizer: ProtectedByteSubwordTokenizer,
    rng: random.Random,
) -> list[list[TokenizedTaskExample]]:
    chunks: list[list[TokenizedTaskExample]] = []
    current: list[TokenizedTaskExample] = []
    total = 0
    while total < target_count:
        depth = rng.choice(depths)
        group = rng.choice(groups_by_depth[depth])
        if current and len(current) + len(group) > chunk_limit:
            chunks.append(current)
            current = []
        for item in group:
            current.append(_decision_item_to_example(item, tokenizer, use_thought=False))
            total += 1
    if current:
        chunks.append(current)
    return chunks


def _sample_proofwriter_batch(
    by_depth_label: dict[tuple[int, str], list[dict[str, object]]],
    keys: list[tuple[int, str]],
    target_count: int,
    thought_mix: float,
    tokenizer: ProtectedByteSubwordTokenizer,
    rng: random.Random,
) -> list[TokenizedTaskExample]:
    examples: list[TokenizedTaskExample] = []
    for _ in range(target_count):
        key = rng.choice(keys)
        item = rng.choice(by_depth_label[key])
        use_thought = rng.random() < thought_mix
        examples.append(_decision_item_to_example(item, tokenizer, use_thought=use_thought))
    return examples


def _sample_label_balanced_items(
    by_label: dict[str, list[dict[str, object]]],
    labels: list[str],
    target_count: int,
    tokenizer: ProtectedByteSubwordTokenizer,
    rng: random.Random,
) -> list[TokenizedTaskExample]:
    examples: list[TokenizedTaskExample] = []
    for _ in range(target_count):
        label = rng.choice(labels)
        item = rng.choice(by_label[label])
        examples.append(_decision_item_to_example(item, tokenizer, use_thought=False))
    return examples


def evaluate_proofwriter_thought(
    model: torch.nn.Module,
    tokenizer: ProtectedByteSubwordTokenizer,
    items: list[dict[str, object]],
    max_thought_tokens: int,
    device: torch.device,
) -> dict[str, object]:
    from scripts.eval_decision_suite import _greedy_thought_prefix

    model.eval()
    correctness: list[int] = []
    probs_all: list[list[float]] = []
    confs_all: list[float] = []
    targets_all: list[int] = []
    abstain_hits: list[int] = []
    answerable_hits: list[int] = []
    by_depth: dict[str, list[int]] = defaultdict(list)
    with torch.no_grad():
        for item in items:
            options = [str(opt) for opt in list(item["options"])]
            option_ids = [_option_token_id(tokenizer, opt) for opt in options]
            label = str(item["label"])
            target_index = options.index(label)
            prompt_ids = list(tokenizer.encode(str(item["prompt"])))
            thought_ids = _greedy_thought_prefix(
                model, prompt_ids, max_thought_tokens, device
            )
            tensor = torch.tensor([thought_ids], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(tensor)[0, -1].float()
            opt_probs = F.softmax(logits[option_ids], dim=-1)
            pred_index = int(opt_probs.argmax().item())
            is_right = int(pred_index == target_index)
            correctness.append(is_right)
            probs_all.append(opt_probs.tolist())
            confs_all.append(float(opt_probs.max().item()))
            targets_all.append(target_index)
            by_depth[f"d{int(item['depth'])}"].append(is_right)
            if label == "<abstain>":
                abstain_hits.append(is_right)
            else:
                answerable_hits.append(is_right)
    return {
        "item_count": len(items),
        "accuracy": round(_mean([float(x) for x in correctness]), 4),
        "brier": round(compute_brier_score(probs_all, targets_all), 4),
        "ece_10bin": round(compute_ece(confs_all, correctness), 4),
        "abstain_recall": round(_mean([float(x) for x in abstain_hits]), 4),
        "answerable_acc": round(_mean([float(x) for x in answerable_hits]), 4),
        "by_depth_acc": {
            key: round(_mean([float(x) for x in flags]), 4)
            for key, flags in sorted(by_depth.items())
        },
    }


def _train_step(
    model: torch.nn.Module,
    exit_gate: nn.Linear,
    optimizer: torch.optim.Optimizer,
    proofwriter_examples: list[TokenizedTaskExample] | list[list[TokenizedTaskExample]],
    decision_chunks: list[list[tuple[int, str, str, TokenizedTaskExample]]],
    empty_chunks: list[list[tuple[int, str, str, TokenizedTaskExample]]],
    other_examples: list[TokenizedTaskExample],
    stimulus_banks: list[torch.Tensor],
    geometry_weight: float,
    contrast_weight: float,
    skip_roles_set: set[str],
    max_passes: int,
    entropy_weight: float,
    ponder_cost_weight: float,
    decision_weight: float,
    empty_weight: float,
    other_weight: float,
    device: torch.device,
    micro_batch_size: int,
    min_length: int,
    use_bf16: bool,
    pw_thought_loss_weight: float | None = None,
    record_split_ce: bool = False,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    optimizer.zero_grad(set_to_none=True)
    if proofwriter_examples and isinstance(proofwriter_examples[0], list):
        pw_chunks: list[list[TokenizedTaskExample]] = list(proofwriter_examples)
    else:
        flat_pw = list(proofwriter_examples)
        pw_chunks = [
            flat_pw[start : start + micro_batch_size]
            for start in range(0, len(flat_pw), micro_batch_size)
        ]
    pw_total = max(1, sum(len(chunk) for chunk in pw_chunks))
    dec_total = max(1, sum(len(chunk) for chunk in decision_chunks))
    empty_total = max(1, sum(len(chunk) for chunk in empty_chunks))
    other_total = max(1, len(other_examples))
    pw_ce_accum = 0.0
    dec_ce_accum = 0.0
    empty_ce_accum = 0.0
    ent_accum = 0.0
    exit_pass_accum = 0.0
    geom_accum = 0.0
    contrast_accum = 0.0
    pw_answer_ce_accum = 0.0
    pw_thought_ce_accum = 0.0
    pw_thought_row_count = 0
    pass_indices = torch.arange(1, max_passes + 1, dtype=torch.float32, device=device)

    for chunk in pw_chunks:
        input_ids, target_ids, loss_mask = _pad_batch_min_length(chunk, device, min_length)
        scale = len(chunk) / pw_total
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _hiddens, pass_logits, exit_probs = forward_loop_passes(
                model, exit_gate, input_ids, max_passes
            )
            loss, task_ce, entropy = compute_ouro_example_loss(
                pass_logits,
                exit_probs,
                target_ids,
                loss_mask,
                entropy_weight,
                ponder_cost_weight=ponder_cost_weight,
                thought_loss_weight=pw_thought_loss_weight,
            )
        if record_split_ce:
            with torch.no_grad():
                answer_mask, thought_mask = split_thought_and_answer_masks(target_ids, loss_mask)
                pass2_logits = pass_logits[min(1, max_passes - 1)].float()
                per_token = F.cross_entropy(
                    pass2_logits.reshape(-1, pass2_logits.shape[-1]),
                    target_ids.reshape(-1),
                    reduction="none",
                ).view_as(target_ids)
                answer_mask_float = answer_mask.float()
                answer_ce_value = (
                    (per_token * answer_mask_float).sum(dim=1)
                    / answer_mask_float.sum(dim=1).clamp_min(1.0)
                ).mean()
                pw_answer_ce_accum += float(answer_ce_value.item()) * scale
                thought_mask_float = thought_mask.float()
                thought_counts = thought_mask_float.sum(dim=1)
                active_rows = thought_counts > 0.0
                if bool(active_rows.any().item()):
                    thought_values = (
                        (per_token[active_rows] * thought_mask_float[active_rows]).sum(dim=1)
                        / thought_counts[active_rows]
                    )
                    pw_thought_ce_accum += float(thought_values.sum().item())
                    pw_thought_row_count += int(active_rows.sum().item())
        mask_float = loss_mask.float()
        q_mean = (exit_probs.detach() * mask_float.unsqueeze(-1)).sum(dim=1) / mask_float.sum(
            dim=1, keepdim=True
        ).clamp_min(1.0)
        mean_pass = float((q_mean * pass_indices).sum(dim=-1).mean().item())
        pw_ce_accum += float(task_ce.item()) * scale
        ent_accum += float(entropy.item()) * scale
        exit_pass_accum += mean_pass * scale
        (loss * scale).backward()

    for chunk in decision_chunks:
        examples = [entry[3] for entry in chunk]
        input_ids, target_ids, loss_mask = _pad_batch_min_length(examples, device, min_length)
        scale = len(chunk) / dec_total
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            pass_hiddens, pass_logits, exit_probs = forward_loop_passes(
                model, exit_gate, input_ids, max_passes
            )
            loss, task_ce, _entropy = compute_ouro_example_loss(
                pass_logits,
                exit_probs,
                target_ids,
                loss_mask,
                entropy_weight,
                ponder_cost_weight=ponder_cost_weight,
            )
            stim_indices = [
                pos
                for pos, (_row_idx, _gid, role, _ex) in enumerate(chunk)
                if role not in skip_roles_set
            ]
            if stimulus_banks and stim_indices and (geometry_weight > 0.0 or contrast_weight > 0.0):
                row_tensor = torch.tensor(
                    [chunk[pos][0] for pos in stim_indices], dtype=torch.long
                )
                hidden_rows: list[torch.Tensor] = []
                for pos in stim_indices:
                    answer_pos = max(0, len(chunk[pos][3].prompt_ids) - 1)
                    weights = exit_probs[pos, answer_pos].detach()
                    stacked = torch.stack(
                        [hidden[pos, answer_pos].float() for hidden in pass_hiddens], dim=0
                    )
                    hidden_rows.append((weights.unsqueeze(-1) * stacked).sum(dim=0))
                hirpa_vec = torch.stack(hidden_rows, dim=0)
                bank_slices = [bank[row_tensor].to(device) for bank in stimulus_banks]
                if geometry_weight > 0.0:
                    geom_loss = compute_relational_geometry_loss(hirpa_vec, bank_slices)
                    loss = loss + geometry_weight * geom_loss
                    geom_accum += float(geom_loss.detach().item()) * scale
                if contrast_weight > 0.0:
                    group_ids = [chunk[pos][1] for pos in stim_indices]
                    ctr_loss = compute_contrast_direction_loss(
                        hirpa_vec, bank_slices, group_ids
                    )
                    loss = loss + contrast_weight * ctr_loss
                    contrast_accum += float(ctr_loss.detach().item()) * scale
        dec_ce_accum += float(task_ce.item()) * scale
        (loss * scale * decision_weight).backward()

    for chunk in empty_chunks:
        examples = [entry[3] for entry in chunk]
        input_ids, target_ids, loss_mask = _pad_batch_min_length(examples, device, min_length)
        scale = len(chunk) / empty_total
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _hiddens, pass_logits, exit_probs = forward_loop_passes(
                model, exit_gate, input_ids, max_passes
            )
            loss, task_ce, _entropy = compute_ouro_example_loss(
                pass_logits,
                exit_probs,
                target_ids,
                loss_mask,
                entropy_weight,
                ponder_cost_weight=ponder_cost_weight,
            )
        empty_ce_accum += float(task_ce.item()) * scale
        (loss * scale * empty_weight).backward()

    for start in range(0, len(other_examples), micro_batch_size):
        chunk = other_examples[start : start + micro_batch_size]
        input_ids, target_ids, loss_mask = _pad_batch_min_length(chunk, device, min_length)
        scale = len(chunk) / other_total
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(input_ids).float()
            per_token = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                target_ids.reshape(-1),
                reduction="none",
            ).view_as(target_ids)
            mask_float = loss_mask.float()
            ce_loss = (per_token * mask_float).sum() / mask_float.sum().clamp_min(1.0)
        (ce_loss * scale * other_weight).backward()

    all_params = list(model.parameters()) + list(exit_gate.parameters())
    torch.nn.utils.clip_grad_norm_(all_params, 1.0)
    optimizer.step()
    return (
        pw_ce_accum,
        dec_ce_accum,
        empty_ce_accum,
        ent_accum,
        exit_pass_accum,
        geom_accum,
        contrast_accum,
        pw_answer_ce_accum,
        pw_thought_ce_accum / max(1, pw_thought_row_count),
    )


def run_proofwriter_ouro(
    arm_name: str,
    init_checkpoint_dir: str,
    pw_train_path: Path,
    pw_eval_path: Path,
    when2call_eval_path: Path,
    decision_train_path: Path,
    decision_ood_path: Path,
    empty_ood_path: Path,
    mojo_train_path: Path,
    dimension: int,
    hirpa_layers: int,
    steps: int,
    batch_size: int,
    micro_batch_size: int,
    learning_rate: float,
    max_passes: int,
    entropy_weight: float,
    ponder_cost_weight: float,
    pw_thought_mix: float,
    pw_thought_eval_count: int,
    max_thought_tokens: int,
    decision_weight: float,
    empty_weight: float,
    other_weight: float,
    empty_train_path: Path | None,
    stimulus_path: str,
    geometry_weight: float,
    contrast_weight: float,
    skip_stimulus_roles: str,
    w2c_train_path: Path | None,
    w2c_count: int,
    pw_contrast_groups: bool,
    eval_count: int,
    seed: int,
    checkpoint_dir: str,
    device: torch.device,
    pw_thought_loss_weight: float | None = None,
) -> dict[str, object]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    use_bf16 = device.type == "cuda"
    tokenizer = ProtectedByteSubwordTokenizer()

    model, kind = _build_scaled_arm(arm_name, tokenizer.vocab_size, dimension, hirpa_layers, device)
    init_dir = Path(init_checkpoint_dir)
    model.load_state_dict(load_file(str(init_dir / "model.safetensors"), device=str(device)), strict=True)
    exit_gate = nn.Linear(dimension, 1).to(device)
    gate_path = init_dir / "exit_gate.safetensors"
    if gate_path.exists():
        gate_state = load_file(str(gate_path), device=str(device))
        exit_gate.weight.data.copy_(gate_state["weight"])
        exit_gate.bias.data.copy_(gate_state["bias"])
    else:
        nn.init.zeros_(exit_gate.weight)
        nn.init.constant_(exit_gate.bias, -1.1)

    optimizer, rate_multipliers = _build_optimizer(model, kind, learning_rate)
    optimizer.add_param_group(
        {"params": list(exit_gate.parameters()), "lr": learning_rate, "weight_decay": 0.0}
    )
    rate_multipliers = list(rate_multipliers) + [1.0]

    pw_train_items = load_decision_jsonl(pw_train_path)
    pw_by_depth_label: dict[tuple[int, str], list[dict[str, object]]] = defaultdict(list)
    pw_by_group: dict[str, list[dict[str, object]]] = defaultdict(list)
    for item in pw_train_items:
        pw_by_depth_label[(int(item["depth"]), str(item["label"]))].append(item)
        pw_by_group[str(item["group_id"])].append(item)
    pw_keys = sorted(pw_by_depth_label.keys())
    pw_groups_by_depth: dict[int, list[list[dict[str, object]]]] = defaultdict(list)
    for group in pw_by_group.values():
        if len(group) >= 3:
            max_depth = max(int(item["depth"]) for item in group)
            pw_groups_by_depth[max_depth].append(group)
    pw_group_depths = sorted(pw_groups_by_depth.keys())

    w2c_by_label: dict[str, list[dict[str, object]]] = defaultdict(list)
    if w2c_train_path is not None and w2c_train_path.exists():
        for item in load_decision_jsonl(w2c_train_path):
            w2c_by_label[str(item["label"])].append(item)
    w2c_labels = sorted(w2c_by_label.keys())
    active_w2c_count = w2c_count if w2c_labels else 0

    _all_dec, decision_by_role = _load_decision_groups_with_indices(decision_train_path)
    decision_roles = sorted(decision_by_role.keys())

    empty_by_role: dict[str, list[list[tuple[int, dict[str, object]]]]] = {}
    empty_roles: list[str] = []
    if empty_train_path is not None and empty_train_path.exists():
        _all_emp, empty_by_role = _load_decision_groups_with_indices(empty_train_path)
        empty_roles = sorted(empty_by_role.keys())

    stimulus_banks: list[torch.Tensor] = []
    if stimulus_path and (geometry_weight > 0.0 or contrast_weight > 0.0):
        for path_item in stimulus_path.split(","):
            cleaned = path_item.strip()
            if cleaned:
                stimulus_banks.append(load_file(cleaned, device="cpu")["vectors"])
    skip_roles_set = {name.strip() for name in skip_stimulus_roles.split(",") if name.strip()}

    mojo_rows = _load_split_jsonl(mojo_train_path, tokenizer) if mojo_train_path.exists() else []
    mojo_by_lang: dict[str, list[TokenizedTaskExample]] = defaultdict(list)
    for lang, _axis, example in mojo_rows:
        mojo_by_lang[lang].append(example)
    mojo_langs = sorted(mojo_by_lang.keys())

    pw_eval_items = load_decision_jsonl(pw_eval_path)
    quick_pw = _select_balanced_proofwriter_subset(pw_eval_items, 72)
    w2c_items = load_decision_jsonl(when2call_eval_path) if when2call_eval_path.exists() else []
    ood_items = load_decision_jsonl(decision_ood_path)
    empty_ood_items = load_decision_jsonl(empty_ood_path)

    mojo_count = 2 if mojo_langs else 0
    empty_count = (4 if batch_size >= 32 else max(2, batch_size // 8)) if empty_roles else 0
    if active_w2c_count > 0 and empty_count > 0:
        dec_count = 8 if batch_size >= 32 else max(4, batch_size // 4)
        pw_count = 6 if batch_size >= 32 else max(2, batch_size // 5)
        replay_count = max(
            2, batch_size - pw_count - active_w2c_count - dec_count - empty_count - mojo_count
        )
    elif active_w2c_count > 0:
        pw_count = 8 if batch_size >= 32 else max(2, batch_size // 4)
        dec_count = 6 if batch_size >= 32 else max(2, batch_size // 5)
        replay_count = max(
            2, batch_size - pw_count - active_w2c_count - dec_count - mojo_count
        )
    elif empty_count > 0:
        dec_count = 8 if batch_size >= 32 else max(4, batch_size // 4)
        pw_count = 12 if batch_size >= 32 else max(4, batch_size // 2)
        replay_count = max(
            2, batch_size - pw_count - dec_count - empty_count - mojo_count
        )
    else:
        pw_count = 16 if batch_size >= 32 else max(4, batch_size // 2)
        dec_count = 8 if batch_size >= 32 else max(2, batch_size // 4)
        replay_count = max(2, batch_size - pw_count - dec_count - empty_count - mojo_count)
    min_length = 256 if use_bf16 else 0

    zero_shot_pw = evaluate_proofwriter_by_depth(
        model, exit_gate, tokenizer, quick_pw, max_passes, device
    )
    print(f"[pw-ouro] step=0 zero_shot_pw={zero_shot_pw['passes']}", flush=True)

    curve: list[dict[str, object]] = []
    start_time = time.monotonic()
    for step_index in range(steps):
        base_rate = _learning_rate_for_step(step_index, steps, learning_rate, "cosine")
        for group, multiplier in zip(optimizer.param_groups, rate_multipliers):
            group["lr"] = base_rate * multiplier

        chunk_limit = max(4, micro_batch_size)
        if pw_contrast_groups and pw_group_depths:
            pw_batch: list[TokenizedTaskExample] | list[list[TokenizedTaskExample]] = (
                _sample_proofwriter_contrast_chunks(
                    pw_groups_by_depth,
                    pw_group_depths,
                    pw_count,
                    chunk_limit,
                    tokenizer,
                    rng,
                )
            )
            if active_w2c_count > 0:
                w2c_items_batch = _sample_label_balanced_items(
                    w2c_by_label, w2c_labels, active_w2c_count, tokenizer, rng
                )
                for start in range(0, len(w2c_items_batch), chunk_limit):
                    pw_batch.append(w2c_items_batch[start : start + chunk_limit])
        else:
            pw_batch = _sample_proofwriter_batch(
                pw_by_depth_label, pw_keys, pw_count, pw_thought_mix, tokenizer, rng
            )
            if active_w2c_count > 0:
                pw_batch.extend(
                    _sample_label_balanced_items(
                        w2c_by_label, w2c_labels, active_w2c_count, tokenizer, rng
                    )
                )
        decision_chunks = _sample_group_chunks(
            decision_by_role,
            decision_roles,
            dec_count,
            chunk_limit,
            0.0,
            tokenizer,
            rng,
        )
        empty_chunks = (
            _sample_group_chunks(
                empty_by_role,
                empty_roles,
                empty_count,
                chunk_limit,
                0.0,
                tokenizer,
                rng,
            )
            if empty_roles
            else []
        )
        other_batch = [sample_rc_thought_train_example(rng, tokenizer) for _ in range(replay_count)]
        other_batch.extend(
            _sample_balanced_by_lang(mojo_by_lang, mojo_langs, rng) for _ in range(mojo_count)
        )

        is_log_step = (step_index + 1) % 200 == 0 or (step_index + 1) == steps
        (
            pw_ce,
            dec_ce,
            emp_ce,
            ent_val,
            mean_pass,
            geom_val,
            ctr_val,
            pw_answer_ce,
            pw_thought_ce,
        ) = _train_step(
            model,
            exit_gate,
            optimizer,
            pw_batch,
            decision_chunks,
            empty_chunks,
            other_batch,
            stimulus_banks,
            geometry_weight,
            contrast_weight,
            skip_roles_set,
            max_passes,
            entropy_weight,
            ponder_cost_weight,
            decision_weight,
            empty_weight,
            other_weight,
            device,
            micro_batch_size,
            min_length,
            use_bf16,
            pw_thought_loss_weight=pw_thought_loss_weight,
            record_split_ce=is_log_step,
        )
        if is_log_step:
            quick_report = evaluate_proofwriter_by_depth(
                model, exit_gate, tokenizer, quick_pw, max_passes, device
            )
            pass_accs = [p["accuracy"] for p in quick_report["passes"]]
            pass_aurocs = [p["abstain_auroc"] for p in quick_report["passes"]]
            depth_exits = {
                depth: info["expected_exit_pass"]
                for depth, info in quick_report["by_depth"].items()
            }
            curve.append(
                {
                    "step": step_index + 1,
                    "pw_ce": round(pw_ce, 4),
                    "pw_ans_ce": round(pw_answer_ce, 4),
                    "pw_thk_ce": round(pw_thought_ce, 4),
                    "dec_ce": round(dec_ce, 4),
                    "emp_ce": round(emp_ce, 4),
                    "geom": round(geom_val, 4),
                    "ctr": round(ctr_val, 4),
                    "exit_ent": round(ent_val, 4),
                    "train_mean_pass": round(mean_pass, 3),
                    "pw_quick_pass_acc": pass_accs,
                    "pw_quick_abstain_auroc": pass_aurocs,
                    "pw_quick_depth_exits": depth_exits,
                }
            )
            print(
                f"[pw-ouro] step={step_index+1}/{steps} pw_ce={pw_ce:.4f} "
                f"ans_ce={pw_answer_ce:.4f} thk_ce={pw_thought_ce:.4f} dec_ce={dec_ce:.4f} "
                f"emp_ce={emp_ce:.4f} geom={geom_val:.4f} ctr={ctr_val:.4f} "
                f"H_exit={ent_val:.3f} E_pass={mean_pass:.2f} pass_acc={pass_accs} "
                f"abs_auc={pass_aurocs} exits={depth_exits} elapsed={time.monotonic()-start_time:.1f}s",
                flush=True,
            )

    train_seconds = round(time.monotonic() - start_time, 2)
    out_dir = Path(checkpoint_dir) / f"{arm_name}_seed{seed}" if checkpoint_dir else None
    if out_dir is not None:
        preliminary_metadata: dict[str, object] = {
            "status": "trained_pending_eval",
            "arm": arm_name,
            "seed": seed,
            "params": model.parameter_count(),
            "steps": steps,
            "train_seconds": train_seconds,
            "curve": curve,
        }
        save_cognitive_checkpoint(model, out_dir, metadata=preliminary_metadata)
        save_file(
            {"weight": exit_gate.weight.detach().cpu(), "bias": exit_gate.bias.detach().cpu()},
            str(out_dir / "exit_gate.safetensors"),
        )
        print(f"[pw-ouro] saved checkpoint before eval: {out_dir}", flush=True)

    pw_report = evaluate_proofwriter_by_depth(
        model, exit_gate, tokenizer, pw_eval_items, max_passes, device
    )
    pw_thought_report: dict[str, object] = {}
    if pw_thought_mix > 0.0 and pw_thought_eval_count > 0:
        thought_items = _select_balanced_proofwriter_subset(
            pw_eval_items, pw_thought_eval_count
        )
        pw_thought_report = evaluate_proofwriter_thought(
            model, tokenizer, thought_items, max_thought_tokens, device
        )
    w2c_report = (
        evaluate_loop_suite(model, exit_gate, tokenizer, w2c_items, max_passes, device)
        if w2c_items
        else {}
    )
    w2c_with_tools = [
        item for item in w2c_items if "Tools: (none)" not in str(item["prompt"])
    ]
    w2c_tools_report = (
        evaluate_loop_suite(model, exit_gate, tokenizer, w2c_with_tools, max_passes, device)
        if w2c_with_tools
        else {}
    )
    ood_sys1 = evaluate_model_on_suite(model, tokenizer, ood_items, device=device)
    empty_loop = evaluate_loop_suite(model, exit_gate, tokenizer, empty_ood_items, max_passes, device)
    rc_gates = _eval_rc_gates(model, tokenizer, eval_count, seed, device)

    result: dict[str, object] = {
        "experiment": (
            "unified_ouro_v2_latent_contrast"
            if (pw_contrast_groups and active_w2c_count > 0 and empty_roles and stimulus_banks)
            else (
                "unified_ouro_v1"
                if (active_w2c_count > 0 and empty_roles and stimulus_banks)
                else (
                    "clean_proofwriter_nb_fwd_decoupled_v1"
                    if (
                        active_w2c_count == 0
                        and empty_roles
                        and stimulus_banks
                        and pw_thought_loss_weight is not None
                    )
                    else "clean_proofwriter_nb_ouro_v1"
                    if (active_w2c_count == 0 and empty_roles and stimulus_banks)
                    else (
                        "proofwriter_ouro_v2_ponder_thought"
                        if active_w2c_count == 0
                        else "proofwriter_when2call_ouro_v1"
                    )
                )
            )
        ),
        "pw_contrast_groups": pw_contrast_groups,
        "arm": arm_name,
        "seed": seed,
        "params": model.parameter_count(),
        "init_checkpoint": str(init_dir / "model.safetensors"),
        "steps": steps,
        "train_seconds": train_seconds,
        "max_passes": max_passes,
        "entropy_weight": entropy_weight,
        "ponder_cost_weight": ponder_cost_weight,
        "pw_thought_mix": pw_thought_mix,
        "pw_thought_loss_weight": pw_thought_loss_weight,
        "w2c_train_per_step": active_w2c_count,
        "empty_weight": empty_weight if empty_roles else 0.0,
        "stimulus_path": stimulus_path,
        "zero_shot_pw_quick": zero_shot_pw,
        "curve": curve,
        "proofwriter_eval": pw_report,
        "proofwriter_thought_eval": pw_thought_report,
        "when2call_eval": w2c_report,
        "when2call_eval_has_tools": w2c_tools_report,
        "ood_system1_pass2": ood_sys1,
        "empty_shelf_ood_loop": empty_loop,
        "rc_gates": rc_gates,
    }
    if out_dir is not None:
        save_cognitive_checkpoint(model, out_dir, metadata=result)
        save_file(
            {"weight": exit_gate.weight.detach().cpu(), "bias": exit_gate.bias.detach().cpu()},
            str(out_dir / "exit_gate.safetensors"),
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="slot_delta_3to1")
    parser.add_argument("--init-checkpoint-dir", required=True)
    parser.add_argument("--pw-train", type=Path, default=Path("data/decision/proofwriter_train.jsonl"))
    parser.add_argument("--pw-eval", type=Path, default=Path("data/decision/proofwriter_eval.jsonl"))
    parser.add_argument("--when2call-eval", type=Path, default=Path("data/decision/when2call_eval.jsonl"))
    parser.add_argument("--decision-train", type=Path, default=Path("data/decision/train.jsonl"))
    parser.add_argument("--decision-ood", type=Path, default=Path("data/decision/eval_ood.jsonl"))
    parser.add_argument("--empty-ood", type=Path, default=Path("data/decision/empty_shelf_eval_ood.jsonl"))
    parser.add_argument("--mojo-train", type=Path, default=Path("data/loop/pure_mojo_train.jsonl"))
    parser.add_argument("--dimension", type=int, default=512)
    parser.add_argument("--hirpa-layers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-passes", type=int, default=4)
    parser.add_argument("--entropy-weight", type=float, default=0.05)
    parser.add_argument("--ponder-cost-weight", type=float, default=0.0)
    parser.add_argument("--pw-thought-mix", type=float, default=0.0)
    parser.add_argument("--pw-thought-loss-weight", type=float, default=-1.0)
    parser.add_argument("--pw-thought-eval-count", type=int, default=120)
    parser.add_argument("--max-thought-tokens", type=int, default=96)
    parser.add_argument("--decision-weight", type=float, default=0.5)
    parser.add_argument("--empty-weight", type=float, default=0.35)
    parser.add_argument("--other-weight", type=float, default=0.5)
    parser.add_argument("--empty-train", type=Path, default=None)
    parser.add_argument("--stimulus-path", default="")
    parser.add_argument("--geometry-weight", type=float, default=0.5)
    parser.add_argument("--contrast-weight", type=float, default=0.5)
    parser.add_argument("--skip-stimulus-roles", default="byte_contract")
    parser.add_argument("--w2c-train", type=Path, default=None)
    parser.add_argument("--w2c-count", type=int, default=10)
    parser.add_argument("--pw-contrast-groups", action="store_true")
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
    row = run_proofwriter_ouro(
        arm_name=args.arm,
        init_checkpoint_dir=args.init_checkpoint_dir,
        pw_train_path=args.pw_train,
        pw_eval_path=args.pw_eval,
        when2call_eval_path=args.when2call_eval,
        decision_train_path=args.decision_train,
        decision_ood_path=args.decision_ood,
        empty_ood_path=args.empty_ood,
        mojo_train_path=args.mojo_train,
        dimension=args.dimension,
        hirpa_layers=args.hirpa_layers,
        steps=args.steps,
        batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size,
        learning_rate=args.learning_rate,
        max_passes=args.max_passes,
        entropy_weight=args.entropy_weight,
        ponder_cost_weight=args.ponder_cost_weight,
        pw_thought_mix=args.pw_thought_mix,
        pw_thought_eval_count=args.pw_thought_eval_count,
        max_thought_tokens=args.max_thought_tokens,
        decision_weight=args.decision_weight,
        empty_weight=args.empty_weight,
        other_weight=args.other_weight,
        empty_train_path=args.empty_train,
        stimulus_path=args.stimulus_path,
        geometry_weight=args.geometry_weight,
        contrast_weight=args.contrast_weight,
        skip_stimulus_roles=args.skip_stimulus_roles,
        w2c_train_path=args.w2c_train,
        w2c_count=args.w2c_count,
        pw_contrast_groups=args.pw_contrast_groups,
        eval_count=args.eval_count,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        device=device,
        pw_thought_loss_weight=(
            args.pw_thought_loss_weight if args.pw_thought_loss_weight >= 0.0 else None
        ),
    )
    print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
