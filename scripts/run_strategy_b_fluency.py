"""Strategy B: 3-pillar anti-memorization bilingual fluency + visual grounding trainer."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from scripts.eval_visual_cortex import evaluate_visual_cortex
from scripts.run_live_cls_pilot import (
    _build_grad_scaler,
    _build_pilot_optimizer,
    _compute_batched_sleep_loss,
    _pack_ambient_batch,
    _pad_weighted_batch,
    _read_jsonl,
    _resolve_amp_dtype,
    _run_grad_step,
    _sample_anchor_example,
    evaluate_ambient_heldout_bpb,
    evaluate_frozen_canaries,
)
from scripts.run_25m_pure_pilot import _build_scaled_arm
from src.torch_hirpa.cognitive_core.checkpoint import save_cognitive_checkpoint
from scripts.eval_decision_suite import load_decision_jsonl
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.masked_corpus import (
    assert_zero_boilerplate,
    pack_masked_template_batch,
)
from src.torch_hirpa.cognitive_core.speech_protocol import (
    load_state_dict_upgrading_protocol,
    rewrite_legacy_dialogue_text,
    sample_external_speakers,
)
from src.torch_hirpa.cognitive_core.vision import detect_visual_stem_kind
from src.torch_hirpa.cognitive_core.visual_losses import compute_paired_visual_loss
from src.torch_hirpa.cognitive_core.visual_stimuli import (
    FontPool,
    load_photo_caption_pairs,
    sample_random_visual_stimulus,
)


def _iter_hf_text_stream(dataset_id: str, config_name: str, text_field: str) -> Iterator[str]:
    from datasets import load_dataset

    while True:
        kwargs: dict[str, Any] = {"split": "train", "streaming": True}
        if config_name:
            kwargs["name"] = config_name
        stream = load_dataset(dataset_id, **kwargs)
        for row in stream:
            text = str(row.get(text_field, "")).strip()
            if len(text) >= 80:
                yield text


class BilingualStreamPacker:
    def __init__(
        self,
        ko_dataset: str,
        ko_config: str,
        en_dataset: str,
        en_config: str,
        tokenizer: ProtectedByteSubwordTokenizer,
    ) -> None:
        self.ko_dataset = ko_dataset
        self.ko_config = ko_config
        self.en_dataset = en_dataset
        self.en_config = en_config
        self.tokenizer = tokenizer
        self.ko_iterator = _iter_hf_text_stream(ko_dataset, ko_config, "text")
        self.en_iterator = _iter_hf_text_stream(en_dataset, en_config, "text")
        self.buffer: list[int] = []
        self.next_is_korean = True

    def _next_document(self, is_korean: bool) -> str:
        for attempt in range(5):
            try:
                iterator = self.ko_iterator if is_korean else self.en_iterator
                return next(iterator)
            except Exception as error:
                if attempt == 4:
                    raise
                print(
                    f"[stream-retry] is_korean={is_korean} attempt={attempt + 1} error={error}",
                    flush=True,
                )
                time.sleep(min(30.0, 2.0 ** attempt))
                if is_korean:
                    self.ko_iterator = _iter_hf_text_stream(self.ko_dataset, self.ko_config, "text")
                else:
                    self.en_iterator = _iter_hf_text_stream(self.en_dataset, self.en_config, "text")
        raise RuntimeError("Unreachable stream retry state")

    def next_batch(self, batch_size: int, sequence_length: int) -> tuple[list[list[int]], list[list[float]]]:
        target_length = sequence_length + 1
        token_batch: list[list[int]] = []
        weight_batch: list[list[float]] = []
        for _ in range(batch_size):
            while len(self.buffer) < target_length:
                is_korean = self.next_is_korean
                self.next_is_korean = not self.next_is_korean
                raw_text = self._next_document(is_korean).replace("<", " ").replace(">", " ")
                encoded = self.tokenizer.encode(f"<data>{raw_text}<EOS>")
                self.buffer.extend(encoded)
            chunk = self.buffer[:target_length]
            del self.buffer[:sequence_length]
            token_batch.append(chunk)
            weight_batch.append([1.0] * len(chunk))
        return token_batch, weight_batch


def _compute_cosine_learning_rate(
    step_index: int,
    total_steps: int,
    warmup_steps: int,
    peak_learning_rate: float,
    min_learning_rate: float,
) -> float:
    if step_index < warmup_steps:
        return peak_learning_rate * float(step_index + 1) / float(max(1, warmup_steps))
    progress = float(step_index - warmup_steps) / float(max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
    return min_learning_rate + (peak_learning_rate - min_learning_rate) * cosine


def _update_optimizer_learning_rate(
    optimizer: torch.optim.Optimizer,
    base_learning_rate: float,
    group_multipliers: list[float],
) -> None:
    for group, multiplier in zip(optimizer.param_groups, group_multipliers):
        group["lr"] = base_learning_rate * multiplier


def _compute_lm_loss(
    model: nn.Module,
    token_batch: list[list[int]],
    weight_batch: list[list[float]],
    device: torch.device,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)
    batch_tensor = torch.tensor(token_batch, dtype=torch.long, device=device)
    weights = torch.tensor(weight_batch, dtype=torch.float32, device=device)[:, 1:]
    inputs = batch_tensor[:, :-1]
    targets = batch_tensor[:, 1:]
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        logits = model(inputs).float()
    per_token = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        reduction="none",
    ).reshape_as(targets)
    return (per_token * weights).sum() / weights.sum().clamp_min(1.0)


def _load_visual_phrases(phrases_path: str) -> dict[str, list[str]] | None:
    if not phrases_path or not Path(phrases_path).exists():
        return None
    loaded = json.loads(Path(phrases_path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        return None
    return {
        key: [str(item) for item in value]
        for key, value in loaded.items()
        if isinstance(value, list) and value
    }


def _load_masked_sources(
    masked_paths_csv: str,
    max_segment_repeat: int = 3,
) -> list[list[dict[str, Any]]]:
    sources: list[list[dict[str, Any]]] = []
    for raw_path in masked_paths_csv.split(","):
        cleaned = raw_path.strip()
        if cleaned and Path(cleaned).exists():
            source_path = Path(cleaned)
            assert_zero_boilerplate(source_path, max_segment_repeat=max_segment_repeat)
            rows = _read_jsonl(source_path)
            if rows:
                sources.append(rows)
    return sources


def _save_run_checkpoint(
    model: nn.Module,
    exit_gate: nn.Linear,
    directory: Path,
    metadata: dict[str, Any],
) -> None:
    save_cognitive_checkpoint(model, directory, metadata=metadata)
    save_file(
        {"weight": exit_gate.weight.detach().cpu(), "bias": exit_gate.bias.detach().cpu()},
        str(directory / "exit_gate.safetensors"),
    )


def _upload_backup_snapshot(
    output_directory: Path,
    summary_payload: dict[str, Any],
    repo_id: str,
    prefix: str,
    include_best: bool,
) -> None:
    if not repo_id:
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        folders = ("latest", "best_fluency") if include_best else ("latest",)
        for folder in folders:
            checkpoint_directory = output_directory / folder
            if (checkpoint_directory / "model.safetensors").exists():
                api.upload_folder(
                    folder_path=str(checkpoint_directory),
                    path_in_repo=f"checkpoints/{prefix}_{folder}",
                    repo_id=repo_id,
                    repo_type="dataset",
                    commit_message=f"Checkpoint {prefix} {folder} step {summary_payload.get('completed_steps', 0)}",
                )
        summary_path = output_directory / "strategy_b_summary.json"
        summary_path.write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        api.upload_file(
            path_or_fileobj=str(summary_path),
            path_in_repo=f"pilot_runs/{prefix}/strategy_b_summary.json",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Update {prefix} summary step {summary_payload.get('completed_steps', 0)}",
        )
        print(f"[hf-backup ok] repo={repo_id} prefix={prefix} include_best={include_best}", flush=True)
    except Exception as error:
        print(f"[hf-backup warn] upload skipped due to error: {error}", flush=True)


def _pick_masked_source(
    masked_sources: list[list[dict[str, Any]]],
    source_weights: list[float],
    rng: random.Random,
) -> list[dict[str, Any]]:
    roll = rng.random() * sum(source_weights)
    for source, weight in zip(masked_sources, source_weights):
        roll -= weight
        if roll <= 0.0:
            return source
    return masked_sources[-1]


def _pack_dialogue_batch(
    rows: list[dict[str, Any]],
    cursor: int,
    batch_size: int,
    sequence_length: int,
    tokenizer: ProtectedByteSubwordTokenizer,
    rng: random.Random,
) -> tuple[list[list[int]], list[list[float]], int]:
    if not tokenizer.enable_multi_party_speech:
        return _pack_ambient_batch(rows, cursor, batch_size, sequence_length, tokenizer)
    target_length = max(2, sequence_length + 1)
    token_batch: list[list[int]] = []
    weight_batch: list[list[float]] = []
    row_count = len(rows)
    for _ in range(max(1, batch_size)):
        packed: list[int] = []
        while len(packed) < target_length:
            row = rows[cursor % row_count]
            cursor += 1
            rewritten = rewrite_legacy_dialogue_text(str(row["text"]), rng)
            encoded = tokenizer.encode(rewritten)
            if not encoded:
                continue
            packed.extend(encoded)
            if encoded[-1] != RoleTokenIDs.EOS:
                packed.append(RoleTokenIDs.EOS)
        sliced = packed[:target_length]
        token_batch.append(sliced)
        weight_batch.append([1.0] * len(sliced))
    return token_batch, weight_batch, cursor


def _permute_external_speech_tokens(
    token_ids: list[int],
    tokenizer: ProtectedByteSubwordTokenizer,
    rng: random.Random,
) -> list[int]:
    if not tokenizer.enable_multi_party_speech:
        return token_ids
    external_token = RoleTokenIDs.speech_id(sample_external_speakers(1, rng)[0])
    return [external_token if token_id == RoleTokenIDs.SPEECH else token_id for token_id in token_ids]


def run_strategy_b(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    amp_dtype = _resolve_amp_dtype(device, args.amp_dtype)
    use_grad_scaler = device.type == "cuda" and amp_dtype == torch.float16
    output_directory = Path(args.output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)

    enable_multi_party = args.speech_protocol == "multiparty"
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=enable_multi_party)
    dimension = 128 if args.tiny_smoke else args.dimension
    layers = 4 if args.tiny_smoke else args.hirpa_layers
    model, kind = _build_scaled_arm("slot_delta_3to1", tokenizer.vocab_size, dimension, layers, device)
    exit_gate = nn.Linear(dimension, 1).to(device)

    if args.init_checkpoint_dir and not args.tiny_smoke:
        init_directory = Path(args.init_checkpoint_dir)
        state_dict = load_file(str(init_directory / "model.safetensors"), device=str(device))
        checkpoint_stem = detect_visual_stem_kind(state_dict)
        if args.enable_vision:
            model.attach_visual_cortex(stem_kind=args.visual_stem)
        elif checkpoint_stem is not None:
            model.attach_visual_cortex(stem_kind=checkpoint_stem)
        upgraded_protocol, swapped, previous_stem = load_state_dict_upgrading_protocol(
            model, state_dict, seed=args.seed
        )
        if upgraded_protocol:
            print(
                f"[speech] upgraded vocab 268 -> {tokenizer.vocab_size} (<speech:0..15>) while preserving core weights",
                flush=True,
            )
        if swapped:
            print(
                f"[vision] swapped visual stem ({previous_stem} -> {args.visual_stem}) while strictly preserving core weights",
                flush=True,
            )
        gate_path = init_directory / "exit_gate.safetensors"
        if gate_path.exists():
            gate_state = load_file(str(gate_path), device=str(device))
            exit_gate.weight.data.copy_(gate_state["weight"])
            exit_gate.bias.data.copy_(gate_state["bias"])
    else:
        if args.enable_vision:
            model.attach_visual_cortex(stem_kind=args.visual_stem)
        nn.init.zeros_(exit_gate.weight)
        nn.init.constant_(exit_gate.bias, -1.1)

    reference_model = copy.deepcopy(model).to(device)
    reference_model.eval()
    for parameter in reference_model.parameters():
        parameter.requires_grad_(False)

    heldout_ambient = _read_jsonl(Path(args.ambient_heldout)) if args.ambient_heldout else []
    dialogue_rows: list[dict[str, Any]] = []
    if args.dialogue_train:
        dialogue_path = Path(args.dialogue_train)
        assert_zero_boilerplate(dialogue_path, max_segment_repeat=args.max_segment_repeat)
        dialogue_rows = _read_jsonl(dialogue_path)
    masked_sources = _load_masked_sources(
        args.masked_sources, max_segment_repeat=args.max_segment_repeat
    )
    decision_train = load_decision_jsonl(Path(args.decision_train)) if args.decision_train else []
    proofwriter_train = load_decision_jsonl(Path(args.pw_train)) if args.pw_train else []
    empty_train = load_decision_jsonl(Path(args.empty_train)) if args.empty_train else []
    decision_ood = load_decision_jsonl(Path(args.decision_ood)) if args.decision_ood else []
    empty_ood = load_decision_jsonl(Path(args.empty_ood)) if args.empty_ood else []
    proofwriter_eval = load_decision_jsonl(Path(args.pw_eval))[: args.pw_eval_limit] if args.pw_eval else []
    if args.tiny_smoke:
        heldout_ambient = heldout_ambient[:4]
        decision_ood = decision_ood[:4]
        empty_ood = empty_ood[:4]
        proofwriter_eval = proofwriter_eval[:4]

    stream_packer: BilingualStreamPacker | None = None
    if args.enable_hf_stream and not args.tiny_smoke:
        stream_packer = BilingualStreamPacker(
            args.ko_stream_dataset,
            args.ko_stream_config,
            args.en_stream_dataset,
            args.en_stream_config,
            tokenizer,
        )

    visual_mix = args.visual_mix if args.enable_vision else 0.0
    font_pool = FontPool() if visual_mix > 0.0 else None
    visual_phrases = _load_visual_phrases(args.visual_phrases_json)
    visual_photo_paths: list[Path] = []
    visual_photo_caption_pairs: list[tuple[Path, list[str]]] = []
    if args.visual_photo_dir and Path(args.visual_photo_dir).exists():
        photo_directory = Path(args.visual_photo_dir)
        for pattern in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            visual_photo_paths.extend(photo_directory.rglob(pattern))
        visual_photo_caption_pairs = load_photo_caption_pairs(photo_directory)

    optimizer = _build_pilot_optimizer(
        model, kind, args.learning_rate, visual_lr_multiplier=args.visual_lr_multiplier
    )
    group_multipliers = [group["lr"] / max(1e-12, args.learning_rate) for group in optimizer.param_groups]
    scaler = _build_grad_scaler(use_grad_scaler)

    bytes_per_language_step = args.batch_size * args.sequence_length
    total_micro_steps = (
        args.bench_steps
        if args.bench_steps > 0
        else max(1, int(args.target_megabytes * 1024 * 1024 / max(1, bytes_per_language_step)))
    )
    warmup_steps = min(args.warmup_steps, max(1, total_micro_steps // 10))
    max_anchor_tokens = args.batch_size * args.sequence_length

    baseline_bpb = (
        evaluate_ambient_heldout_bpb(model, tokenizer, heldout_ambient, device, amp_dtype)
        if heldout_ambient
        else 0.0
    )
    baseline_canary = (
        evaluate_frozen_canaries(
            model,
            exit_gate,
            tokenizer,
            decision_ood,
            empty_ood,
            proofwriter_eval,
            1 if args.tiny_smoke else args.max_passes,
            args.rc_eval_count,
            device,
            args.tiny_smoke,
        )
        if decision_ood
        else {}
    )
    print(
        f"[strategy-b start] device={device} amp={amp_dtype} target_steps={total_micro_steps} "
        f"baseline_bpb={baseline_bpb:.4f} baseline_canary={baseline_canary} "
        f"masked_sources={[len(source) for source in masked_sources]} stream={stream_packer is not None}",
        flush=True,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    masked_source_weights = [math.sqrt(float(len(source))) for source in masked_sources]
    dialogue_cursor = 0
    accum_count = 0
    bytes_seen = 0
    visual_steps_seen = 0
    running_loss = 0.0
    best_bpb = baseline_bpb if baseline_bpb > 0.0 else float("inf")
    eval_history: list[dict[str, Any]] = []
    start_time = time.perf_counter()
    completed_steps = 0
    stopped_by_wall_cap = False

    for step in range(total_micro_steps):
        current_learning_rate = _compute_cosine_learning_rate(
            step, total_micro_steps, warmup_steps, args.learning_rate, args.min_learning_rate
        )
        _update_optimizer_learning_rate(optimizer, current_learning_rate, group_multipliers)

        roll = rng.random()
        if visual_mix > 0.0 and font_pool is not None and roll < visual_mix:
            stimulus = sample_random_visual_stimulus(
                font_pool,
                rng,
                photo_paths=visual_photo_paths or None,
                photo_caption_pairs=visual_photo_caption_pairs or None,
                extra_phrases_by_language=visual_phrases,
            )
            loss, _visual_metrics = compute_paired_visual_loss(
                model, stimulus, tokenizer, device, amp_dtype=amp_dtype
            )
            visual_steps_seen += 1
        elif roll < visual_mix + args.anchor_mix:
            anchor_sequences: list[list[int]] = []
            anchor_weights: list[list[float]] = []
            max_length = 0
            for _ in range(args.batch_size):
                example = _sample_anchor_example(
                    decision_train, proofwriter_train, empty_train, rng, tokenizer
                )
                prompt_tokens = _permute_external_speech_tokens(list(example.prompt_ids), tokenizer, rng)
                sequence = prompt_tokens + list(example.target_ids)
                candidate_length = max(max_length, len(sequence))
                if anchor_sequences and (len(anchor_sequences) + 1) * candidate_length > max_anchor_tokens:
                    break
                anchor_sequences.append(sequence)
                anchor_weights.append(
                    [0.0] * len(prompt_tokens) + [1.0] * len(example.target_ids)
                )
                max_length = candidate_length
            token_batch, weight_batch = _pad_weighted_batch(anchor_sequences, anchor_weights)
            loss = _compute_batched_sleep_loss(
                model,
                reference_model,
                token_batch,
                weight_batch,
                args.anchor_kl_beta,
                device,
                amp_dtype,
            )
            bytes_seen += sum(len(row) for row in token_batch)
        else:
            language_roll = rng.random()
            if masked_sources and (language_roll < args.masked_share or (stream_packer is None and not dialogue_rows)):
                chosen_source = _pick_masked_source(masked_sources, masked_source_weights, rng)
                token_batch, weight_batch = pack_masked_template_batch(
                    chosen_source,
                    args.batch_size,
                    args.sequence_length,
                    tokenizer,
                    rng,
                )
            elif stream_packer is not None and (
                not dialogue_rows or language_roll >= args.masked_share + args.dialogue_share
            ):
                token_batch, weight_batch = stream_packer.next_batch(
                    args.batch_size, args.sequence_length
                )
            elif dialogue_rows:
                token_batch, weight_batch, dialogue_cursor = _pack_dialogue_batch(
                    dialogue_rows,
                    dialogue_cursor,
                    args.batch_size,
                    args.sequence_length,
                    tokenizer,
                    rng,
                )
            else:
                example = _sample_anchor_example(
                    decision_train, proofwriter_train, empty_train, rng, tokenizer
                )
                sequence = list(example.prompt_ids) + list(example.target_ids)
                weights = [0.0] * len(example.prompt_ids) + [1.0] * len(example.target_ids)
                token_batch, weight_batch = _pad_weighted_batch([sequence], [weights])
            loss = _compute_lm_loss(model, token_batch, weight_batch, device, amp_dtype)
            bytes_seen += sum(len(row) for row in token_batch)

        running_loss += float(loss.item())
        elapsed_now = time.perf_counter() - start_time
        wall_cap_reached = args.max_wall_hours > 0.0 and elapsed_now >= args.max_wall_hours * 3600.0
        is_last_step = step == total_micro_steps - 1 or wall_cap_reached
        accum_count = _run_grad_step(
            loss,
            model,
            optimizer,
            scaler,
            args.grad_accum,
            accum_count,
            is_last_step,
        )
        completed_steps = step + 1

        if args.log_every > 0 and (completed_steps % args.log_every == 0 or is_last_step):
            bytes_per_second = bytes_seen / max(1e-6, elapsed_now)
            print(
                f"[progress step={completed_steps}/{total_micro_steps}] "
                f"elapsed={elapsed_now / 60.0:.1f}m mb={bytes_seen / (1024.0 * 1024.0):.2f} "
                f"vis_steps={visual_steps_seen} loss={running_loss / completed_steps:.4f} "
                f"lr={current_learning_rate:.2e} kb_s={bytes_per_second / 1024.0:.1f}",
                flush=True,
            )

        is_eval_step = (
            args.eval_every > 0
            and (completed_steps % args.eval_every == 0 or is_last_step)
            and args.bench_steps == 0
        )
        if is_eval_step:
            elapsed = time.perf_counter() - start_time
            megabytes_seen = bytes_seen / (1024.0 * 1024.0)
            current_bpb = (
                evaluate_ambient_heldout_bpb(model, tokenizer, heldout_ambient, device, amp_dtype)
                if heldout_ambient
                else 0.0
            )
            current_canary = (
                evaluate_frozen_canaries(
                    model,
                    exit_gate,
                    tokenizer,
                    decision_ood,
                    empty_ood,
                    proofwriter_eval,
                    1 if args.tiny_smoke else args.max_passes,
                    args.rc_eval_count,
                    device,
                    args.tiny_smoke,
                )
                if decision_ood
                else {}
            )
            visual_summary: dict[str, Any] = {}
            if args.enable_vision:
                visual_report = evaluate_visual_cortex(
                    model,
                    tokenizer,
                    device,
                    text_sample_count=8 if args.tiny_smoke else 24,
                    shape_sample_count=8 if args.tiny_smoke else 24,
                    seed=args.seed + step,
                    max_decode_bytes=12,
                    decode_limit=4,
                )
                visual_summary = {
                    "sighted_bpb": visual_report["sighted_bpb"],
                    "shape_scene_bpb": visual_report["shape_scene_bpb"],
                    "blind_vs_sighted_bpb_gain": visual_report["blind_vs_sighted_bpb_gain"],
                    "unseen_text_character_f1": visual_report["unseen_text_character_f1"],
                    "occlusion_abstain_auroc": visual_report["occlusion_abstain_auroc"],
                }
            record = {
                "step": completed_steps,
                "elapsed_sec": round(elapsed, 1),
                "megabytes_seen": round(megabytes_seen, 2),
                "visual_steps_seen": visual_steps_seen,
                "mean_loss": round(running_loss / max(1, completed_steps), 4),
                "learning_rate": current_learning_rate,
                "ambient_heldout_bpb": round(current_bpb, 4),
                "canary": current_canary,
                "visual": visual_summary,
            }
            eval_history.append(record)
            print(f"[eval step={completed_steps}] {json.dumps(record, ensure_ascii=False)}", flush=True)
            _save_run_checkpoint(model, exit_gate, output_directory / "latest", metadata=record)
            improved_best = False
            if current_bpb > 0.0 and current_bpb < best_bpb:
                best_bpb = current_bpb
                improved_best = True
                _save_run_checkpoint(model, exit_gate, output_directory / "best_fluency", metadata=record)
            interim_summary = {
                "completed_steps": completed_steps,
                "total_steps": total_micro_steps,
                "total_elapsed_sec": round(elapsed, 2),
                "megabytes_seen": round(megabytes_seen, 3),
                "visual_steps_seen": visual_steps_seen,
                "baseline_bpb": round(baseline_bpb, 4),
                "best_bpb": round(best_bpb, 4) if best_bpb < float("inf") else 0.0,
                "eval_history": eval_history,
            }
            _upload_backup_snapshot(
                output_directory,
                interim_summary,
                args.hf_backup_repo,
                args.hf_backup_prefix,
                include_best=improved_best,
            )
            model.train()

        if wall_cap_reached:
            stopped_by_wall_cap = True
            print(f"[wall-cap] reached {args.max_wall_hours:.2f}h at step {completed_steps}", flush=True)
            break

    total_elapsed = time.perf_counter() - start_time
    bytes_per_second = bytes_seen / max(1e-6, total_elapsed)
    hours_per_gigabyte = (1024.0 * 1024.0 * 1024.0) / max(1.0, bytes_per_second) / 3600.0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024.0**3) if device.type == "cuda" else 0.0
    )
    summary = {
        "completed_steps": completed_steps,
        "total_steps": total_micro_steps,
        "stopped_by_wall_cap": stopped_by_wall_cap,
        "total_elapsed_sec": round(total_elapsed, 2),
        "megabytes_seen": round(bytes_seen / (1024.0 * 1024.0), 3),
        "visual_steps_seen": visual_steps_seen,
        "bytes_per_second": round(bytes_per_second, 1),
        "estimated_hours_per_gb": round(hours_per_gigabyte, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "baseline_bpb": round(baseline_bpb, 4),
        "best_bpb": round(best_bpb, 4) if best_bpb < float("inf") else 0.0,
        "eval_history": eval_history,
    }
    (output_directory / "strategy_b_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[strategy-b done] {json.dumps({k: v for k, v in summary.items() if k != 'eval_history'})}", flush=True)
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Strategy B 3-pillar fluency + visual grounding trainer.")
    parser.add_argument("--init-checkpoint-dir", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ambient-heldout", default="")
    parser.add_argument("--dialogue-train", default="")
    parser.add_argument("--masked-sources", default="")
    parser.add_argument("--max-segment-repeat", type=int, default=3)
    parser.add_argument("--enable-hf-stream", action="store_true")
    parser.add_argument("--ko-stream-dataset", default="minpeter/fineweb-2-edu-korean")
    parser.add_argument("--ko-stream-config", default="")
    parser.add_argument("--en-stream-dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--en-stream-config", default="sample-10BT")
    parser.add_argument("--decision-train", default="")
    parser.add_argument("--pw-train", default="")
    parser.add_argument("--empty-train", default="")
    parser.add_argument("--decision-ood", default="")
    parser.add_argument("--empty-ood", default="")
    parser.add_argument("--pw-eval", default="")
    parser.add_argument("--pw-eval-limit", type=int, default=180)
    parser.add_argument("--rc-eval-count", type=int, default=32)
    parser.add_argument("--dimension", type=int, default=768)
    parser.add_argument("--hirpa-layers", type=int, default=16)
    parser.add_argument("--max-passes", type=int, default=4)
    parser.add_argument("--target-megabytes", type=float, default=600.0)
    parser.add_argument("--bench-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=1024)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=6e-5)
    parser.add_argument("--min-learning-rate", type=float, default=1e-5)
    parser.add_argument("--visual-lr-multiplier", type=float, default=10.0)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--anchor-mix", type=float, default=0.15)
    parser.add_argument("--anchor-kl-beta", type=float, default=0.03)
    parser.add_argument("--masked-share", type=float, default=0.20)
    parser.add_argument("--dialogue-share", type=float, default=0.10)
    parser.add_argument("--enable-vision", action="store_true")
    parser.add_argument("--visual-stem", choices=("clifford", "conv"), default="clifford")
    parser.add_argument("--speech-protocol", choices=("legacy", "multiparty"), default="legacy")
    parser.add_argument("--visual-mix", type=float, default=0.12)
    parser.add_argument("--visual-photo-dir", default="")
    parser.add_argument("--visual-phrases-json", default="")
    parser.add_argument("--eval-every", type=int, default=4000)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--max-wall-hours", type=float, default=0.0)
    parser.add_argument("--hf-backup-repo", default="")
    parser.add_argument("--hf-backup-prefix", default="strategy_b_v1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp-dtype", default="bf16")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--tiny-smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    run_strategy_b(_parse_args())


if __name__ == "__main__":
    main()
