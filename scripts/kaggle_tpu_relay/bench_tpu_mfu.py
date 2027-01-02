"""Gate E5: Kaggle TPU v5e-8 MFU benchmark for pure-JAX HIRPA presets.

Compares head_dim=32 vs head_dim=128, nilpotent WY vs solve_triangular,
and Muon+AdamW vs AdamW across all available JAX/TPU devices in bf16.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

TPU_V5E_BF16_PEAK_TFLOPS_PER_CHIP = 197.0


def _ensure_repo_on_path() -> None:
    for parent in Path(__file__).resolve().parents:
        if (parent / "scripts" / "kaggle_tpu_relay" / "jax_hirpa.py").exists():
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

from scripts.kaggle_tpu_relay.jax_hirpa import (  # noqa: E402
    PRESETS,
    ROLE_ANSWER,
    ROLE_DATA,
    ROLE_EOS,
    ROLE_OBS,
    ROLE_SPEECH,
    ROLE_SPEECH_EXTERNAL_END,
    ROLE_SPEECH_EXTERNAL_START,
    JaxHirpaConfig,
    adamw_step,
    compute_ouro_decoupled_loss,
    count_params,
    forward_loop_passes,
    infer_kind_ids,
    init_adamw,
    init_muon_adamw,
    init_params,
    muon_adamw_step,
)


def estimate_train_flops_per_byte(
    config: JaxHirpaConfig,
    sequence_length: int,
    max_passes: int,
) -> float:
    model_dim = float(config.model_dimension)
    ffn_dim = float(config.ffn_dimension)
    inner_dim = float(config.query_head_count * config.head_dimension)
    kv_dim = float(config.kv_head_count * config.head_dimension)
    gate_rank = float(config.deltanet_gate_rank)

    fa_layers = (
        config.physical_layer_count // config.full_attention_interval
        if config.full_attention_interval > 0
        else 0
    )
    dn_layers = config.physical_layer_count - fa_layers

    dn_proj_params = (
        model_dim * 3.0 * inner_dim
        + model_dim * gate_rank
        + gate_rank * inner_dim
        + inner_dim * model_dim
    )
    fa_proj_params = model_dim * (inner_dim + 2.0 * kv_dim) + inner_dim * model_dim
    ffn_params = 3.0 * model_dim * ffn_dim
    lm_head_params = model_dim * float(config.vocab_size)

    forward_flops = (
        float(max_passes)
        * (
            float(dn_layers * config.mixer_loop_count) * (2.0 * dn_proj_params + 4.0 * inner_dim * float(config.head_dimension))
            + float(fa_layers * config.mixer_loop_count) * (2.0 * fa_proj_params + 2.0 * float(sequence_length) * inner_dim)
            + float(config.physical_layer_count) * 2.0 * ffn_params
            + 2.0 * lm_head_params
        )
    )
    return 3.0 * forward_flops


def _replicate_across_devices(tree: Any, devices: list[Any]) -> Any:
    device_count = len(devices)
    mesh = jax.sharding.Mesh(np.array(devices), ("data",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
    return jax.tree_util.tree_map(
        lambda leaf: jax.device_put(
            jnp.broadcast_to(jnp.asarray(leaf)[None, ...], (device_count, *np.shape(leaf))),
            sharding,
        ),
        tree,
    )


def _build_synthetic_multiparty_batch(
    rng: np.random.Generator,
    device_count: int,
    per_device_batch: int,
    sequence_length: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    tokens = rng.integers(32, 126, size=(device_count, per_device_batch, sequence_length + 1), dtype=np.int32)
    tokens[:, :, 0] = ROLE_OBS
    if sequence_length > 16:
        tokens[:, :, sequence_length // 4] = ROLE_SPEECH
        tokens[:, :, sequence_length // 2] = ROLE_SPEECH_EXTERNAL_START
        tokens[:, :, (3 * sequence_length) // 4] = ROLE_DATA
        tokens[:, :, sequence_length - 4] = ROLE_ANSWER
    tokens[:, :, -1] = ROLE_EOS
    input_ids = jnp.asarray(tokens[:, :, :-1])
    target_ids = jnp.asarray(tokens[:, :, 1:])
    loss_mask = jnp.ones_like(target_ids, dtype=bool)
    return input_ids, target_ids, loss_mask


def benchmark_arm(
    arm_name: str,
    config: JaxHirpaConfig,
    sequence_length: int,
    per_device_batch: int,
    max_passes: int,
    optimizer_name: str,
    warmup_steps: int,
    timed_steps: int,
    compute_dtype: jnp.dtype,
    devices: list[Any],
    seed: int,
) -> dict[str, Any]:
    device_count = len(devices)
    params = init_params(jax.random.PRNGKey(seed), config)
    param_count = count_params(params)
    opt_state = init_muon_adamw(params) if optimizer_name == "muon" else init_adamw(params)

    rng = np.random.default_rng(seed)
    input_ids, target_ids, loss_mask = _build_synthetic_multiparty_batch(
        rng, device_count, per_device_batch, sequence_length
    )

    sample_kinds = np.asarray(infer_kind_ids(input_ids[0, :1]))[0]
    multiparty_ok = True
    if sequence_length > 16:
        multiparty_ok = bool(
            sample_kinds[0] == 8
            and sample_kinds[sequence_length // 4] == 2
            and sample_kinds[sequence_length // 2] == 2
            and sample_kinds[(3 * sequence_length) // 4] == 5
            and sample_kinds[sequence_length - 4] == 7
        )

    def single_step(
        cur_params: Any,
        cur_opt: Any,
        inp: jax.Array,
        tgt: jax.Array,
        mask: jax.Array,
    ) -> tuple[Any, Any, jax.Array]:
        def loss_fn(p: Any) -> jax.Array:
            _h, pass_logits, exit_probs = forward_loop_passes(
                p, config, inp, max_passes=max_passes, compute_dtype=compute_dtype
            )
            total, _task_ce, _entropy = compute_ouro_decoupled_loss(
                pass_logits, exit_probs, tgt, mask
            )
            return total

        loss_val, grads = jax.value_and_grad(loss_fn)(cur_params)
        grads = jax.lax.pmean(grads, axis_name="data")
        loss_val = jax.lax.pmean(loss_val, axis_name="data")
        if optimizer_name == "muon":
            new_params, new_opt = muon_adamw_step(
                cur_params, cur_opt, grads, muon_learning_rate=0.02, adamw_learning_rate=3e-4
            )
        else:
            new_params, new_opt = adamw_step(cur_params, cur_opt, grads, learning_rate=3e-4)
        return new_params, new_opt, loss_val

    pmap_step = jax.pmap(single_step, axis_name="data")
    rep_params = _replicate_across_devices(params, devices)
    rep_opt = _replicate_across_devices(opt_state, devices)
    data_sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(np.array(devices), ("data",)),
        jax.sharding.PartitionSpec("data"),
    )
    input_ids = jax.device_put(input_ids, data_sharding)
    target_ids = jax.device_put(target_ids, data_sharding)
    loss_mask = jax.device_put(loss_mask, data_sharding)

    compile_start = time.perf_counter()
    losses: list[float] = []
    for _ in range(warmup_steps):
        rep_params, rep_opt, loss_rep = pmap_step(rep_params, rep_opt, input_ids, target_ids, loss_mask)
        loss_val = float(jax.block_until_ready(loss_rep)[0])
        losses.append(loss_val)
    compile_seconds = time.perf_counter() - compile_start

    timed_start = time.perf_counter()
    for _ in range(timed_steps):
        rep_params, rep_opt, loss_rep = pmap_step(rep_params, rep_opt, input_ids, target_ids, loss_mask)
    final_loss = float(jax.block_until_ready(loss_rep)[0])
    timed_seconds = time.perf_counter() - timed_start
    losses.append(final_loss)

    step_ms = (timed_seconds / float(max(1, timed_steps))) * 1000.0
    global_batch = device_count * per_device_batch
    bytes_per_step = global_batch * sequence_length
    bytes_per_sec = float(bytes_per_step) / (timed_seconds / float(max(1, timed_steps)))
    train_flops_per_byte = estimate_train_flops_per_byte(config, sequence_length, max_passes)
    achieved_tflops = (bytes_per_sec * train_flops_per_byte) / 1e12
    peak_tflops = TPU_V5E_BF16_PEAK_TFLOPS_PER_CHIP * float(device_count)
    mfu_percent = (achieved_tflops / peak_tflops) * 100.0

    result = {
        "arm": arm_name,
        "params": param_count,
        "head_dimension": config.head_dimension,
        "query_head_count": config.query_head_count,
        "chunk_size": config.chunk_size,
        "use_nilpotent_wy": config.use_nilpotent_wy,
        "optimizer": optimizer_name,
        "max_passes": max_passes,
        "mixer_loop_count": config.mixer_loop_count,
        "sequence_length": sequence_length,
        "global_batch": global_batch,
        "compile_warmup_seconds": round(compile_seconds, 2),
        "step_ms": round(step_ms, 2),
        "bytes_per_sec": round(bytes_per_sec, 1),
        "train_gflops_per_byte": round(train_flops_per_byte / 1e9, 4),
        "achieved_tflops": round(achieved_tflops, 2),
        "peak_tflops_v5e": round(peak_tflops, 1),
        "mfu_percent_v5e": round(mfu_percent, 2),
        "loss_start": round(losses[0], 4),
        "loss_end": round(losses[-1], 4),
        "all_finite": all(np.isfinite(val) for val in losses),
        "multiparty_kind_check_ok": multiparty_ok,
    }
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--sequence-length", type=int, default=1024)
    parser.add_argument("--per-device-batch", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--timed-steps", type=int, default=12)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("/kaggle/working/e5_tpu_mfu_report.json")
        if Path("/kaggle/working").exists()
        else Path("e5_tpu_mfu_report.json"),
    )
    args = parser.parse_args()

    devices = jax.devices()
    backend = jax.default_backend()
    compute_dtype = jnp.bfloat16 if backend in ("tpu", "gpu") else jnp.float32
    print(
        json.dumps(
            {
                "backend": backend,
                "device_count": len(devices),
                "devices": [str(device) for device in devices],
                "compute_dtype": str(compute_dtype),
                "jax_version": jax.__version__,
                "pid": os.getpid(),
            }
        ),
        flush=True,
    )

    if args.smoke:
        arms = [
            ("probe_tiny_nilpotent_muon", PRESETS["probe_tiny"], 64, 2, 1, "muon"),
            (
                "probe_tiny_tri_adamw",
                replace(PRESETS["probe_tiny"], use_nilpotent_wy=False),
                64,
                2,
                1,
                "adamw",
            ),
        ]
        warmup_steps = 1
        timed_steps = 2
    else:
        arms = [
            ("126M_hd32_nilpotent_muon", PRESETS["126M_local_16l"], args.sequence_length, args.per_device_batch, 1, "muon"),
            ("126M_hd128_nilpotent_muon", PRESETS["126M_hd128_16l"], args.sequence_length, args.per_device_batch, 1, "muon"),
            ("126M_hd128_nilpotent_adamw", PRESETS["126M_hd128_16l"], args.sequence_length, args.per_device_batch, 1, "adamw"),
            (
                "126M_hd128_tri_muon",
                replace(PRESETS["126M_hd128_16l"], use_nilpotent_wy=False),
                args.sequence_length,
                args.per_device_batch,
                1,
                "muon",
            ),
            ("126M_hd128_seq2048_muon", PRESETS["126M_hd128_16l"], 2048, max(2, args.per_device_batch // 2), 1, "muon"),
            (
                "486M_hd128_seq1024_muon",
                replace(PRESETS["486M_target_24l"], chunk_size=64),
                args.sequence_length,
                max(2, args.per_device_batch // 2),
                1,
                "muon",
            ),
        ]
        warmup_steps = args.warmup_steps
        timed_steps = args.timed_steps

    reports: list[dict[str, Any]] = []
    for index, (arm_name, config, seq_len, batch_per_dev, passes, opt_name) in enumerate(arms):
        try:
            report = benchmark_arm(
                arm_name=arm_name,
                config=config,
                sequence_length=seq_len,
                per_device_batch=batch_per_dev,
                max_passes=passes,
                optimizer_name=opt_name,
                warmup_steps=warmup_steps,
                timed_steps=timed_steps,
                compute_dtype=compute_dtype,
                devices=devices,
                seed=42 + index,
            )
            reports.append(report)
        except Exception as error:
            failure = {"arm": arm_name, "error": repr(error)}
            print(json.dumps(failure), flush=True)
            reports.append(failure)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"Saved E5 report to {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
