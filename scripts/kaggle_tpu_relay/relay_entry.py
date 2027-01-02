"""Kaggle TPU v5e-8 session-relay runner for pure-JAX ZeroTrustDualDoorHIRPA.

Supports atomic checkpoint + SHA-256 manifest resume across Kaggle's 9-hour
session limit, replicated `jax.pmap` training across all 8 TPU v5e chips, and
optional `use_last_kv` A/B switching.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from scripts.kaggle_tpu_relay.jax_hirpa import (
    PRESETS,
    JaxHirpaConfig,
    adamw_step,
    compute_ouro_decoupled_loss,
    compute_wsd_learning_rate,
    count_params,
    forward_loop_passes,
    init_adamw,
    init_muon_adamw,
    init_params,
    muon_adamw_step,
)
from scripts.kaggle_tpu_relay.relay_config import (
    RelayManifest,
    compute_file_sha256,
    read_relay_manifest,
    remaining_steps_for_session,
    verify_relay_checkpoint,
    write_relay_manifest,
)


def _flatten_pytree(tree: Any) -> dict[str, np.ndarray]:
    leaves, _treedef = jax.tree_util.tree_flatten(tree)
    return {f"leaf_{index:05d}": np.asarray(leaf) for index, leaf in enumerate(leaves)}


def _unflatten_pytree(template: Any, arrays: dict[str, np.ndarray]) -> Any:
    _leaves, treedef = jax.tree_util.tree_flatten(template)
    restored = [jnp.asarray(arrays[f"leaf_{index:05d}"]) for index in range(treedef.num_leaves)]
    return jax.tree_util.tree_unflatten(treedef, restored)


def save_relay_state(
    checkpoint_dir: Path,
    run_id: str,
    preset: str,
    step: int,
    target_steps: int,
    seed: int,
    params: Any,
    opt_state: Any,
    last_eval_summary: dict[str, float],
) -> RelayManifest:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    filename = f"state_step_{step:06d}.npz"
    target_path = checkpoint_dir / filename
    temp_path = checkpoint_dir / f"{filename}.tmp.npz"
    payload = {f"p_{k}": v for k, v in _flatten_pytree(params).items()}
    payload.update({f"o_{k}": v for k, v in _flatten_pytree(opt_state).items()})
    np.savez(temp_path, **payload)
    temp_path.replace(target_path)
    manifest = RelayManifest(
        run_id=run_id,
        preset=preset,
        step=step,
        target_steps=target_steps,
        seed=seed,
        checkpoint_filename=filename,
        checkpoint_sha256=compute_file_sha256(target_path),
        last_eval_summary=last_eval_summary,
    )
    write_relay_manifest(checkpoint_dir / "relay_manifest.json", manifest)
    return manifest


def load_relay_state(
    checkpoint_dir: Path,
    params_template: Any,
    opt_template: Any,
) -> tuple[int, Any, Any, RelayManifest | None]:
    manifest = read_relay_manifest(checkpoint_dir / "relay_manifest.json")
    if manifest is None:
        return 0, params_template, opt_template, None
    checkpoint_path = verify_relay_checkpoint(checkpoint_dir, manifest)
    with np.load(checkpoint_path) as data:
        p_arrays = {k[2:]: data[k] for k in data.files if k.startswith("p_")}
        o_arrays = {k[2:]: data[k] for k in data.files if k.startswith("o_")}
    params = _unflatten_pytree(params_template, p_arrays)
    opt_state = _unflatten_pytree(opt_template, o_arrays)
    return manifest.step, params, opt_state, manifest


def _cosine_lr(step: int, total_steps: int, base_lr: float) -> float:
    warmup = max(1, int(total_steps * 0.05))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    progress = float(step - warmup) / float(max(1, total_steps - warmup))
    progress = min(1.0, max(0.0, progress))
    return base_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="hirpa_173m_tpu_v1")
    parser.add_argument("--preset", default="173M_deep_24l", choices=sorted(PRESETS.keys()))
    parser.add_argument("--use-last-kv", action="store_true")
    parser.add_argument("--last-kv-chunk-size", type=int, default=64)
    parser.add_argument("--target-steps", type=int, default=2000)
    parser.add_argument("--max-session-steps", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--max-session-seconds", type=float, default=28800.0)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--muon-learning-rate", type=float, default=0.02)
    parser.add_argument("--optimizer", default="muon", choices=("muon", "adamw"))
    parser.add_argument("--schedule", default="wsd", choices=("wsd", "cosine"))
    parser.add_argument("--max-passes", type=int, default=1)
    parser.add_argument("--per-device-batch", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--thought-loss-weight", type=float, default=0.2)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("/kaggle/working/relay_ckpt"))
    parser.add_argument("--batch-npz", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base_cfg = PRESETS[args.preset]
    config = JaxHirpaConfig(
        **{
            **base_cfg.__dict__,
            "use_last_kv": args.use_last_kv,
            "last_kv_chunk_size": args.last_kv_chunk_size,
        }
    )
    devices = jax.devices()
    device_count = len(devices)
    use_bf16 = jax.default_backend() == "tpu"
    compute_dtype = jnp.bfloat16 if use_bf16 else jnp.float32

    params = init_params(jax.random.PRNGKey(args.seed), config)
    opt_state = init_muon_adamw(params) if args.optimizer == "muon" else init_adamw(params)
    start_step, params, opt_state, _manifest = load_relay_state(
        args.checkpoint_dir, params, opt_state
    )
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "preset": args.preset,
                "params": count_params(params),
                "use_last_kv": config.use_last_kv,
                "devices": [str(d) for d in devices],
                "start_step": start_step,
            }
        ),
        flush=True,
    )

    _, end_step = remaining_steps_for_session(start_step, args.target_steps, args.max_session_steps)
    if start_step >= end_step:
        print("Training already reached target_steps.", flush=True)
        return

    with np.load(args.batch_npz) as dataset:
        all_inputs = np.asarray(dataset["input_ids"], dtype=np.int32)
        all_targets = np.asarray(dataset["target_ids"], dtype=np.int32)
        all_masks = np.asarray(dataset["loss_mask"], dtype=bool)
    sample_count = all_inputs.shape[0]
    rng = np.random.default_rng(args.seed + start_step)

    def single_step(
        cur_params: Any,
        cur_opt: Any,
        inp: jax.Array,
        tgt: jax.Array,
        mask: jax.Array,
        lr: jax.Array,
    ) -> tuple[Any, Any, jax.Array, jax.Array]:
        def loss_fn(p: Any) -> tuple[jax.Array, jax.Array]:
            _h, pass_logits, exit_probs = forward_loop_passes(
                p, config, inp, max_passes=args.max_passes, compute_dtype=compute_dtype
            )
            total, task_ce, _entropy = compute_ouro_decoupled_loss(
                pass_logits,
                exit_probs,
                tgt,
                mask,
                thought_loss_weight=args.thought_loss_weight,
            )
            return total, task_ce

        (loss_val, task_ce), grads = jax.value_and_grad(loss_fn, has_aux=True)(cur_params)
        grads = jax.lax.pmean(grads, axis_name="data")
        loss_val = jax.lax.pmean(loss_val, axis_name="data")
        task_ce = jax.lax.pmean(task_ce, axis_name="data")
        if args.optimizer == "muon":
            muon_lr = lr * (args.muon_learning_rate / max(args.learning_rate, 1e-8))
            new_params, new_opt = muon_adamw_step(
                cur_params,
                cur_opt,
                grads,
                muon_learning_rate=muon_lr,
                adamw_learning_rate=lr,
            )
        else:
            new_params, new_opt = adamw_step(cur_params, cur_opt, grads, learning_rate=lr)
        return new_params, new_opt, loss_val, task_ce

    pmap_step = jax.pmap(single_step, axis_name="data")
    mesh = jax.sharding.Mesh(np.array(devices), ("data",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))

    def replicate(tree: Any) -> Any:
        return jax.tree_util.tree_map(
            lambda leaf: jax.device_put(
                jnp.broadcast_to(jnp.asarray(leaf)[None, ...], (device_count, *np.shape(leaf))),
                sharding,
            ),
            tree,
        )

    rep_params = replicate(params)
    rep_opt = replicate(opt_state)

    per_device_batch = max(1, min(args.per_device_batch, max(1, sample_count // device_count)))
    start_wall = time.monotonic()
    last_metrics: dict[str, float] = {}
    final_step = start_step
    for step in range(start_step, end_step):
        if time.monotonic() - start_wall >= args.max_session_seconds:
            print(f"Reached max_session_seconds at step={step}; saving relay state.", flush=True)
            break
        indices = rng.integers(0, sample_count, size=(device_count, per_device_batch))
        lr_val = (
            compute_wsd_learning_rate(
                step, args.target_steps, args.learning_rate, min_learning_rate=args.learning_rate * 0.1
            )
            if args.schedule == "wsd"
            else _cosine_lr(step, args.target_steps, args.learning_rate)
        )
        lr_rep = jnp.full((device_count,), lr_val, dtype=jnp.float32)
        rep_params, rep_opt, loss_rep, ce_rep = pmap_step(
            rep_params,
            rep_opt,
            jnp.asarray(all_inputs[indices]),
            jnp.asarray(all_targets[indices]),
            jnp.asarray(all_masks[indices]),
            lr_rep,
        )
        final_step = step + 1
        should_log = final_step % args.log_every == 0 or final_step == end_step
        should_save = final_step % args.save_every == 0
        if should_log or should_save:
            last_metrics = {
                "loss": float(loss_rep[0]),
                "task_ce": float(ce_rep[0]),
                "lr": lr_val,
            }
        if should_log:
            print(f"[tpu-relay] step={final_step}/{args.target_steps} {last_metrics}", flush=True)
        if should_save:
            host_params = jax.tree_util.tree_map(lambda x: x[0], rep_params)
            host_opt = jax.tree_util.tree_map(lambda x: x[0], rep_opt)
            save_relay_state(
                args.checkpoint_dir,
                args.run_id,
                args.preset,
                final_step,
                args.target_steps,
                args.seed,
                host_params,
                host_opt,
                last_metrics,
            )

    host_params = jax.tree_util.tree_map(lambda x: x[0], rep_params)
    host_opt = jax.tree_util.tree_map(lambda x: x[0], rep_opt)
    save_relay_state(
        args.checkpoint_dir,
        args.run_id,
        args.preset,
        final_step,
        args.target_steps,
        args.seed,
        host_params,
        host_opt,
        last_metrics,
    )


if __name__ == "__main__":
    main()
