"""Modal launcher for Path A (HIRPA v2), Path B (3:1 Hybrid), and Path C (Muse 1.5).

Usage (requires `modal setup` and credits):
    modal run scripts/modal_train_cognitive_core.py --task ablation
    modal run scripts/modal_train_cognitive_core.py --task muse-c1
"""

from __future__ import annotations

import os

os.environ.setdefault("MODAL_PROFILE", "eastriver0720")

import modal

app = modal.App("hirpa-cognitive-core")

ablation_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.5", "safetensors", "numpy")
    .add_local_dir("src", remote_path="/app/src", ignore=["**/__pycache__/**"])
    .add_local_dir("scripts", remote_path="/app/scripts", ignore=["**/__pycache__/**"])
    .add_local_file("architecture.md", remote_path="/app/architecture.md")
    .add_local_file("architecture.ko.md", remote_path="/app/architecture.ko.md")
)

checkpoint_volume = modal.Volume.from_name("hirpa-checkpoints", create_if_missing=True)

muse_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.5", "transformers>=4.48", "accelerate", "safetensors", "huggingface_hub")
    .add_local_dir("src", remote_path="/app/src", ignore=["**/__pycache__/**"])
    .add_local_dir("scripts", remote_path="/app/scripts", ignore=["**/__pycache__/**"])
)

triton_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.5", "einops", "packaging", "ninja", "flash-linear-attention", "safetensors", "numpy")
    .add_local_dir("src", remote_path="/app/src", ignore=["**/__pycache__/**"])
    .add_local_dir("scripts", remote_path="/app/scripts", ignore=["**/__pycache__/**"])
)


def _stream_command(command: list[str]) -> str:
    import os
    import subprocess

    environment = {
        **os.environ,
        "PYTHONPATH": "/app",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    lines: list[str] = []
    with subprocess.Popen(
        command,
        cwd="/app",
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line)
        return_code = process.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, command)
    return "".join(lines)


@app.function(image=ablation_image, gpu="L4", timeout=3600)
def run_l4_ablation(
    steps: int = 400,
    batch_size: int = 16,
    dimension: int = 256,
    distractor_chars: int = 128,
    arms: str = "",
) -> str:
    import sys

    command = [
        sys.executable,
        "/app/scripts/run_core_ablation.py",
        "--steps", str(steps),
        "--batch-size", str(batch_size),
        "--dimension", str(dimension),
        "--distractor-chars", str(distractor_chars),
        "--device", "cuda",
    ]
    if arms:
        command.extend(["--arms", arms])
    return _stream_command(command)


@app.function(image=muse_image, gpu="A100-80GB", timeout=7200)
def run_muse_c1(
    model_id: str = "meta-models/Muse-Glimmer-1.5-30B",
    keep_ratio: float = 0.30,
    sample_layers: str = "0,3,15,27,39,51",
) -> str:
    import sys

    command = [
        sys.executable,
        "/app/scripts/analyze_muse_glimmer.py",
        "--model-id", model_id,
        "--keep-ratio", str(keep_ratio),
        "--sample-layers", sample_layers,
        "--output-json", "/tmp/muse_c1_report.json",
    ]
    return _stream_command(command)


@app.function(image=ablation_image, gpu="L4", timeout=3600)
def run_l4_pipeline(
    pipeline_arm: str = "hirpa_v2_pure_dn_patch",
    dimension: int = 256,
    stage1_steps: int = 300,
    stage2_steps: int = 300,
    stage3_steps: int = 12,
    batch_size: int = 16,
    distractor_chars: int = 128,
) -> str:
    import sys

    command = [
        sys.executable,
        "/app/scripts/run_core_ablation.py",
        "--pipeline",
        "--pipeline-arm", pipeline_arm,
        "--dimension", str(dimension),
        "--stage1-steps", str(stage1_steps),
        "--stage2-steps", str(stage2_steps),
        "--stage3-steps", str(stage3_steps),
        "--batch-size", str(batch_size),
        "--distractor-chars", str(distractor_chars),
        "--device", "cuda",
    ]
    return _stream_command(command)


@app.function(image=ablation_image, gpu="L4", timeout=5400)
def run_l4_jepa_and_nonce(
    jepa_steps: int = 500,
    nonce_steps: int = 800,
    dimension: int = 256,
    eval_count: int = 128,
    seeds: str = "42,43",
    jepa_weight: float = 0.25,
    jepa_arms: str = "",
    nonce_arms: str = "",
    skip_jepa: bool = False,
    skip_nonce: bool = False,
) -> str:
    import sys

    command = [
        sys.executable,
        "/app/scripts/run_jepa_and_nonce.py",
        "--jepa-steps", str(jepa_steps),
        "--nonce-steps", str(nonce_steps),
        "--dimension", str(dimension),
        "--eval-count", str(eval_count),
        "--seeds", seeds,
        "--jepa-weight", str(jepa_weight),
        "--device", "cuda",
    ]
    if jepa_arms:
        command.extend(["--jepa-arms", jepa_arms])
    if nonce_arms:
        command.extend(["--nonce-arms", nonce_arms])
    if skip_jepa:
        command.append("--skip-jepa")
    if skip_nonce:
        command.append("--skip-nonce")
    return _stream_command(command)


@app.function(image=ablation_image, gpu="L4", timeout=5400)
def run_l4_hnet_nonce(
    steps: int = 800,
    batch_size: int = 16,
    dimension: int = 256,
    target_ratio: float = 3.0,
    ratio_loss_weight: float = 0.03,
    eval_count: int = 128,
    seeds: str = "42",
    arms: str = "",
) -> str:
    import sys

    command = [
        sys.executable,
        "/app/scripts/run_hnet_nonce.py",
        "--steps", str(steps),
        "--batch-size", str(batch_size),
        "--dimension", str(dimension),
        "--target-ratio", str(target_ratio),
        "--ratio-loss-weight", str(ratio_loss_weight),
        "--eval-count", str(eval_count),
        "--seeds", seeds,
        "--device", "cuda",
    ]
    if arms:
        command.extend(["--arms", arms])
    return _stream_command(command)


@app.function(image=ablation_image, gpu="L4", timeout=5400)
def run_l4_sn_probe(
    suite: str = "nonce,mixed",
    nonce_steps: int = 800,
    mixed_steps: int = 600,
    batch_size: int = 16,
    dimension: int = 256,
    byte_dimension: int = 96,
    eval_count: int = 128,
    seeds: str = "42",
    arms: str = "",
    arch_steps: int = 800,
    max_chunk_len: int = 4,
    surprisal_margin: float = 0.0,
    byte_pc_weight: float = 0.05,
    checkpoint_dir: str = "",
    hf_repo: str = "",
) -> str:
    import sys

    command = [
        sys.executable,
        "/app/scripts/run_sn_probe.py",
        "--suite", suite,
        "--nonce-steps", str(nonce_steps),
        "--mixed-steps", str(mixed_steps),
        "--arch-steps", str(arch_steps),
        "--batch-size", str(batch_size),
        "--dimension", str(dimension),
        "--byte-dimension", str(byte_dimension),
        "--max-chunk-len", str(max_chunk_len),
        "--surprisal-margin", str(surprisal_margin),
        "--byte-pc-weight", str(byte_pc_weight),
        "--eval-count", str(eval_count),
        "--seeds", seeds,
        "--device", "cuda",
    ]
    if arms:
        command.extend(["--arms", arms])
    if checkpoint_dir:
        command.extend(["--checkpoint-dir", checkpoint_dir])
    if hf_repo:
        command.extend(["--hf-repo", hf_repo])
    return _stream_command(command)


@app.function(
    image=ablation_image,
    gpu="L4",
    timeout=5400,
    volumes={"/checkpoints": checkpoint_volume},
)
def run_l4_byte_lm_showdown(
    steps: int = 1000,
    batch_size: int = 8,
    sequence_length: int = 512,
    dimension: int = 256,
    byte_dimension: int = 128,
    byte_pc_weight: float = 0.05,
    seeds: str = "42",
    arms: str = "",
    checkpoint_dir: str = "/checkpoints/real_byte_showdown",
) -> str:
    import sys

    command = [
        sys.executable,
        "/app/scripts/run_real_byte_lm_showdown.py",
        "--repo-root", "/app",
        "--steps", str(steps),
        "--batch-size", str(batch_size),
        "--sequence-length", str(sequence_length),
        "--dimension", str(dimension),
        "--byte-dimension", str(byte_dimension),
        "--byte-pc-weight", str(byte_pc_weight),
        "--seeds", seeds,
        "--checkpoint-dir", checkpoint_dir,
        "--device", "cuda",
    ]
    if arms:
        command.extend(["--arms", arms])
    output = _stream_command(command)
    checkpoint_volume.commit()
    return output


@app.function(
    image=triton_image,
    gpu="L4",
    timeout=5400,
    volumes={"/checkpoints": checkpoint_volume},
)
def run_l4_pure_25m(
    train_anchors_text: str,
    train_mutations_text: str,
    heldout_text: str,
    mojo_train_text: str = "",
    mojo_heldout_text: str = "",
    arm: str = "slot_delta_3to1",
    dimension: int = 512,
    hirpa_layers: int = 8,
    stage1_steps: int = 2400,
    stage2_steps: int = 800,
    batch_size: int = 32,
    micro_batch_size: int = 8,
    eval_count: int = 64,
    seed: int = 42,
    stage1_lr: float = 1.0e-3,
    stage2_lr: float = 4e-4,
    checkpoint_dir: str = "",
    resume_stage1_dir: str = "",
    graduate_extra_steps: int = 0,
) -> str:
    from pathlib import Path
    import sys

    split_dir = Path("/tmp/pure_split")
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "pure_train_anchors.jsonl").write_text(train_anchors_text, encoding="utf-8")
    (split_dir / "pure_train_mutations.jsonl").write_text(train_mutations_text, encoding="utf-8")
    (split_dir / "pure_heldout.jsonl").write_text(heldout_text, encoding="utf-8")
    if mojo_train_text:
        (split_dir / "pure_mojo_train.jsonl").write_text(mojo_train_text, encoding="utf-8")
    if mojo_heldout_text:
        (split_dir / "pure_mojo_heldout.jsonl").write_text(mojo_heldout_text, encoding="utf-8")
    command = [
        sys.executable,
        "/app/scripts/run_25m_pure_pilot.py",
        "--arm", arm,
        "--split-dir", str(split_dir),
        "--dimension", str(dimension),
        "--hirpa-layers", str(hirpa_layers),
        "--stage1-steps", str(stage1_steps),
        "--stage2-steps", str(stage2_steps),
        "--batch-size", str(batch_size),
        "--micro-batch-size", str(micro_batch_size),
        "--eval-count", str(eval_count),
        "--seed", str(seed),
        "--stage1-lr", str(stage1_lr),
        "--stage2-lr", str(stage2_lr),
        "--device", "cuda",
    ]
    if checkpoint_dir:
        command.extend(["--checkpoint-dir", checkpoint_dir])
    if resume_stage1_dir:
        command.extend(["--resume-stage1-dir", resume_stage1_dir])
    if graduate_extra_steps > 0:
        command.extend(["--graduate-extra-steps", str(graduate_extra_steps)])
    output = _stream_command(command)
    if checkpoint_dir:
        checkpoint_volume.commit()
    return output


@app.function(
    image=ablation_image,
    gpu="L4",
    timeout=5400,
    volumes={"/checkpoints": checkpoint_volume},
)
def run_l4_loop_pilot(
    batch_jsonl_text: str,
    arm: str = "slot_delta_3to1",
    steps: int = 1200,
    batch_size: int = 16,
    dimension: int = 256,
    mojo_mix_fraction: float = 0.35,
    eval_count: int = 32,
    seed: int = 42,
    learning_rate: float = 2e-3,
    checkpoint_dir: str = "",
) -> dict[str, str]:
    from pathlib import Path
    import sys

    batch_path = Path("/tmp/mojo_gen_batch.jsonl")
    proposals_path = Path("/tmp/model_proposals.jsonl")
    batch_path.write_text(batch_jsonl_text, encoding="utf-8")
    command = [
        sys.executable,
        "/app/scripts/run_loop_pilot.py",
        "--arm", arm,
        "--mojo-batch", str(batch_path),
        "--proposals-out", str(proposals_path),
        "--steps", str(steps),
        "--batch-size", str(batch_size),
        "--dimension", str(dimension),
        "--mojo-mix-fraction", str(mojo_mix_fraction),
        "--eval-count", str(eval_count),
        "--seed", str(seed),
        "--learning-rate", str(learning_rate),
        "--device", "cuda",
    ]
    if checkpoint_dir:
        command.extend(["--checkpoint-dir", checkpoint_dir])
    metrics = _stream_command(command)
    proposals_text = proposals_path.read_text(encoding="utf-8") if proposals_path.exists() else ""
    if checkpoint_dir:
        checkpoint_volume.commit()
    return {"metrics": metrics, "proposals": proposals_text}


@app.function(
    image=ablation_image,
    gpu="L4",
    timeout=5400,
    volumes={"/checkpoints": checkpoint_volume},
)
def run_l4_rc_goal(
    steps: int = 2000,
    batch_size: int = 16,
    dimension: int = 256,
    eval_count: int = 64,
    seeds: str = "42,43",
    arms: str = "full_attn_rope_5l,zero_trust_mixer_loop",
    learning_rate: float = 2e-3,
    untied_embeddings: bool = False,
    gate_lr_multiplier: float = 0.0,
    checkpoint_dir: str = "",
) -> str:
    import sys

    command = [
        sys.executable,
        "/app/scripts/run_rc_goal.py",
        "--steps", str(steps),
        "--batch-size", str(batch_size),
        "--dimension", str(dimension),
        "--eval-count", str(eval_count),
        "--seeds", seeds,
        "--arms", arms,
        "--learning-rate", str(learning_rate),
        "--device", "cuda",
    ]
    if untied_embeddings:
        command.append("--untied-embeddings")
    if gate_lr_multiplier > 0.0:
        command.extend(["--gate-lr-multiplier", str(gate_lr_multiplier)])
    if checkpoint_dir:
        command.extend(["--checkpoint-dir", checkpoint_dir])
    output = _stream_command(command)
    checkpoint_volume.commit()
    return output


@app.function(image=ablation_image, gpu="L4", timeout=5400)
def run_l4_relational_carving(
    steps: int = 1200,
    batch_size: int = 16,
    dimension: int = 256,
    eval_count: int = 64,
    seeds: str = "42,43",
    arms: str = "full_attn_rope_5l,zero_trust_mixer_loop",
) -> str:
    import sys

    return _stream_command(
        [
            sys.executable,
            "/app/scripts/run_relational_carving.py",
            "--steps", str(steps),
            "--batch-size", str(batch_size),
            "--dimension", str(dimension),
            "--eval-count", str(eval_count),
            "--seeds", seeds,
            "--arms", arms,
            "--device", "cuda",
        ]
    )


@app.function(image=ablation_image, gpu="L4", timeout=5400)
def run_l4_fortress_showdown(
    steps: int = 800,
    batch_size: int = 16,
    dimension: int = 256,
    eval_count: int = 64,
    seeds: str = "42",
    arms: str = "",
) -> str:
    import sys

    command = [
        sys.executable,
        "/app/scripts/run_fortress_showdown.py",
        "--steps", str(steps),
        "--batch-size", str(batch_size),
        "--dimension", str(dimension),
        "--eval-count", str(eval_count),
        "--seeds", seeds,
        "--device", "cuda",
    ]
    if arms:
        command.extend(["--arms", arms])
    return _stream_command(command)


@app.function(
    image=ablation_image,
    gpu="L4",
    timeout=5400,
    volumes={"/checkpoints": checkpoint_volume},
)
def run_l4_azr_phase_a(
    dimension: int = 256,
    bootstrap_steps: int = 600,
    cycles: int = 6,
    proposal_count: int = 32,
    azr_train_steps: int = 8,
    batch_size: int = 16,
    canary_eval_count: int = 32,
    gate_bias_init: float = -3.5,
    anchored_floor: bool = False,
    mixer_loop_count: int = 2,
    azr_learning_rate: float = 5e-4,
    audit_log: str = "/checkpoints/azr_phase_a/audit_seed42.jsonl",
    seed: int = 42,
) -> str:
    import sys

    command = [
        sys.executable,
        "/app/scripts/run_azr_phase_a.py",
        "--dimension", str(dimension),
        "--bootstrap-steps", str(bootstrap_steps),
        "--cycles", str(cycles),
        "--proposal-count", str(proposal_count),
        "--azr-train-steps", str(azr_train_steps),
        "--batch-size", str(batch_size),
        "--canary-eval-count", str(canary_eval_count),
        "--gate-bias-init", str(gate_bias_init),
        "--mixer-loop-count", str(mixer_loop_count),
        "--azr-learning-rate", str(azr_learning_rate),
        "--audit-log", audit_log,
        "--seed", str(seed),
        "--device", "cuda",
    ]
    if anchored_floor:
        command.append("--anchored-floor")
    output = _stream_command(command)
    checkpoint_volume.commit()
    return output


@app.function(
    image=muse_image,
    gpu="L4",
    timeout=3600,
    volumes={"/checkpoints": checkpoint_volume},
)
def run_l4_lfm3_scorecard(
    model_id: str = "LiquidAI/LFM3-1.7B",
    eval_count: int = 32,
    seed: int = 42,
    output_path: str = "/checkpoints/lfm3_scorecard/results.json",
) -> str:
    import sys

    output = _stream_command(
        [
            sys.executable,
            "/app/scripts/eval_lfm3_scorecard.py",
            "--model-id", model_id,
            "--eval-count", str(eval_count),
            "--seed", str(seed),
            "--output-path", output_path,
        ]
    )
    checkpoint_volume.commit()
    return output


@app.function(image=triton_image, gpu="L4", timeout=1800)
def run_l4_bench_triton_gdn() -> str:
    import sys

    return _stream_command([sys.executable, "/app/scripts/bench_triton_gdn.py"])


@app.function(
    image=triton_image,
    gpu="L4",
    timeout=1800,
    volumes={"/checkpoints": checkpoint_volume},
)
def run_l4_decision_eval(
    suite_jsonl_text: str,
    arm: str = "slot_delta_3to1",
    checkpoint_dir: str = "",
    dimension: int = 512,
    hirpa_layers: int = 8,
    escalate_threshold: float = 0.0,
    max_thought_tokens: int = 48,
    limit: int = 0,
) -> str:
    from pathlib import Path
    import sys

    suite_path = Path("/tmp/decision_eval_suite.jsonl")
    suite_path.write_text(suite_jsonl_text, encoding="utf-8")
    command = [
        sys.executable,
        "/app/scripts/eval_decision_suite.py",
        "--suite", str(suite_path),
        "--arm", arm,
        "--checkpoint", checkpoint_dir,
        "--dimension", str(dimension),
        "--hirpa-layers", str(hirpa_layers),
        "--escalate-threshold", str(escalate_threshold),
        "--max-thought-tokens", str(max_thought_tokens),
        "--limit", str(limit),
        "--device", "cuda",
    ]
    return _stream_command(command)


@app.function(
    image=triton_image,
    gpu="L4",
    timeout=7200,
    volumes={"/checkpoints": checkpoint_volume},
)
def run_l4_proofwriter_ouro(
    pw_train_text: str,
    pw_eval_text: str,
    when2call_eval_text: str,
    decision_train_text: str,
    decision_ood_text: str,
    empty_ood_text: str,
    mojo_train_text: str,
    arm: str = "slot_delta_3to1",
    init_checkpoint_dir: str = "",
    checkpoint_dir: str = "/checkpoints/proofwriter_ouro_v1",
    dimension: int = 512,
    hirpa_layers: int = 8,
    steps: int = 800,
    batch_size: int = 32,
    micro_batch_size: int = 8,
    learning_rate: float = 3e-4,
    max_passes: int = 4,
    entropy_weight: float = 0.05,
    ponder_cost_weight: float = 0.0,
    pw_thought_mix: float = 0.0,
    pw_thought_loss_weight: float = -1.0,
    pw_thought_eval_count: int = 120,
    max_thought_tokens: int = 96,
    w2c_train_text: str = "",
    w2c_count: int = 10,
    empty_train_text: str = "",
    empty_weight: float = 0.35,
    decision_weight: float = 0.5,
    other_weight: float = 0.5,
    stimulus_path: str = "",
    geometry_weight: float = 0.5,
    contrast_weight: float = 0.5,
    pw_contrast_groups: bool = False,
    eval_count: int = 64,
    seed: int = 42,
) -> str:
    from pathlib import Path
    import sys

    work_dir = Path("/tmp/proofwriter_ouro")
    work_dir.mkdir(parents=True, exist_ok=True)
    pw_train_path = work_dir / "proofwriter_train.jsonl"
    pw_eval_path = work_dir / "proofwriter_eval.jsonl"
    when2call_path = work_dir / "when2call_eval.jsonl"
    decision_train_path = work_dir / "train.jsonl"
    decision_ood_path = work_dir / "eval_ood.jsonl"
    empty_ood_path = work_dir / "empty_shelf_eval_ood.jsonl"
    mojo_train_path = work_dir / "pure_mojo_train.jsonl"
    pw_train_path.write_text(pw_train_text, encoding="utf-8")
    pw_eval_path.write_text(pw_eval_text, encoding="utf-8")
    when2call_path.write_text(when2call_eval_text, encoding="utf-8")
    decision_train_path.write_text(decision_train_text, encoding="utf-8")
    decision_ood_path.write_text(decision_ood_text, encoding="utf-8")
    empty_ood_path.write_text(empty_ood_text, encoding="utf-8")
    mojo_train_path.write_text(mojo_train_text, encoding="utf-8")
    command = [
        sys.executable,
        "/app/scripts/run_proofwriter_ouro.py",
        "--arm", arm,
        "--init-checkpoint-dir", init_checkpoint_dir,
        "--pw-train", str(pw_train_path),
        "--pw-eval", str(pw_eval_path),
        "--when2call-eval", str(when2call_path),
        "--decision-train", str(decision_train_path),
        "--decision-ood", str(decision_ood_path),
        "--empty-ood", str(empty_ood_path),
        "--mojo-train", str(mojo_train_path),
        "--dimension", str(dimension),
        "--hirpa-layers", str(hirpa_layers),
        "--steps", str(steps),
        "--batch-size", str(batch_size),
        "--micro-batch-size", str(micro_batch_size),
        "--learning-rate", str(learning_rate),
        "--max-passes", str(max_passes),
        "--entropy-weight", str(entropy_weight),
        "--ponder-cost-weight", str(ponder_cost_weight),
        "--pw-thought-mix", str(pw_thought_mix),
        "--pw-thought-loss-weight", str(pw_thought_loss_weight),
        "--pw-thought-eval-count", str(pw_thought_eval_count),
        "--max-thought-tokens", str(max_thought_tokens),
        "--decision-weight", str(decision_weight),
        "--empty-weight", str(empty_weight),
        "--other-weight", str(other_weight),
        "--eval-count", str(eval_count),
        "--seed", str(seed),
        "--checkpoint-dir", checkpoint_dir,
        "--device", "cuda",
    ]
    if w2c_train_text:
        w2c_train_path = work_dir / "when2call_train.jsonl"
        w2c_train_path.write_text(w2c_train_text, encoding="utf-8")
        command.extend(["--w2c-train", str(w2c_train_path), "--w2c-count", str(w2c_count)])
    if empty_train_text:
        empty_train_path = work_dir / "empty_shelf_train.jsonl"
        empty_train_path.write_text(empty_train_text, encoding="utf-8")
        command.extend(["--empty-train", str(empty_train_path)])
    if stimulus_path:
        command.extend([
            "--stimulus-path", stimulus_path,
            "--geometry-weight", str(geometry_weight),
            "--contrast-weight", str(contrast_weight),
        ])
    if pw_contrast_groups:
        command.append("--pw-contrast-groups")
    output = _stream_command(command)
    checkpoint_volume.commit()
    return output


@app.function(
    image=triton_image,
    gpu="L4",
    timeout=7200,
    volumes={"/checkpoints": checkpoint_volume},
)
def run_l4_loop_abstain_stage3(
    decision_train_text: str,
    decision_ood_text: str,
    empty_train_text: str,
    empty_ood_text: str,
    mojo_train_text: str,
    swe_eval_text: str,
    arm: str = "slot_delta_3to1",
    init_checkpoint_dir: str = "",
    checkpoint_dir: str = "/checkpoints/loop_abstain_v1",
    dimension: int = 512,
    hirpa_layers: int = 8,
    steps: int = 800,
    batch_size: int = 32,
    micro_batch_size: int = 8,
    learning_rate: float = 4e-4,
    max_passes: int = 4,
    entropy_weight: float = 0.05,
    empty_weight: float = 0.7,
    other_weight: float = 0.6,
    thought_mix: float = 0.25,
    byte_thought_mix: float = 0.25,
    max_thought_tokens: int = 96,
    stimulus_path: str = "",
    geometry_weight: float = 0.5,
    contrast_weight: float = 0.5,
    eval_count: int = 64,
    seed: int = 42,
) -> str:
    from pathlib import Path
    import sys

    work_dir = Path("/tmp/loop_abstain_stage3")
    work_dir.mkdir(parents=True, exist_ok=True)
    decision_train_path = work_dir / "train.jsonl"
    decision_ood_path = work_dir / "eval_ood.jsonl"
    empty_train_path = work_dir / "empty_shelf_train.jsonl"
    empty_ood_path = work_dir / "empty_shelf_eval_ood.jsonl"
    mojo_train_path = work_dir / "pure_mojo_train.jsonl"
    swe_eval_path = work_dir / "swe_decision_test_eval.jsonl"
    decision_train_path.write_text(decision_train_text, encoding="utf-8")
    decision_ood_path.write_text(decision_ood_text, encoding="utf-8")
    empty_train_path.write_text(empty_train_text, encoding="utf-8")
    empty_ood_path.write_text(empty_ood_text, encoding="utf-8")
    mojo_train_path.write_text(mojo_train_text, encoding="utf-8")
    swe_eval_path.write_text(swe_eval_text, encoding="utf-8")
    command = [
        sys.executable,
        "/app/scripts/run_loop_abstain_stage3.py",
        "--arm", arm,
        "--init-checkpoint-dir", init_checkpoint_dir,
        "--decision-train", str(decision_train_path),
        "--decision-ood", str(decision_ood_path),
        "--empty-train", str(empty_train_path),
        "--empty-ood", str(empty_ood_path),
        "--mojo-train", str(mojo_train_path),
        "--swe-eval", str(swe_eval_path),
        "--dimension", str(dimension),
        "--hirpa-layers", str(hirpa_layers),
        "--steps", str(steps),
        "--batch-size", str(batch_size),
        "--micro-batch-size", str(micro_batch_size),
        "--learning-rate", str(learning_rate),
        "--max-passes", str(max_passes),
        "--entropy-weight", str(entropy_weight),
        "--empty-weight", str(empty_weight),
        "--other-weight", str(other_weight),
        "--thought-mix", str(thought_mix),
        "--byte-thought-mix", str(byte_thought_mix),
        "--max-thought-tokens", str(max_thought_tokens),
        "--eval-count", str(eval_count),
        "--seed", str(seed),
        "--checkpoint-dir", checkpoint_dir,
        "--device", "cuda",
    ]
    if stimulus_path:
        command.extend([
            "--stimulus-path", stimulus_path,
            "--geometry-weight", str(geometry_weight),
            "--contrast-weight", str(contrast_weight),
        ])
    output = _stream_command(command)
    checkpoint_volume.commit()
    return output


@app.function(
    image=triton_image,
    gpu="L4",
    timeout=1800,
    volumes={"/checkpoints": checkpoint_volume},
)
def run_l4_probe_latent_loop(
    suite_jsonl_text: str,
    checkpoints: str,
    arm: str = "slot_delta_3to1",
    dimension: int = 512,
    hirpa_layers: int = 8,
    max_passes: int = 4,
    limit: int = 0,
    seed: int = 42,
) -> str:
    from pathlib import Path
    import sys

    suite_path = Path("/tmp/probe_latent_loop_suite.jsonl")
    suite_path.write_text(suite_jsonl_text, encoding="utf-8")
    command = [
        sys.executable,
        "/app/scripts/probe_latent_loop.py",
        "--suite", str(suite_path),
        "--checkpoints", checkpoints,
        "--arm", arm,
        "--dimension", str(dimension),
        "--hirpa-layers", str(hirpa_layers),
        "--max-passes", str(max_passes),
        "--limit", str(limit),
        "--seed", str(seed),
        "--device", "cuda",
    ]
    return _stream_command(command)


@app.function(
    image=triton_image,
    gpu="A100",
    timeout=1800,
    volumes={"/checkpoints": checkpoint_volume},
)
def run_l4_extract_stimulus(
    train_jsonl_text: str,
    model_id: str = "Qwen/Qwen3.5-9B-Base",
    out_path: str = "/checkpoints/stimulus_v1/qwen35_9b_base_l20.safetensors",
    layer_fraction: float = 0.625,
    batch_size: int = 32,
) -> str:
    from pathlib import Path
    import sys

    input_path = Path("/tmp/decision_train_for_stimulus.jsonl")
    input_path.write_text(train_jsonl_text, encoding="utf-8")
    command = [
        sys.executable,
        "/app/scripts/extract_llm_stimulus.py",
        "--model-id", model_id,
        "--train-jsonl", str(input_path),
        "--out", out_path,
        "--layer-fraction", str(layer_fraction),
        "--batch-size", str(batch_size),
        "--device", "cuda",
    ]
    output = _stream_command(command)
    checkpoint_volume.commit()
    return output


@app.function(
    image=triton_image,
    gpu="L4",
    timeout=7200,
    volumes={"/checkpoints": checkpoint_volume},
)
def run_l4_decision_stage3(
    decision_train_text: str,
    decision_ood_text: str,
    mojo_train_text: str,
    swe_eval_text: str,
    arm: str = "slot_delta_3to1",
    init_checkpoint_dir: str = "",
    checkpoint_dir: str = "/checkpoints/decision_s3_v1",
    dimension: int = 512,
    hirpa_layers: int = 8,
    steps: int = 800,
    batch_size: int = 32,
    micro_batch_size: int = 8,
    learning_rate: float = 4e-4,
    thought_mix: float = 0.25,
    escalate_threshold: float = 0.0,
    stimulus_path: str = "",
    geometry_weight: float = 0.0,
    contrast_weight: float = 0.0,
    cms_slow_lr_scale: float = 1.0,
    anchor_l2_weight: float = 0.0,
    byte_thought_mix: float = 0.25,
    max_thought_tokens: int = 32,
    eval_count: int = 64,
    seed: int = 42,
) -> str:
    from pathlib import Path
    import sys

    work_dir = Path("/tmp/decision_stage3")
    work_dir.mkdir(parents=True, exist_ok=True)
    decision_train_path = work_dir / "train.jsonl"
    decision_ood_path = work_dir / "eval_ood.jsonl"
    mojo_train_path = work_dir / "pure_mojo_train.jsonl"
    swe_eval_path = work_dir / "swe_decision_test_eval.jsonl"
    decision_train_path.write_text(decision_train_text, encoding="utf-8")
    decision_ood_path.write_text(decision_ood_text, encoding="utf-8")
    mojo_train_path.write_text(mojo_train_text, encoding="utf-8")
    swe_eval_path.write_text(swe_eval_text, encoding="utf-8")
    command = [
        sys.executable,
        "/app/scripts/run_decision_stage3.py",
        "--arm", arm,
        "--init-checkpoint-dir", init_checkpoint_dir,
        "--decision-train", str(decision_train_path),
        "--decision-ood", str(decision_ood_path),
        "--mojo-train", str(mojo_train_path),
        "--swe-eval", str(swe_eval_path),
        "--dimension", str(dimension),
        "--hirpa-layers", str(hirpa_layers),
        "--steps", str(steps),
        "--batch-size", str(batch_size),
        "--micro-batch-size", str(micro_batch_size),
        "--learning-rate", str(learning_rate),
        "--thought-mix", str(thought_mix),
        "--escalate-threshold", str(escalate_threshold),
        "--cms-slow-lr-scale", str(cms_slow_lr_scale),
        "--anchor-l2-weight", str(anchor_l2_weight),
        "--byte-thought-mix", str(byte_thought_mix),
        "--max-thought-tokens", str(max_thought_tokens),
        "--eval-count", str(eval_count),
        "--seed", str(seed),
        "--checkpoint-dir", checkpoint_dir,
        "--device", "cuda",
    ]
    if stimulus_path:
        command.extend([
            "--stimulus-path", stimulus_path,
            "--geometry-weight", str(geometry_weight),
            "--contrast-weight", str(contrast_weight),
        ])
    output = _stream_command(command)
    checkpoint_volume.commit()
    return output


@app.local_entrypoint()
def main(
    task: str = "ablation",
    steps: int = 400,
    dimension: int = 256,
    distractor_chars: int = 128,
    arms: str = "",
    pipeline_arm: str = "hirpa_v2_pure_dn_patch",
    jepa_steps: int = 500,
    nonce_steps: int = 800,
    mixed_steps: int = 600,
    arch_steps: int = 800,
    sequence_length: int = 512,
    batch_size: int = 8,
    byte_dimension: int = 96,
    max_chunk_len: int = 4,
    surprisal_margin: float = 0.0,
    byte_pc_weight: float = 0.05,
    suite: str = "nonce,mixed",
    checkpoint_dir: str = "",
    hf_repo: str = "",
    eval_count: int = 128,
    seeds: str = "42,43",
    jepa_weight: float = 0.25,
    jepa_arms: str = "",
    nonce_arms: str = "",
    skip_jepa: bool = False,
    skip_nonce: bool = False,
    target_ratio: float = 3.0,
    ratio_loss_weight: float = 0.03,
    bootstrap_steps: int = 600,
    cycles: int = 6,
    proposal_count: int = 32,
    azr_train_steps: int = 8,
    canary_eval_count: int = 32,
    gate_bias_init: float = -3.5,
    anchored_floor: bool = False,
    mixer_loop_count: int = 2,
    azr_learning_rate: float = 5e-4,
    audit_log: str = "/checkpoints/azr_phase_a/audit_seed42.jsonl",
    untied_embeddings: bool = False,
    mojo_batch: str = "",
    proposals_out: str = "data/loop/proposals.jsonl",
    mojo_mix_fraction: float = 0.35,
    gate_lr_multiplier: float = 0.0,
    stage1_lr: float = 1.0e-3,
    micro_batch_size: int = 8,
    resume_stage1_dir: str = "",
    graduate_extra_steps: int = 0,
    include_mojo_corpus: bool = False,
    escalate_threshold: float = 0.0,
    stimulus_path: str = "",
    geometry_weight: float = 0.0,
    contrast_weight: float = 0.0,
    cms_slow_lr_scale: float = 1.0,
    anchor_l2_weight: float = 0.0,
    byte_thought_mix: float = 0.25,
    max_thought_tokens: int = 32,
    empty_weight: float = 0.7,
    entropy_weight: float = 0.05,
    ponder_cost_weight: float = 0.0,
    pw_thought_mix: float = 0.0,
    pw_thought_loss_weight: float = -1.0,
    pw_thought_eval_count: int = 120,
    include_w2c_train: bool = False,
    w2c_count: int = 10,
    include_empty_train: bool = False,
    pw_contrast_groups: bool = False,
    use_pw_nb: bool = False,
    use_pw_nb_fwd: bool = False,
    decision_weight: float = 0.5,
    other_weight: float = 0.5,
    host_model_id: str = "Qwen/Qwen3.5-9B-Base",
    seed: int = 42,
) -> None:
    # Modal CLI initializes its active profile before importing this script,
    # so guard here to prevent accidentally launching on another workspace.
    expected_profile = os.environ.get("MODAL_PROFILE", "eastriver0720")
    active_profile = getattr(modal.config, "_profile", None)
    if active_profile != expected_profile:
        raise RuntimeError(
            f"Refusing to run on Modal profile {active_profile!r}; "
            f"expected {expected_profile!r}. Use MODAL_PROFILE={expected_profile} modal run ..."
        )
    if task == "ablation":
        print(
            run_l4_ablation.remote(
                steps=steps,
                dimension=dimension,
                distractor_chars=distractor_chars,
                arms=arms,
            )
        )
    elif task == "pipeline":
        print(
            run_l4_pipeline.remote(
                pipeline_arm=pipeline_arm,
                dimension=dimension,
                distractor_chars=distractor_chars,
            )
        )
    elif task == "jepa-and-nonce":
        print(
            run_l4_jepa_and_nonce.remote(
                jepa_steps=jepa_steps,
                nonce_steps=nonce_steps,
                dimension=dimension,
                eval_count=eval_count,
                seeds=seeds,
                jepa_weight=jepa_weight,
                jepa_arms=jepa_arms,
                nonce_arms=nonce_arms,
                skip_jepa=skip_jepa,
                skip_nonce=skip_nonce,
            )
        )
    elif task == "hnet-nonce":
        print(
            run_l4_hnet_nonce.remote(
                steps=nonce_steps,
                dimension=dimension,
                target_ratio=target_ratio,
                ratio_loss_weight=ratio_loss_weight,
                eval_count=eval_count,
                seeds=seeds,
                arms=arms,
            )
        )
    elif task == "sn-probe":
        print(
            run_l4_sn_probe.remote(
                suite=suite,
                nonce_steps=nonce_steps,
                mixed_steps=mixed_steps,
                arch_steps=arch_steps,
                dimension=dimension,
                byte_dimension=byte_dimension,
                max_chunk_len=max_chunk_len,
                surprisal_margin=surprisal_margin,
                byte_pc_weight=byte_pc_weight,
                eval_count=eval_count,
                seeds=seeds,
                arms=arms,
                checkpoint_dir=checkpoint_dir,
                hf_repo=hf_repo,
            )
        )
    elif task == "showdown":
        print(
            run_l4_byte_lm_showdown.remote(
                steps=steps,
                batch_size=batch_size,
                sequence_length=sequence_length,
                dimension=dimension,
                byte_dimension=byte_dimension,
                byte_pc_weight=byte_pc_weight,
                seeds=seeds,
                arms=arms,
                checkpoint_dir=checkpoint_dir or "/checkpoints/real_byte_showdown",
            )
        )
    elif task == "pure-25m":
        from pathlib import Path

        split_dir = Path("data/loop")
        mojo_train_text = (
            (split_dir / "pure_mojo_train.jsonl").read_text(encoding="utf-8")
            if include_mojo_corpus
            else ""
        )
        mojo_heldout_text = (
            (split_dir / "pure_mojo_heldout.jsonl").read_text(encoding="utf-8")
            if include_mojo_corpus
            else ""
        )
        print(
            run_l4_pure_25m.remote(
                train_anchors_text=(split_dir / "pure_train_anchors.jsonl").read_text(encoding="utf-8"),
                train_mutations_text=(split_dir / "pure_train_mutations.jsonl").read_text(encoding="utf-8"),
                heldout_text=(split_dir / "pure_heldout.jsonl").read_text(encoding="utf-8"),
                mojo_train_text=mojo_train_text,
                mojo_heldout_text=mojo_heldout_text,
                arm=arms or "slot_delta_3to1",
                dimension=dimension,
                stage1_steps=steps,
                stage2_steps=mixed_steps,
                batch_size=batch_size,
                micro_batch_size=micro_batch_size,
                eval_count=eval_count,
                seed=seed,
                stage1_lr=stage1_lr,
                checkpoint_dir=checkpoint_dir,
                resume_stage1_dir=resume_stage1_dir,
                graduate_extra_steps=graduate_extra_steps,
            )
        )
    elif task == "loop-pilot":
        from pathlib import Path

        batch_text = Path(mojo_batch).read_text(encoding="utf-8")
        payload = run_l4_loop_pilot.remote(
            batch_jsonl_text=batch_text,
            arm=arms or "slot_delta_3to1",
            steps=steps,
            batch_size=batch_size,
            dimension=dimension,
            mojo_mix_fraction=mojo_mix_fraction,
            eval_count=eval_count,
            seed=seed,
            checkpoint_dir=checkpoint_dir,
        )
        print(payload["metrics"])
        out_path = Path(proposals_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload["proposals"], encoding="utf-8")
    elif task == "extract-stimulus":
        from pathlib import Path

        stimulus_train = (
            suite if suite and suite != "nonce,mixed" else "data/decision/train.jsonl"
        )
        print(
            run_l4_extract_stimulus.remote(
                train_jsonl_text=Path(stimulus_train).read_text(encoding="utf-8"),
                model_id=host_model_id,
                out_path=checkpoint_dir or "/checkpoints/stimulus_v1/qwen35_9b_base_l20.safetensors",
            )
        )
    elif task == "decision-stage3":
        from pathlib import Path

        decision_train = (
            suite if suite and suite != "nonce,mixed" else "data/decision/train.jsonl"
        )
        print(
            run_l4_decision_stage3.remote(
                decision_train_text=Path(decision_train).read_text(encoding="utf-8"),
                decision_ood_text=Path("data/decision/eval_ood.jsonl").read_text(encoding="utf-8"),
                mojo_train_text=Path("data/loop/pure_mojo_train.jsonl").read_text(encoding="utf-8"),
                swe_eval_text=Path("data/decision/swe_decision_test_eval.jsonl").read_text(encoding="utf-8"),
                arm=arms or "slot_delta_3to1",
                init_checkpoint_dir=resume_stage1_dir,
                checkpoint_dir=checkpoint_dir or "/checkpoints/decision_s3_v1",
                dimension=dimension,
                steps=steps,
                batch_size=batch_size,
                micro_batch_size=micro_batch_size,
                learning_rate=stage1_lr,
                escalate_threshold=escalate_threshold,
                stimulus_path=stimulus_path,
                geometry_weight=geometry_weight,
                contrast_weight=contrast_weight,
                cms_slow_lr_scale=cms_slow_lr_scale,
                anchor_l2_weight=anchor_l2_weight,
                byte_thought_mix=byte_thought_mix,
                max_thought_tokens=max_thought_tokens,
                eval_count=eval_count,
                seed=seed,
            )
        )
    elif task == "decision-eval":
        from pathlib import Path

        print(
            run_l4_decision_eval.remote(
                suite_jsonl_text=Path(suite).read_text(encoding="utf-8"),
                arm=arms or "slot_delta_3to1",
                checkpoint_dir=checkpoint_dir,
                dimension=dimension,
                escalate_threshold=escalate_threshold,
                limit=eval_count,
            )
        )
    elif task == "proofwriter-ouro":
        from pathlib import Path

        w2c_train_path = Path("data/decision/when2call_train.jsonl")
        w2c_train_text = (
            w2c_train_path.read_text(encoding="utf-8")
            if include_w2c_train and w2c_train_path.exists()
            else ""
        )
        empty_train_path = Path("data/decision/empty_shelf_train.jsonl")
        empty_train_text = (
            empty_train_path.read_text(encoding="utf-8")
            if include_empty_train and empty_train_path.exists()
            else ""
        )
        pw_train_file = (
            Path("data/decision/proofwriter_nb_fwd_train.jsonl")
            if use_pw_nb_fwd
            else (
                Path("data/decision/proofwriter_nb_train.jsonl")
                if use_pw_nb
                else (
                    Path("data/decision/proofwriter_contrast_train.jsonl")
                    if pw_contrast_groups
                    else Path("data/decision/proofwriter_train.jsonl")
                )
            )
        )
        pw_eval_file = (
            Path("data/decision/proofwriter_nb_fwd_eval.jsonl")
            if use_pw_nb_fwd
            else (
                Path("data/decision/proofwriter_nb_eval.jsonl")
                if use_pw_nb
                else Path("data/decision/proofwriter_eval.jsonl")
            )
        )
        print(
            run_l4_proofwriter_ouro.remote(
                pw_train_text=pw_train_file.read_text(encoding="utf-8"),
                pw_eval_text=pw_eval_file.read_text(encoding="utf-8"),
                when2call_eval_text=Path("data/decision/when2call_eval.jsonl").read_text(
                    encoding="utf-8"
                ),
                decision_train_text=Path("data/decision/train.jsonl").read_text(encoding="utf-8"),
                decision_ood_text=Path("data/decision/eval_ood.jsonl").read_text(encoding="utf-8"),
                empty_ood_text=Path("data/decision/empty_shelf_eval_ood.jsonl").read_text(
                    encoding="utf-8"
                ),
                mojo_train_text=Path("data/loop/pure_mojo_train.jsonl").read_text(encoding="utf-8"),
                arm=arms or "slot_delta_3to1",
                init_checkpoint_dir=resume_stage1_dir,
                checkpoint_dir=checkpoint_dir or "/checkpoints/proofwriter_ouro_v1",
                dimension=dimension,
                steps=steps,
                batch_size=batch_size,
                micro_batch_size=micro_batch_size,
                learning_rate=stage1_lr,
                entropy_weight=entropy_weight,
                ponder_cost_weight=ponder_cost_weight,
                pw_thought_mix=pw_thought_mix,
                pw_thought_loss_weight=pw_thought_loss_weight,
                pw_thought_eval_count=pw_thought_eval_count,
                max_thought_tokens=max_thought_tokens,
                w2c_train_text=w2c_train_text,
                w2c_count=w2c_count,
                empty_train_text=empty_train_text,
                empty_weight=empty_weight,
                decision_weight=decision_weight,
                other_weight=other_weight,
                stimulus_path=stimulus_path,
                geometry_weight=geometry_weight,
                contrast_weight=contrast_weight,
                pw_contrast_groups=pw_contrast_groups,
                eval_count=eval_count,
                seed=seed,
            )
        )
    elif task == "loop-abstain-stage3":
        from pathlib import Path

        decision_train = (
            suite if suite and suite != "nonce,mixed" else "data/decision/train.jsonl"
        )
        print(
            run_l4_loop_abstain_stage3.remote(
                decision_train_text=Path(decision_train).read_text(encoding="utf-8"),
                decision_ood_text=Path("data/decision/eval_ood.jsonl").read_text(encoding="utf-8"),
                empty_train_text=Path("data/decision/empty_shelf_train.jsonl").read_text(
                    encoding="utf-8"
                ),
                empty_ood_text=Path("data/decision/empty_shelf_eval_ood.jsonl").read_text(
                    encoding="utf-8"
                ),
                mojo_train_text=Path("data/loop/pure_mojo_train.jsonl").read_text(encoding="utf-8"),
                swe_eval_text=Path("data/decision/swe_decision_test_eval.jsonl").read_text(
                    encoding="utf-8"
                ),
                arm=arms or "slot_delta_3to1",
                init_checkpoint_dir=resume_stage1_dir,
                checkpoint_dir=checkpoint_dir or "/checkpoints/loop_abstain_v1",
                dimension=dimension,
                steps=steps,
                batch_size=batch_size,
                micro_batch_size=micro_batch_size,
                learning_rate=stage1_lr,
                stimulus_path=stimulus_path,
                geometry_weight=geometry_weight,
                contrast_weight=contrast_weight,
                empty_weight=empty_weight,
                byte_thought_mix=byte_thought_mix,
                max_thought_tokens=max_thought_tokens,
                eval_count=eval_count,
                seed=seed,
            )
        )
    elif task == "probe-latent-loop":
        from pathlib import Path

        probe_suite = (
            suite if suite and suite != "nonce,mixed" else "data/decision/eval_ood.jsonl"
        )
        print(
            run_l4_probe_latent_loop.remote(
                suite_jsonl_text=Path(probe_suite).read_text(encoding="utf-8"),
                checkpoints=checkpoint_dir,
                arm=arms or "slot_delta_3to1",
                dimension=dimension,
                max_passes=4,
                limit=eval_count,
                seed=seed,
            )
        )
    elif task == "rc-goal":
        print(
            run_l4_rc_goal.remote(
                steps=steps,
                batch_size=batch_size,
                dimension=dimension,
                eval_count=eval_count,
                seeds=seeds,
                arms=arms or "full_attn_rope_5l,zero_trust_mixer_loop",
                untied_embeddings=untied_embeddings,
                gate_lr_multiplier=gate_lr_multiplier,
                checkpoint_dir=checkpoint_dir,
            )
        )
    elif task == "relational-carving":
        print(
            run_l4_relational_carving.remote(
                steps=steps,
                batch_size=batch_size,
                dimension=dimension,
                eval_count=eval_count,
                seeds=seeds,
                arms=arms or "full_attn_rope_5l,zero_trust_mixer_loop",
            )
        )
    elif task == "fortress":
        print(
            run_l4_fortress_showdown.remote(
                steps=steps,
                batch_size=batch_size,
                dimension=dimension,
                eval_count=eval_count,
                seeds=seeds,
                arms=arms,
            )
        )
    elif task == "azr-phase-a":
        print(
            run_l4_azr_phase_a.remote(
                dimension=dimension,
                bootstrap_steps=bootstrap_steps,
                cycles=cycles,
                proposal_count=proposal_count,
                azr_train_steps=azr_train_steps,
                batch_size=batch_size,
                canary_eval_count=canary_eval_count,
                gate_bias_init=gate_bias_init,
                anchored_floor=anchored_floor,
                mixer_loop_count=mixer_loop_count,
                azr_learning_rate=azr_learning_rate,
                audit_log=audit_log,
                seed=seed,
            )
        )
    elif task == "lfm3-scorecard":
        print(
            run_l4_lfm3_scorecard.remote(
                eval_count=eval_count,
                seed=seed,
            )
        )
    elif task == "bench-triton-gdn":
        print(run_l4_bench_triton_gdn.remote())
    elif task == "muse-c1":
        print(run_muse_c1.remote())
    else:
        raise ValueError(
            f"Unknown task: {task!r} (expected 'ablation', 'pipeline', 'jepa-and-nonce', 'hnet-nonce', 'sn-probe', 'showdown', 'fortress', 'azr-phase-a', 'bench-triton-gdn', or 'muse-c1')"
        )
