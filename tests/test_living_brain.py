"""Tests for LivingHIRPA: O(1) streaming parity, Alpha-Washout, thin-QR clipping, Layer 0 axioms, sleep, and snapshots."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from src.torch_hirpa.cognitive_core.axioms import CoreAxiomBundle
from src.torch_hirpa.cognitive_core.config import local_probe_config
from src.torch_hirpa.cognitive_core.frontend import ProtectedByteSubwordTokenizer, RoleTokenIDs
from src.torch_hirpa.cognitive_core.living_brain import (
    EpisodicRingBuffer,
    LivingBrainConfig,
    LivingHIRPA,
    clip_lora_spectral_norm,
    exact_thin_qr_spectral_norm,
)
from src.torch_hirpa.cognitive_core.visual_stimuli import pil_to_rgba_tensor
from src.torch_hirpa.cognitive_core.zero_trust import ZeroTrustDualDoorHIRPA


def _build_tiny_model(
    vocab_size: int = 282,
    enable_vision: bool = True,
    repeat_passes: int = 2,
    mixer_loop_count: int = 2,
) -> ZeroTrustDualDoorHIRPA:
    torch.manual_seed(42)
    config = local_probe_config(
        vocab_size=vocab_size,
        model_dimension=64,
        physical_layer_count=4,
        repeat_passes=repeat_passes,
        full_attention_interval=4,
    )
    config.monotone_slot_decay = True
    config.tie_embeddings = False
    model = ZeroTrustDualDoorHIRPA(
        config,
        mixer_loop_count=mixer_loop_count,
        enable_vision=enable_vision,
        visual_stem_kind="clifford",
    )
    model.eval()
    return model


def test_streaming_forward_matches_full_sequence_exactly() -> None:
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    model = _build_tiny_model(vocab_size=tokenizer.vocab_size, enable_vision=False)
    sample = "<obs>사실 기록.<speech:3>질문이 있어.<thought>확인 중.<speech:0>답변"
    token_ids = torch.tensor([tokenizer.encode(sample)], dtype=torch.long)

    with torch.no_grad():
        full_logits = model(token_ids)

        split_index = token_ids.shape[1] // 2
        chunk_1 = token_ids[:, :split_index]
        logits_1, state, _ = model.forward_streaming(
            chunk_1,
            state=None,
            alpha_washout_protection=False,
            local_ring_capacity=512,
        )
        step_logits_list = [logits_1]
        for pos in range(split_index, token_ids.shape[1]):
            step_logits, state, _ = model.forward_streaming(
                token_ids[:, pos : pos + 1],
                state=state,
                alpha_washout_protection=False,
                local_ring_capacity=512,
            )
            step_logits_list.append(step_logits)
        streamed_logits = torch.cat(step_logits_list, dim=1)

    max_diff = float((full_logits - streamed_logits).abs().max().item())
    assert max_diff < 1e-4, f"Streaming mismatch: max_diff={max_diff}"
    assert state.bytes_lived == token_ids.shape[1]


def test_alpha_washout_protection_preserves_deep_obs_under_chatter() -> None:
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    model = _build_tiny_model(
        vocab_size=tokenizer.vocab_size,
        enable_vision=False,
        repeat_passes=1,
        mixer_loop_count=1,
    )
    with torch.no_grad():
        model.write_gate_logits[2] = -3.5
        model.write_gate_logits[8] = 3.0

    obs_ids = torch.tensor([tokenizer.encode("<obs>The vault code is 7391.")], dtype=torch.long)
    chatter_ids = torch.tensor(
        [tokenizer.encode("<speech:4>" + ("random external chatter " * 12))],
        dtype=torch.long,
    )

    with torch.no_grad():
        _, state_unprotected, _ = model.forward_streaming(obs_ids, alpha_washout_protection=False)
        _, state_protected, _ = model.forward_streaming(obs_ids, alpha_washout_protection=True)

        deep_before = state_protected.deltanet_states[(0, 0, 0)].recurrent_state[0, -1].clone()
        assert float(deep_before.norm().item()) > 0.0

        _, after_unprotected, _ = model.forward_streaming(
            chatter_ids, state=state_unprotected, alpha_washout_protection=False
        )
        _, after_protected, _ = model.forward_streaming(
            chatter_ids, state=state_protected, alpha_washout_protection=True
        )

    deep_unprotected = after_unprotected.deltanet_states[(0, 0, 0)].recurrent_state[0, -1]
    deep_protected = after_protected.deltanet_states[(0, 0, 0)].recurrent_state[0, -1]

    cos_unprotected = float(
        torch.nn.functional.cosine_similarity(
            deep_before.flatten().unsqueeze(0), deep_unprotected.flatten().unsqueeze(0)
        ).item()
    )
    cos_protected = float(
        torch.nn.functional.cosine_similarity(
            deep_before.flatten().unsqueeze(0), deep_protected.flatten().unsqueeze(0)
        ).item()
    )
    norm_ratio_protected = float(deep_protected.norm().item() / deep_before.norm().clamp_min(1e-6).item())
    norm_ratio_unprotected = float(deep_unprotected.norm().item() / deep_before.norm().clamp_min(1e-6).item())
    assert norm_ratio_protected > norm_ratio_unprotected
    assert cos_protected >= cos_unprotected


def test_exact_thin_qr_spectral_clipping_bounds_lora_norm() -> None:
    torch.manual_seed(9)
    lora_b = torch.randn(64, 8) * 2.5
    lora_a = torch.randn(8, 128) * 2.5

    exact_full = float(torch.linalg.matrix_norm(lora_b @ lora_a, ord=2).item())
    exact_qr = float(exact_thin_qr_spectral_norm(lora_b, lora_a).item())
    assert abs(exact_full - exact_qr) < 1e-4

    target_cap = 0.25
    clipped_norm = clip_lora_spectral_norm(lora_b, lora_a, max_spectral_norm=target_cap)
    after_full = float(torch.linalg.matrix_norm(lora_b @ lora_a, ord=2).item())
    assert clipped_norm <= target_cap + 1e-5
    assert after_full <= target_cap + 1e-4


def test_layer0_axioms_seal_and_zero_flip_rollback(tmp_path: Path) -> None:
    axioms_path = Path("data/axioms/core_axioms_v1.jsonl")
    assert axioms_path.exists()
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    model = _build_tiny_model(
        vocab_size=tokenizer.vocab_size,
        enable_vision=False,
        repeat_passes=1,
        mixer_loop_count=1,
    )
    device = torch.device("cpu")
    bundle = CoreAxiomBundle.compile_from_jsonl(
        model, tokenizer, axioms_path, device, max_probes=8
    )
    assert len(bundle.probes) == 8

    sealed_file = tmp_path / "axioms.safetensors"
    digest = bundle.save_sealed(sealed_file)
    file_mode = stat.S_IMODE(os.stat(sealed_file).st_mode)
    assert (file_mode & stat.S_IWUSR) == 0

    reloaded = CoreAxiomBundle.load_sealed(sealed_file, expected_sha256=digest)
    audit_clean = reloaded.audit(model, device)
    assert audit_clean.passed is True
    assert audit_clean.rank12_flip_count == 0
    assert audit_clean.mean_weighted_kl < 1e-5

    brain = LivingHIRPA(
        model=model,
        tokenizer=tokenizer,
        device=device,
        config=LivingBrainConfig(
            surprise_admit_threshold=0.0,
            max_rank12_axiom_kl=1e-9,
            max_audit_dream_kl=10.0,
            max_entropy_drift_ratio=10.0,
            dream_kl_weight=0.0,
            axiom_kl_weight=0.0,
            spectral_epsilon=5.0,
        ),
        axioms=reloaded,
    )
    brain.episodic.admit("<obs>테스트 사건.<speech:0>확인했습니다.<EOS>")
    weights_before = {k: v.detach().clone() for k, v in brain.model.state_dict().items()}
    report = brain.sleep(budget="nap", steps=2, learning_rate=5e-2)
    assert report.merged is False
    assert "axiom" in report.rollback_reason.lower() or "dream" in report.rollback_reason.lower() or "loss" in report.rollback_reason.lower()
    for key, before_tensor in weights_before.items():
        assert torch.equal(before_tensor, brain.model.state_dict()[key])


def test_living_hirpa_react_multimodal_sleep_save_load_roundtrip(tmp_path: Path) -> None:
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    model = _build_tiny_model(
        vocab_size=tokenizer.vocab_size,
        enable_vision=True,
        repeat_passes=1,
        mixer_loop_count=1,
    )
    device = torch.device("cpu")
    axioms = CoreAxiomBundle.compile_from_jsonl(
        model, tokenizer, Path("data/axioms/core_axioms_v1.jsonl"), device, max_probes=4
    )
    config = LivingBrainConfig(
        speech_consolidation_mode="attribution",
        persist_attention_kv=True,
        surprise_admit_threshold=0.0,
        max_audit_dream_kl=5.0,
        max_entropy_drift_ratio=1.0,
        max_rank12_axiom_kl=5.0,
        dream_kl_weight=0.05,
        axiom_kl_weight=0.05,
    )
    brain = LivingHIRPA(
        model=model,
        tokenizer=tokenizer,
        device=device,
        config=config,
        axioms=axioms,
    )

    text_reaction = brain.react("오늘 날씨 어때?", speaker_id=3, max_new_bytes=12)
    assert text_reaction.admitted_to_episodic is True
    assert len(brain.episodic.fresh) == 1
    assert b"speaker_3 claimed:" in brain.episodic.fresh[0]

    image = Image.new("RGB", (64, 64), (240, 240, 240))
    ImageDraw.Draw(image).rectangle([12, 12, 48, 48], fill=(220, 40, 40))
    image_tensor = pil_to_rgba_tensor(image)
    vision_reaction = brain.react("무슨 색이야?", image=image_tensor, speaker_id=2, max_new_bytes=10)
    assert vision_reaction.telemetry.mean_surprise >= 0.0
    assert brain.state.bytes_lived > 20

    sleep_report = brain.sleep(budget="nap", steps=3, learning_rate=2e-3)
    assert sleep_report.steps_run == 3
    assert sleep_report.merged is True
    assert brain.sleep_cycles == 1
    assert len(brain.episodic.fresh) == 0
    assert len(brain.episodic.rehearsal) >= 1

    snapshot_dir = tmp_path / "brain.hirpa"
    brain.save(snapshot_dir)
    assert (snapshot_dir / "model.safetensors").exists()
    assert (snapshot_dir / "state.safetensors").exists()
    assert (snapshot_dir / "episodic.bin").stat().st_size <= 64 * 1024
    assert (snapshot_dir / "axioms.safetensors").exists()
    assert (snapshot_dir / "manifest.json").exists()

    reloaded = LivingHIRPA.load(snapshot_dir, device=device)
    assert reloaded.sleep_cycles == 1
    assert reloaded.state.bytes_lived == brain.state.bytes_lived
    assert reloaded.tokenizer.enable_multi_party_speech is True
    assert len(reloaded.axioms.probes) == 4

    probe_ids = torch.tensor([tokenizer.encode("<speech:5>안녕<speech:0>")], dtype=torch.long)
    with torch.no_grad():
        logits_a, _, _ = brain.model.forward_streaming(probe_ids, state=brain.state)
        logits_b, _, _ = reloaded.model.forward_streaming(probe_ids, state=reloaded.state)
    assert torch.allclose(logits_a, logits_b, atol=1e-5)

    buffer = EpisodicRingBuffer()
    for index in range(90):
        buffer.admit(f"episode_{index}_" + ("x" * 600))
    assert len(buffer.fresh) == 64
    assert len(buffer.to_bytes()) <= 64 * 1024
