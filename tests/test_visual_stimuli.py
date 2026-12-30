"""Local tests for built-in VisualCortexStem, multimodal forward, and visual stimuli."""

from __future__ import annotations

import random
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.eval_visual_cortex import evaluate_visual_cortex
from scripts.run_live_cls_pilot import (
    MockParentVoice,
    generate_live_visual_parent_lessons,
)
from src.torch_hirpa.cognitive_core import ZeroTrustDualDoorHIRPA, local_probe_config
from src.torch_hirpa.cognitive_core.frontend import ProtectedByteSubwordTokenizer, RoleTokenIDs
from src.torch_hirpa.cognitive_core.visual_stimuli import (
    FontPool,
    augment_photo_image,
    load_photo_caption_pairs,
    sample_multifont_text_stimulus,
    sample_photo_caption_stimulus,
    sample_random_visual_stimulus,
    sample_shape_scene_stimulus,
)


def test_multifont_warped_text_and_procedural_stimuli(tmp_path: Path) -> None:
    pool = FontPool()
    rng = random.Random(42)

    clear_ko = sample_multifont_text_stimulus(pool, rng, lang="ko", occlude=False)
    assert clear_ko.image_tensor.shape[0] == 4
    assert 0.0 <= float(clear_ko.image_tensor.min()) <= float(clear_ko.image_tensor.max()) <= 1.0
    assert not clear_ko.expects_abstain and clear_ko.target_text

    occluded_en = sample_multifont_text_stimulus(pool, rng, lang="en", occlude=True)
    assert occluded_en.expects_abstain and occluded_en.hidden_fact

    # Verify photo augmentation path (flip, perspective warp, color jitter) using a saved image
    sample_photo = tmp_path / "photo.png"
    clear_ko.image_pil.save(sample_photo)
    warped_photo = augment_photo_image(clear_ko.image_pil, 160, 128, rng)
    assert warped_photo.size == (160, 128)

    over_photo = sample_multifont_text_stimulus(
        pool, rng, lang="ko", occlude=False, photo_paths=[sample_photo]
    )
    assert over_photo.image_tensor.shape[0] == 4

    shape_clear = sample_shape_scene_stimulus(rng, lang="ko", occlude=False)
    shape_occ = sample_shape_scene_stimulus(rng, lang="en", occlude=True)
    assert shape_clear.image_tensor.shape[0] == 4
    assert shape_occ.expects_abstain and shape_occ.hidden_fact

    images_dir = tmp_path / "Images"
    images_dir.mkdir()
    clear_ko.image_pil.save(images_dir / "sample_001.jpg")
    (tmp_path / "captions.txt").write_text(
        "image,caption\nsample_001.jpg,A red dog walks beside a wooden fence.\n",
        encoding="utf-8",
    )
    caption_pairs = load_photo_caption_pairs(tmp_path)
    assert len(caption_pairs) == 1
    photo_clear = sample_photo_caption_stimulus(caption_pairs, rng, occlude=False)
    photo_occluded = sample_photo_caption_stimulus(caption_pairs, rng, occlude=True)
    assert photo_clear.kind == "visual_photo_caption" and not photo_clear.expects_abstain
    assert photo_occluded.expects_abstain and photo_occluded.hidden_fact

    lessons = generate_live_visual_parent_lessons(
        MockParentVoice("parent_mock"),
        caption_pairs,
        lesson_count=4,
        parent_batch_size=2,
        rng=rng,
    )
    assert len(lessons) == 4
    assert {lesson.lang for lesson in lessons} == {"ko", "en"}


def test_visual_cortex_eval_suite_smoke() -> None:
    tokenizer = ProtectedByteSubwordTokenizer()
    cfg = local_probe_config(
        local_mixer="deltanet",
        frontend="subword",
        vocab_size=tokenizer.vocab_size,
        model_dimension=64,
        physical_layer_count=2,
        repeat_passes=2,
        full_attention_interval=2,
    )
    cfg.monotone_slot_decay = True
    cfg.tie_embeddings = False
    torch.manual_seed(3)
    model = ZeroTrustDualDoorHIRPA(cfg, mixer_loop_count=2)
    model.attach_visual_cortex()

    report = evaluate_visual_cortex(
        model,
        tokenizer,
        torch.device("cpu"),
        text_sample_count=4,
        shape_sample_count=4,
        seed=17,
        max_decode_bytes=8,
    )
    assert report["total_stimuli"] == 8
    assert 0.0 <= report["occlusion_abstain_auroc"] <= 1.0
    assert len(report["samples"]) == 8


def test_visual_cortex_attach_preserves_text_and_trains_multimodal() -> None:
    tokenizer = ProtectedByteSubwordTokenizer()
    cfg = local_probe_config(
        local_mixer="deltanet",
        frontend="subword",
        vocab_size=tokenizer.vocab_size,
        model_dimension=64,
        physical_layer_count=4,
        repeat_passes=2,
        full_attention_interval=4,
    )
    cfg.monotone_slot_decay = True
    cfg.tie_embeddings = False

    torch.manual_seed(7)
    model = ZeroTrustDualDoorHIRPA(cfg, mixer_loop_count=2)
    text_ids = torch.tensor([tokenizer.encode("<obs>ok<speech>hi<answer>")], dtype=torch.long)
    with torch.no_grad():
        logits_before = model(text_ids).clone()

    # Attaching built-in VisualCortexStem must leave text-only forward bit-identical.
    model.attach_visual_cortex()
    with torch.no_grad():
        logits_after = model(text_ids)
    assert torch.equal(logits_before, logits_after)

    pool = FontPool()
    rng = random.Random(11)
    stimulus = sample_random_visual_stimulus(pool, rng)
    prefix_ids = torch.tensor([tokenizer.encode(stimulus.prompt_prefix)], dtype=torch.long)
    target_tokens = (
        [RoleTokenIDs.ABSTAIN]
        if stimulus.expects_abstain
        else tokenizer.encode(stimulus.target_text) + [RoleTokenIDs.EOS]
    )
    suffix_full = tokenizer.encode(stimulus.prompt_suffix) + target_tokens
    suffix_in = torch.tensor([suffix_full[:-1]], dtype=torch.long)
    image_batch = stimulus.image_tensor.unsqueeze(0)

    logits = model.forward_multimodal(prefix_ids, image_batch, suffix_in)
    assert torch.isfinite(logits).all()

    suffix_logits = logits[:, -len(target_tokens) :, :]
    target_tensor = torch.tensor([target_tokens], dtype=torch.long)
    loss = F.cross_entropy(suffix_logits.reshape(-1, suffix_logits.size(-1)), target_tensor.reshape(-1))
    loss.backward()
    assert model.visual_cortex is not None
    assert any(param.grad is not None and param.grad.abs().sum() > 0 for param in model.visual_cortex.parameters())
