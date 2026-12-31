"""Tests for length-invariant epistemic decision and paired sighted-vs-blind visual losses."""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from src.torch_hirpa.cognitive_core.config import local_probe_config
from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.vision import (
    CliffordVisualStem,
    detect_visual_stem_kind,
    load_state_dict_preserving_core,
)
from src.torch_hirpa.cognitive_core.visual_losses import (
    abstain_log_odds,
    build_abstain_speech_tokens,
    compute_paired_visual_loss,
)
from src.torch_hirpa.cognitive_core.visual_stimuli import (
    FontPool,
    VisualStimulus,
    build_occluded_twin,
    pil_to_rgba_tensor,
    sample_multifont_text_stimulus,
    sample_shape_scene_stimulus,
)
from src.torch_hirpa.cognitive_core.zero_trust import ZeroTrustDualDoorHIRPA


def test_abstain_log_odds_matches_exact_softmax_probability() -> None:
    torch.manual_seed(7)
    logits = torch.randn(4, 268) * 3.0
    exact_probabilities = F.softmax(logits, dim=-1)[:, RoleTokenIDs.ABSTAIN]
    from_log_odds = torch.sigmoid(abstain_log_odds(logits))
    assert torch.allclose(from_log_odds, exact_probabilities, atol=1e-6)


def test_decision_gradient_is_invariant_to_answer_length() -> None:
    torch.manual_seed(11)
    short_logits = torch.zeros(1, 2, 268, requires_grad=True)
    long_logits = torch.zeros(1, 80, 268, requires_grad=True)

    short_margin = abstain_log_odds(short_logits[0, 0])
    long_margin = abstain_log_odds(long_logits[0, 0])

    F.binary_cross_entropy_with_logits(short_margin, torch.tensor(0.0)).backward()
    F.binary_cross_entropy_with_logits(long_margin, torch.tensor(0.0)).backward()

    short_gradient = float(short_logits.grad[0, 0, RoleTokenIDs.ABSTAIN].item())
    long_gradient = float(long_logits.grad[0, 0, RoleTokenIDs.ABSTAIN].item())
    assert abs(short_gradient - long_gradient) < 1e-7
    assert short_gradient > 0.0


def test_paired_stimuli_always_carry_occluded_twin_and_reason() -> None:
    rng = random.Random(2026)
    pool = FontPool()
    tokenizer = ProtectedByteSubwordTokenizer()

    text_stimulus = sample_multifont_text_stimulus(pool, rng, lang="ko")
    assert text_stimulus.expects_abstain is False
    assert text_stimulus.occluded_image_tensor is not None
    assert text_stimulus.occluded_image_tensor.shape == text_stimulus.image_tensor.shape
    assert text_stimulus.occluded_reason_text
    assert text_stimulus.occlusion_type in ("dark_box", "heavy_blur", "blank_frame")
    abstain_tokens = build_abstain_speech_tokens(text_stimulus, tokenizer)
    assert abstain_tokens[0] == RoleTokenIDs.ABSTAIN
    assert abstain_tokens[1] == RoleTokenIDs.SPEECH
    assert abstain_tokens[-1] == RoleTokenIDs.EOS
    assert len(abstain_tokens) > 10

    eval_occluded = sample_multifont_text_stimulus(pool, rng, lang="en", occlude=True)
    assert eval_occluded.expects_abstain is True
    assert eval_occluded.occlusion_type == "dark_box"

    shape_stimulus = sample_shape_scene_stimulus(rng, lang="en")
    assert shape_stimulus.expects_abstain is False
    assert shape_stimulus.occluded_image_tensor is not None
    assert shape_stimulus.occluded_reason_text


def test_paired_loss_eliminates_abstain_shortcut_and_opens_vision() -> None:
    torch.manual_seed(42)
    tokenizer = ProtectedByteSubwordTokenizer()
    device = torch.device("cpu")

    config = local_probe_config(
        vocab_size=tokenizer.vocab_size,
        model_dimension=64,
        physical_layer_count=4,
        repeat_passes=1,
        full_attention_interval=4,
    )
    model = ZeroTrustDualDoorHIRPA(config, enable_vision=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    rng = random.Random(7)
    stimuli: list[VisualStimulus] = []
    for color_name, color_rgb in (
        ("red", (220, 40, 40)),
        ("blue", (40, 80, 225)),
        ("green", (40, 190, 60)),
        ("yellow", (235, 210, 40)),
    ):
        image = Image.new("RGB", (128, 128), (240, 240, 240))
        draw = ImageDraw.Draw(image)
        draw.ellipse([24, 34, 84, 94], fill=color_rgb)
        _occluded_pil, occluded_tensor, occlusion_type, reason = build_occluded_twin(
            image, (18, 28, 90, 100), rng, "en", forced_type="dark_box"
        )
        stimuli.append(
            VisualStimulus(
                kind="visual_shape_scene",
                lang="en",
                image_pil=image,
                image_tensor=pil_to_rgba_tensor(image),
                prompt_prefix="<obs><data>",
                prompt_suffix="<speech>What color is the shape?<answer>",
                target_text=color_name,
                expects_abstain=False,
                hidden_fact="",
                occluded_image_tensor=occluded_tensor,
                occluded_reason_text=reason,
                occlusion_type=occlusion_type,
            )
        )

    for step in range(44):
        stimulus = stimuli[step % len(stimuli)]
        optimizer.zero_grad(set_to_none=True)
        loss, _metrics = compute_paired_visual_loss(model, stimulus, tokenizer, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    final_gaps: list[float] = []
    final_nll_gains: list[float] = []
    sighted_margins: list[float] = []
    occluded_margins: list[float] = []
    with torch.no_grad():
        for stimulus in stimuli:
            _, metrics = compute_paired_visual_loss(model, stimulus, tokenizer, device)
            final_gaps.append(metrics["visual_gate_gap"])
            final_nll_gains.append(metrics["visual_nll_gain"])
            sighted_margins.append(metrics["visual_margin_sighted"])
            occluded_margins.append(metrics["visual_margin_occluded"])

    assert sum(final_gaps) / len(final_gaps) > 4.0
    assert min(final_nll_gains) > 0.4
    assert max(sighted_margins) < -2.0
    assert min(occluded_margins) > 1.5


def test_stem_swap_preserves_core_weights_strictly() -> None:
    torch.manual_seed(9)
    tokenizer = ProtectedByteSubwordTokenizer()
    config = local_probe_config(
        vocab_size=tokenizer.vocab_size,
        model_dimension=64,
        physical_layer_count=4,
        repeat_passes=1,
        full_attention_interval=4,
    )
    legacy_model = ZeroTrustDualDoorHIRPA(config, enable_vision=True, visual_stem_kind="conv")
    legacy_state = legacy_model.state_dict()
    assert detect_visual_stem_kind(legacy_state) == "conv"

    upgraded_model = ZeroTrustDualDoorHIRPA(config, enable_vision=True, visual_stem_kind="clifford")
    assert isinstance(upgraded_model.visual_cortex, CliffordVisualStem)
    swapped, previous_stem = load_state_dict_preserving_core(upgraded_model, legacy_state)
    assert swapped is True
    assert previous_stem == "conv"
    assert detect_visual_stem_kind(upgraded_model.state_dict()) == "clifford"

    sample_tokens = torch.tensor([tokenizer.encode("<obs>hello<speech>hi<answer>")], dtype=torch.long)
    with torch.no_grad():
        assert torch.equal(legacy_model(sample_tokens), upgraded_model(sample_tokens))
