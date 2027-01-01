"""Tests for subject-indexed multi-party speech (<speech:0..15>) and warm-start migration."""

from __future__ import annotations

import random

import torch

from src.torch_hirpa.cognitive_core.config import local_probe_config
from src.torch_hirpa.cognitive_core.frontend import (
    MULTI_PARTY_VOCAB_SIZE,
    SPEECH_SPEAKER_COUNT,
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
    infer_kind_ids,
)
from src.torch_hirpa.cognitive_core.masked_corpus import (
    pack_masked_template_batch,
    render_masked_dialogue,
)
from src.torch_hirpa.cognitive_core.speech_protocol import (
    detect_speech_protocol,
    format_multiparty_speech_exchange,
    load_state_dict_upgrading_protocol,
    rewrite_legacy_dialogue_text,
    rotate_peer_dialogue_perspective,
    upgrade_state_dict_to_multiparty,
)
from src.torch_hirpa.cognitive_core.visual_losses import build_abstain_speech_tokens
from src.torch_hirpa.cognitive_core.visual_stimuli import (
    FontPool,
    sample_multifont_text_stimulus,
)
from src.torch_hirpa.cognitive_core.zero_trust import ZeroTrustDualDoorHIRPA


def test_multiparty_tokenizer_longest_match_and_aliases() -> None:
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    assert tokenizer.vocab_size == MULTI_PARTY_VOCAB_SIZE == 282

    for speaker_index in range(SPEECH_SPEAKER_COUNT):
        tag = f"<speech:{speaker_index}>"
        encoded = tokenizer.encode(tag)
        assert encoded == [RoleTokenIDs.speech_id(speaker_index)]
        assert tokenizer.decode(encoded) == tag

    sample = "<speech:12>민수 말<speech:1>지연 말<thought>생각<speech:0>내 답<EOS>"
    ids = tokenizer.encode(sample)
    assert RoleTokenIDs.speech_id(12) in ids
    assert RoleTokenIDs.speech_id(1) in ids
    assert RoleTokenIDs.SPEECH_SELF in ids
    assert tokenizer.decode(ids) == sample

    assert tokenizer.encode("<answer>") == [RoleTokenIDs.SPEECH_SELF]
    assert tokenizer.encode("<speech>") == [RoleTokenIDs.speech_id(1)]
    assert tokenizer.decode([RoleTokenIDs.SPEECH_SELF]) == "<speech:0>"
    assert tokenizer.decode([RoleTokenIDs.speech_id(1)]) == "<speech:1>"


def test_causal_zero_trust_door_maps_all_external_speakers_identically() -> None:
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    text = "<obs>사실<speech:1>A<speech:15>B<thought>내생각<speech:0>내말<EOS>"
    ids = torch.tensor([tokenizer.encode(text)], dtype=torch.long)
    kinds = infer_kind_ids(ids)[0].tolist()

    for speaker_index in range(1, SPEECH_SPEAKER_COUNT):
        speaker_token = RoleTokenIDs.speech_id(speaker_index)
        assert RoleTokenIDs.kind_id_for_token(speaker_token) == 2
        single_kind = infer_kind_ids(torch.tensor([[speaker_token, ord("a")]], dtype=torch.long))
        assert single_kind[0].tolist() == [2, 2]

    assert RoleTokenIDs.kind_id_for_token(RoleTokenIDs.SPEECH_SELF) == 7
    assert RoleTokenIDs.kind_id_for_token(RoleTokenIDs.ABSTAIN) == 7
    assert 8 in kinds and 2 in kinds and 3 in kinds and 7 in kinds

    config = local_probe_config(
        vocab_size=tokenizer.vocab_size,
        model_dimension=64,
        physical_layer_count=4,
        repeat_passes=1,
        full_attention_interval=4,
    )
    model = ZeroTrustDualDoorHIRPA(config)
    with torch.no_grad():
        model.write_gate_logits[2] = -3.5
        model.write_gate_logits[7] = 1.5
        model.write_gate_logits[8] = 2.0
    doors = model.compute_role_doors(
        infer_kind_ids(
            torch.tensor(
                [[RoleTokenIDs.speech_id(1), RoleTokenIDs.speech_id(15), RoleTokenIDs.SPEECH_SELF, RoleTokenIDs.OBS]],
                dtype=torch.long,
            )
        )
    )
    write_gates = doors["write_gate"][0, :, 0]
    assert torch.allclose(write_gates[0], write_gates[1], atol=1e-7)
    assert float(write_gates[0]) < 0.05
    assert float(write_gates[2]) > 0.75
    assert float(write_gates[3]) > 0.85


def test_warm_start_upgrade_preserves_legacy_logits_exactly() -> None:
    torch.manual_seed(17)
    legacy_tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=False)
    multiparty_tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)

    legacy_config = local_probe_config(
        vocab_size=legacy_tokenizer.vocab_size,
        model_dimension=64,
        physical_layer_count=4,
        repeat_passes=1,
        full_attention_interval=4,
    )
    multiparty_config = local_probe_config(
        vocab_size=multiparty_tokenizer.vocab_size,
        model_dimension=64,
        physical_layer_count=4,
        repeat_passes=1,
        full_attention_interval=4,
    )
    legacy_model = ZeroTrustDualDoorHIRPA(legacy_config, enable_vision=True)
    legacy_model.eval()
    legacy_state = legacy_model.state_dict()
    assert detect_speech_protocol(legacy_state) == "legacy"

    multiparty_model = ZeroTrustDualDoorHIRPA(multiparty_config, enable_vision=True)
    upgraded_protocol, swapped_vision, _previous_stem = load_state_dict_upgrading_protocol(
        multiparty_model, legacy_state, init_noise_std=0.0
    )
    multiparty_model.eval()
    assert upgraded_protocol is True
    assert swapped_vision is False
    assert detect_speech_protocol(multiparty_model.state_dict()) == "multiparty"

    probe_legacy = torch.tensor(
        [legacy_tokenizer.encode("<obs>하늘은 파랗다.<speech>하늘 색은?<answer>")],
        dtype=torch.long,
    )
    probe_speaker_1 = torch.tensor(
        [multiparty_tokenizer.encode("<obs>하늘은 파랗다.<speech:1>하늘 색은?<speech:0>")],
        dtype=torch.long,
    )
    probe_speaker_9 = torch.tensor(
        [multiparty_tokenizer.encode("<obs>하늘은 파랗다.<speech:9>하늘 색은?<speech:0>")],
        dtype=torch.long,
    )
    assert torch.equal(probe_legacy, probe_speaker_1)

    with torch.no_grad():
        logits_legacy = legacy_model(probe_legacy)
        logits_speaker_1 = multiparty_model(probe_speaker_1)
        logits_speaker_9 = multiparty_model(probe_speaker_9)

    assert torch.allclose(logits_legacy, logits_speaker_1[..., :268], atol=1e-5)
    assert torch.allclose(logits_speaker_1, logits_speaker_9, atol=1e-5)


def test_multiparty_formatter_enforces_eos_after_self_and_covers_all_speakers() -> None:
    rng = random.Random(2026)
    seen_speakers: set[int] = set()
    for _ in range(120):
        exchange = format_multiparty_speech_exchange(
            ["안녕?", "응 안녕.", "오늘 뭐 해?", "책 읽어."],
            rng,
            overhear_probability=0.0,
        )
        assert "<speech:0>응 안녕.<EOS>" in exchange
        assert "<speech:0>책 읽어.<EOS>" in exchange
        assert "<speech:0>" in exchange
        for speaker_index in range(1, SPEECH_SPEAKER_COUNT):
            if f"<speech:{speaker_index}>" in exchange:
                seen_speakers.add(speaker_index)
    assert seen_speakers == set(range(1, SPEECH_SPEAKER_COUNT))

    overheard = format_multiparty_speech_exchange(
        ["Hi", "Hey", "Ready?", "Yes."],
        random.Random(3),
        overhear_probability=1.0,
    )
    assert "<speech:0>" not in overheard
    assert overheard.endswith("<EOS>")
    assert overheard.count("<EOS>") == 1

    epistemic = rewrite_legacy_dialogue_text(
        "<obs>상자가 닫혀 있다.<speech>안에 뭐가 있지?<answer><abstain><speech>닫혀 있어 못 봅니다.<EOS>",
        random.Random(5),
    )
    assert "<answer>" not in epistemic
    assert "<abstain><speech:0>닫혀 있어 못 봅니다.<EOS>" in epistemic


def test_masked_dialogue_and_visual_abstain_use_speech_0() -> None:
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    record = {
        "id": "ko_mp_01",
        "lang": "ko",
        "domain": "obs_vs_speech",
        "turns": [
            {"role": "obs", "text": "{place1} 표지판에 {p1} 이름이 적혀 있다."},
            {"role": "speech", "text": "{p1:이/가} 빠졌다고 하던데요."},
            {"role": "thought", "text": "표지판에는 {p1:이/가} 남아 있다."},
            {"role": "answer", "text": "{place1} 표지판에는 {p1} 이름이 그대로 있어요."},
        ],
    }
    rendered = render_masked_dialogue(record, tokenizer, random.Random(11), first_mention_weight=0.0)
    assert "<answer>" not in rendered.text
    assert "<speech:0>" in rendered.text
    assert rendered.text.endswith("<EOS>")
    assert rendered.masked_token_count > 0

    tokens, weights = pack_masked_template_batch(
        [
            record,
            {
                "text": "<obs>민수가 빵을 샀다.<speech>민수가 빵을 샀나요?<answer>네, 민수가 빵을 샀어요.<EOS>",
                "mask_entities": ["민수", "빵"],
            },
        ],
        batch_size=2,
        sequence_length=96,
        tokenizer=tokenizer,
        rng=random.Random(13),
    )
    assert len(tokens) == 2 and len(tokens[0]) == 97
    assert any(weight == 0.0 for weight in weights[0])

    stimulus = sample_multifont_text_stimulus(FontPool(), random.Random(9), lang="ko")
    abstain_tokens = build_abstain_speech_tokens(stimulus, tokenizer)
    assert abstain_tokens[0] == RoleTokenIDs.ABSTAIN
    assert abstain_tokens[1] == RoleTokenIDs.SPEECH_SELF
    assert abstain_tokens[-1] == RoleTokenIDs.EOS


def test_perspective_rotation_rotates_peers_but_never_obs_dialogues() -> None:
    peer_turns = [
        {"role": "speech:1", "text": "A1"},
        {"role": "speech:2", "text": "B1"},
        {"role": "speech:3", "text": "C1"},
    ]
    seen_self_texts: set[str] = set()
    rng = random.Random(42)
    for _ in range(40):
        rotated = rotate_peer_dialogue_perspective(peer_turns, rng, overhear_probability=0.0)
        for turn in rotated:
            if turn["role"] == "speech:0":
                seen_self_texts.add(turn["text"])
    assert seen_self_texts == {"A1", "B1", "C1"}

    obs_turns = [
        {"role": "obs", "text": "Direct fact."},
        {"role": "speech:1", "text": "False claim."},
        {"role": "speech:0", "text": "Direct fact holds."},
    ]
    for _ in range(10):
        preserved = rotate_peer_dialogue_perspective(obs_turns, rng, overhear_probability=0.0)
        assert preserved == obs_turns


def test_safe_core_soup_protects_vision_doors_and_decay() -> None:
    from scripts.eval_living_probes import soup_core_weights_preserving_doors_and_vision

    primary = {
        "visual_cortex.proj.weight": torch.ones(4, 4),
        "write_gate_logits": torch.full((9, 1), -3.5),
        "trust_logits": torch.full((9, 1), -3.5),
        "blocks.0.mixer.decay_step_raw": torch.ones(4),
        "blocks.0.ffn.up_proj.weight": torch.zeros(4, 4),
    }
    secondary = {
        "visual_cortex.proj.weight": torch.zeros(4, 4),
        "write_gate_logits": torch.zeros(9, 1),
        "trust_logits": torch.zeros(9, 1),
        "blocks.0.mixer.decay_step_raw": torch.zeros(4),
        "blocks.0.ffn.up_proj.weight": torch.ones(4, 4),
    }
    blended = soup_core_weights_preserving_doors_and_vision(primary, secondary, secondary_weight=0.25)
    assert torch.equal(blended["visual_cortex.proj.weight"], primary["visual_cortex.proj.weight"])
    assert torch.equal(blended["write_gate_logits"], primary["write_gate_logits"])
    assert torch.equal(blended["trust_logits"], primary["trust_logits"])
    assert torch.equal(blended["blocks.0.mixer.decay_step_raw"], primary["blocks.0.mixer.decay_step_raw"])
    assert torch.allclose(blended["blocks.0.ffn.up_proj.weight"], torch.full((4, 4), 0.25))

