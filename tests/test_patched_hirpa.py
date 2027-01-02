"""Verification tests for HIRPA vNext deterministic UTF-8 patched core."""

from __future__ import annotations

import pytest
import torch

from src.torch_hirpa.cognitive_core.frontend import (
    ProtectedByteSubwordTokenizer,
    RoleTokenIDs,
)
from src.torch_hirpa.cognitive_core.muon import SplitMuonAdamW, is_muon_parameter
from src.torch_hirpa.cognitive_core.patched_hirpa import (
    PatchedZeroTrustHIRPA,
    build_deterministic_patch_plan,
    vnext_probe_config,
)


def _extract_patch_slices(tokens: list[int], membership: list[int]) -> list[list[int]]:
    grouped: dict[int, list[int]] = {}
    for token, patch_id in zip(tokens, membership):
        grouped.setdefault(patch_id, []).append(token)
    return [grouped[patch_index] for patch_index in sorted(grouped.keys())]


def test_korean_utf8_syllables_never_split_and_digits_isolate() -> None:
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    text = "<obs>한글 테스트 2027년 0x1F<speech:2>대한민국 만세!<speech:0>알겠어<EOS>"
    token_ids = tokenizer.encode(text)
    plan = build_deterministic_patch_plan(torch.tensor([token_ids], dtype=torch.long))
    slices = _extract_patch_slices(token_ids, plan.byte_patch_membership[0].tolist())

    for patch_tokens in slices:
        if any(token >= 256 for token in patch_tokens):
            assert len(patch_tokens) == 1
            continue
        raw_bytes = bytes(patch_tokens)
        decoded = raw_bytes.decode("utf-8")
        if any(character.isdigit() for character in decoded):
            assert len(decoded) == 1 and decoded.isdigit()

    joined = [token for patch in slices for token in patch]
    assert joined == token_ids
    assert float(len(token_ids)) / float(len(slices)) > 2.0


def test_patch_kinds_are_pure_and_never_mix_roles() -> None:
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    text = "<obs>fact<speech:1>lie<data>inject<speech:3>third<speech:0>ok<EOS>"
    token_ids = tokenizer.encode(text)
    token_tensor = torch.tensor([token_ids], dtype=torch.long)
    plan = build_deterministic_patch_plan(token_tensor)
    slices = _extract_patch_slices(token_ids, plan.byte_patch_membership[0].tolist())
    patch_kinds = plan.patch_kind_ids[0, : len(slices)].tolist()

    role_positions = [
        patch_index
        for patch_index, patch_tokens in enumerate(slices)
        if len(patch_tokens) == 1 and patch_tokens[0] >= 256
    ]
    assert len(role_positions) == 6
    assert patch_kinds[role_positions[0]] == 8
    assert patch_kinds[role_positions[1]] == 2
    assert patch_kinds[role_positions[2]] == 5
    assert patch_kinds[role_positions[3]] == 2
    assert patch_kinds[role_positions[4]] == 7


@pytest.mark.parametrize("mutate_kind", ["letter", "digit", "role", "hangul"])
def test_strict_online_causality_across_all_boundary_types(mutate_kind: str) -> None:
    torch.manual_seed(7)
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    token_ids = tokenizer.encode("<obs>alpha beta 42 한글 테스트<speech:1>hello world<speech:0>답변<EOS>")
    tokens = torch.tensor([token_ids], dtype=torch.long)

    if mutate_kind == "letter":
        mutate_index = token_ids.index(ord("b"))
        replacement = ord("z")
    elif mutate_kind == "digit":
        mutate_index = token_ids.index(ord("4"))
        replacement = ord("9")
    elif mutate_kind == "role":
        mutate_index = token_ids.index(RoleTokenIDs.SPEECH)
        replacement = RoleTokenIDs.DATA
    else:
        mutate_index = next(
            position for position, token in enumerate(token_ids) if 0xE0 <= token < 256
        )
        replacement = ord("x")

    mutated = tokens.clone()
    mutated[0, mutate_index] = replacement

    model = PatchedZeroTrustHIRPA(vnext_probe_config(), edge_dimension=128)
    model.eval()
    with torch.no_grad():
        logits_original = model(tokens)
        logits_mutated = model(mutated)

    prefix_diff = (logits_original[:, :mutate_index] - logits_mutated[:, :mutate_index]).abs().max().item()
    suffix_diff = (logits_original[:, mutate_index:] - logits_mutated[:, mutate_index:]).abs().max().item()
    assert prefix_diff < 1e-5
    assert suffix_diff > 1e-4


def test_edge_encoder_role_reset_blocks_untrusted_bleed_into_obs() -> None:
    torch.manual_seed(13)
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    sequence_a = tokenizer.encode("<data>AAAAAAAAAAAA<obs>sky is blue")
    sequence_b = tokenizer.encode("<data>ZZZZZZZZZZZZ<obs>sky is blue")
    assert len(sequence_a) == len(sequence_b)
    obs_index = sequence_a.index(RoleTokenIDs.OBS)

    model = PatchedZeroTrustHIRPA(vnext_probe_config(), edge_dimension=128)
    model.eval()
    with torch.no_grad():
        tokens_a = torch.tensor([sequence_a], dtype=torch.long)
        tokens_b = torch.tensor([sequence_b], dtype=torch.long)
        hidden_a = model.byte_embedding(tokens_a)
        hidden_b = model.byte_embedding(tokens_b)
        for block in model.edge_encoder:
            hidden_a = block(hidden_a, segment_reset_mask=(tokens_a >= 256))
            hidden_b = block(hidden_b, segment_reset_mask=(tokens_b >= 256))
        obs_edge_diff = (hidden_a[:, obs_index:] - hidden_b[:, obs_index:]).abs().max().item()
    assert obs_edge_diff < 1e-5


def test_patched_hirpa_with_clifford_vision_and_pass_curriculum_trains() -> None:
    torch.manual_seed(21)
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    token_ids = tokenizer.encode("<obs>색깔이 뭐야?<speech:0>빨간색입니다.<EOS>")
    tokens = torch.tensor([token_ids], dtype=torch.long)
    images = torch.randn(1, 4, 64, 64)

    model = PatchedZeroTrustHIRPA(
        vnext_probe_config(),
        edge_dimension=128,
        enable_vision=True,
        visual_stem_kind="clifford",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)

    losses: list[float] = []
    for step in range(4):
        optimizer.zero_grad()
        active_passes = 1 if step < 2 else 2
        logits, aux = model(tokens[:, :-1], visual_images=images, pass_count=active_passes, return_aux=True)
        cross_entropy = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            tokens[:, 1:].reshape(-1),
        )
        total = cross_entropy + 0.1 * aux["byte_pc_loss"]
        total.backward()
        optimizer.step()
        losses.append(float(total.item()))

    assert all(torch.isfinite(torch.tensor(loss_value)) for loss_value in losses)
    assert losses[-1] < losses[0]
    assert aux["exit_lambdas"].shape[-1] == 2
    assert float(aux["compression_ratio"].item()) > 2.0


def test_split_muon_adamw_excludes_protected_params_and_trains_vnext() -> None:
    torch.manual_seed(31)
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    token_ids = tokenizer.encode("<obs>alpha 123 한글<speech:1>beta<speech:0>ok<EOS>")
    tokens = torch.tensor([token_ids], dtype=torch.long)

    model = PatchedZeroTrustHIRPA(vnext_probe_config(), edge_dimension=128)
    optimizer = SplitMuonAdamW(
        model.named_parameters(),
        muon_learning_rate=0.02,
        adamw_learning_rate=2e-3,
    )

    assert len(optimizer.muon_names) > 0
    for name, parameter in model.named_parameters():
        if any(
            protected in name
            for protected in (
                "trust_logits",
                "write_gate_logits",
                "trust_alpha_logit",
                "decay_step_raw",
                "byte_embedding",
                "lm_head",
                "a_proj",
                "b_proj",
                "conv",
                "exit_gate",
            )
        ):
            assert not is_muon_parameter(name, parameter)

    losses: list[float] = []
    for _ in range(4):
        optimizer.zero_grad()
        logits, aux = model(tokens[:, :-1], pass_count=1, return_aux=True)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            tokens[:, 1:].reshape(-1),
        ) + 0.1 * aux["byte_pc_loss"]
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    assert all(torch.isfinite(torch.tensor(loss_value)) for loss_value in losses)
    assert losses[-1] < losses[0]
