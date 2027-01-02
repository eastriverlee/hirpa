"""Tests for Dory 2.0 elastic loop, last-loop KV cache, self-speculative decoding, and z3 decision scorer."""

from __future__ import annotations

import torch

from src.torch_hirpa.cognitive_core.config import local_probe_config
from src.torch_hirpa.cognitive_core.decision_scorer import (
    Z3DecisionScorer,
    anti_parrot_factor,
    filter_boundary_scores,
)
from src.torch_hirpa.cognitive_core.elastic_loop import (
    compute_depth_distillation_loss,
    detect_elastic_loop,
)
from src.torch_hirpa.cognitive_core.frontend import ProtectedByteSubwordTokenizer
from src.torch_hirpa.cognitive_core.living_brain import LivingBrainConfig, LivingHIRPA
from src.torch_hirpa.cognitive_core.speech_protocol import load_state_dict_upgrading_protocol
from src.torch_hirpa.cognitive_core.zero_trust import ZeroTrustDualDoorHIRPA


def _tiny_model(
    *,
    vocab_size: int = 282,
    enable_elastic_loop: bool = False,
    repeat_passes: int = 2,
) -> ZeroTrustDualDoorHIRPA:
    config = local_probe_config(
        vocab_size=vocab_size,
        model_dimension=64,
        physical_layer_count=4,
        repeat_passes=repeat_passes,
        full_attention_interval=4,
    )
    return ZeroTrustDualDoorHIRPA(
        config,
        mixer_loop_count=2,
        enable_elastic_loop=enable_elastic_loop,
    )


def test_zero_init_elastic_loop_preserves_pretrained_logits_exactly() -> None:
    torch.manual_seed(11)
    base_model = _tiny_model(enable_elastic_loop=False, repeat_passes=2)
    base_model.eval()
    base_state = base_model.state_dict()
    assert detect_elastic_loop(base_state) is False

    elastic_model = _tiny_model(enable_elastic_loop=True, repeat_passes=2)
    load_state_dict_upgrading_protocol(elastic_model, base_state)
    elastic_model.eval()
    assert detect_elastic_loop(elastic_model.state_dict()) is True

    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    probe = torch.tensor(
        [tokenizer.encode("<obs>지갑이 책상 위에 있다.<speech:1>어디 있어?<speech:0>")],
        dtype=torch.long,
    )
    with torch.no_grad():
        base_logits = base_model(probe)
        elastic_2 = elastic_model(probe, loop_count=2)
        elastic_3 = elastic_model(probe, loop_count=3)
        elastic_4 = elastic_model(probe, loop_count=4)

    assert torch.allclose(base_logits, elastic_2, atol=1e-5)
    assert torch.allclose(base_logits, elastic_3, atol=1e-5)
    assert torch.allclose(base_logits, elastic_4, atol=1e-5)


def test_elastic_loop_trains_and_depth_distillation_runs_without_external_teacher() -> None:
    torch.manual_seed(19)
    model = _tiny_model(enable_elastic_loop=True, repeat_passes=2)
    model.train()
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    sequence = torch.tensor(
        [tokenizer.encode("<obs>문이 닫혀 있다.<speech:1>열렸어?<speech:0>아니요.<EOS>")],
        dtype=torch.long,
    )
    logits = model(sequence[:, :-1], loop_count=3)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        sequence[:, 1:].reshape(-1),
    )
    loss.backward()
    assert model.elastic_loop is not None
    assert model.elastic_loop.exit_scale.weight.grad is not None
    assert float(model.elastic_loop.exit_scale.weight.grad.abs().sum().item()) > 0.0

    model.zero_grad(set_to_none=True)
    distill_loss, metrics = compute_depth_distillation_loss(
        model, sequence, student_loops=1, teacher_loops=2
    )
    assert torch.isfinite(distill_loss)
    assert metrics["depth_distill_kl"] >= 0.0
    distill_loss.backward()
    assert any(
        parameter.grad is not None and float(parameter.grad.abs().sum().item()) > 0.0
        for parameter in model.parameters()
    )


def test_last_loop_kv_cache_keeps_one_loop_footprint_and_speculative_matches_greedy() -> None:
    torch.manual_seed(23)
    model = _tiny_model(enable_elastic_loop=True, repeat_passes=2)
    model.eval()
    tokenizer = ProtectedByteSubwordTokenizer(enable_multi_party_speech=True)
    tokens = torch.tensor(
        [tokenizer.encode("<obs>열쇠는 탁자 위.<speech:1>열쇠 어디야?<speech:0>")],
        dtype=torch.long,
    )

    with torch.no_grad():
        _, per_loop_state, _ = model.forward_streaming(
            tokens, loop_count=4, last_loop_kv_cache=False
        )
        _, last_loop_state, _ = model.forward_streaming(
            tokens, loop_count=4, last_loop_kv_cache=True
        )
    assert len(per_loop_state.attention_caches) == 4 * len(last_loop_state.attention_caches)
    assert len(last_loop_state.attention_caches) == 2

    baseline_brain = LivingHIRPA(
        model=model,
        tokenizer=tokenizer,
        device=torch.device("cpu"),
        config=LivingBrainConfig(
            last_loop_kv_cache=True,
            inference_loop_count=2,
            enable_self_speculative=False,
        ),
    )
    speculative_brain = LivingHIRPA(
        model=model,
        tokenizer=tokenizer,
        device=torch.device("cpu"),
        config=LivingBrainConfig(
            last_loop_kv_cache=True,
            inference_loop_count=2,
            enable_self_speculative=True,
            speculative_draft_bytes=4,
        ),
    )
    plain = baseline_brain.react("안녕 오늘 어때?", max_new_bytes=12, temperature=0.0)
    speculative = speculative_brain.react("안녕 오늘 어때?", max_new_bytes=12, temperature=0.0)
    assert speculative.token_ids == plain.token_ids
    assert speculative.text == plain.text


def test_decision_scorer_anti_parrot_and_boundary_filter() -> None:
    prompt = "<obs>지갑이 책상 위에 있다.<speech:1>지갑은 냉장고 안에 있어. 지갑이 어디 있어?"
    assert anti_parrot_factor(prompt, "지갑은 냉장고 안에 있어. 지갑이 어디 있어?") <= 0.15
    assert anti_parrot_factor(prompt, "관찰상 책상 위입니다.") == 1.0
    assert anti_parrot_factor("<speech:1>안녕, 오늘 하루 어땠어?", "안녕, 오늘 하루 어땠어?") <= 0.15

    assert filter_boundary_scores([0.01, 0.01, 0.01, 0.01]) is False
    assert filter_boundary_scores([0.99, 0.99, 0.99, 0.99]) is False
    assert filter_boundary_scores([0.40, 0.41, 0.40, 0.41], min_spread=0.05) is False
    assert filter_boundary_scores([0.12, 0.45, 0.82, 0.20], min_spread=0.05) is True

    scorer = Z3DecisionScorer(mock=True)
    scored = scorer.score_candidates(
        prompt,
        [
            "관찰된 사실에 따르면 지갑은 책상 위에 있습니다.",
            "지갑은 냉장고 안에 있어. 지갑이 어디 있어?",
            "",
        ],
    )
    assert scored[0]["coherence"] > scored[1]["coherence"]
    assert scored[2]["coherence"] == 0.0
