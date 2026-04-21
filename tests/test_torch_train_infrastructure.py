"""Tests for LR schedule, evaluation, and checkpoint resume."""

from __future__ import annotations

import math
import os
import tempfile

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from torch.utils.data import DataLoader, Subset

from src.torch_hirpa import BaseHIRPA, HIRPAConfig
from src.torch_hirpa.checkpoint import (
    load_checkpoint,
    load_training_state,
    save_checkpoint,
    save_training_state,
)
from src.torch_hirpa.dataset import TokenizedExampleDataset, collate_pad_questions
from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.evaluation import evaluate_perplexity
from src.torch_hirpa.training_step import cosine_with_warmup_factor, training_step


def test_cosine_with_warmup_ramps_up_then_decays() -> None:
    warmup = 100
    total = 1000
    assert cosine_with_warmup_factor(0, warmup, total) == 0.0
    mid_warmup = cosine_with_warmup_factor(50, warmup, total)
    assert 0.45 < mid_warmup < 0.55
    peak = cosine_with_warmup_factor(100, warmup, total)
    assert peak == pytest.approx(1.0)
    mid_decay = cosine_with_warmup_factor(550, warmup, total)
    assert 0.45 < mid_decay < 0.55
    end = cosine_with_warmup_factor(1000, warmup, total)
    assert end == pytest.approx(0.0, abs=1e-6)


def test_cosine_with_no_warmup_starts_at_peak() -> None:
    assert cosine_with_warmup_factor(0, 0, 100) == pytest.approx(1.0)


def _write_mini_tsv(path: str, example_count: int = 40) -> None:
    with open(path, "w") as file_handle:
        file_handle.write("# mini tsv\n")
        for index in range(example_count):
            question_ids = ",".join(
                str((index + offset) % 20 + 1) for offset in range(3)
            )
            answer_id = (index % 5) + 1
            file_handle.write(f"{question_ids}\t{answer_id}\n")


def _build_tiny_model():
    torch.manual_seed(0)
    config = HIRPAConfig(
        slot_dimension=8, slot_count=4, batch_size=4, vocab_size=32,
    )
    model = BaseHIRPA(config)
    embedding = TiedCharacterEmbedding(
        vocab_size=config.vocab_size, slot_dimension=config.slot_dimension
    )
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(embedding.parameters()), lr=3e-3
    )
    return config, model, embedding, optimizer


def test_evaluate_perplexity_runs_and_returns_finite_metrics() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        tsv_path = os.path.join(temp_dir, "mini.tsv")
        _write_mini_tsv(tsv_path)
        dataset = TokenizedExampleDataset(tsv_path)
        eval_subset = Subset(dataset, list(range(10, len(dataset))))
        eval_loader = DataLoader(
            eval_subset, batch_size=4, shuffle=False,
            collate_fn=collate_pad_questions, drop_last=False,
        )
        _config, model, embedding, _optimizer = _build_tiny_model()
        result = evaluate_perplexity(
            model, embedding, eval_loader, torch.device("cpu")
        )
        assert math.isfinite(result.mean_loss)
        assert math.isfinite(result.perplexity)
        assert result.example_count == len(eval_subset)
        assert result.mean_loss > 0.0


def test_checkpoint_resume_preserves_optimizer_state_and_step() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        tsv_path = os.path.join(temp_dir, "mini.tsv")
        _write_mini_tsv(tsv_path)
        dataset = TokenizedExampleDataset(tsv_path)
        train_loader = DataLoader(
            Subset(dataset, list(range(0, 30))),
            batch_size=4, shuffle=False,
            collate_fn=collate_pad_questions, drop_last=True,
        )
        config, model, embedding, optimizer = _build_tiny_model()

        step_count = 0
        for batch in train_loader:
            slots = torch.zeros(
                batch["question_tokens"].shape[0],
                config.slot_count, config.slot_dimension,
            )
            training_step(
                model, embedding,
                batch["question_tokens"],
                batch["first_answer_token"],
                slots, optimizer,
            )
            step_count += 1
            if step_count == 3:
                break

        checkpoint_dir = os.path.join(temp_dir, "ckpt")
        save_checkpoint(checkpoint_dir, model, embedding, config)
        save_training_state(checkpoint_dir, optimizer, step_count)

        # Fresh model + optimizer + load
        config_reloaded, model_reloaded, embedding_reloaded, optimizer_reloaded = (
            _build_tiny_model()
        )
        load_checkpoint(checkpoint_dir, model_reloaded, embedding_reloaded)
        loaded_step = load_training_state(
            checkpoint_dir, optimizer_reloaded, torch.device("cpu")
        )
        assert loaded_step == 3

        # Model weights match
        for name, original_parameter in model.named_parameters():
            loaded_parameter = dict(model_reloaded.named_parameters())[name]
            assert torch.allclose(loaded_parameter, original_parameter)

        # Optimizer state carries Adam moment buffers
        original_adam_state = optimizer.state_dict()["state"]
        loaded_adam_state = optimizer_reloaded.state_dict()["state"]
        assert len(loaded_adam_state) == len(original_adam_state)
        assert len(loaded_adam_state) > 0


def test_load_training_state_returns_zero_when_missing() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        config, _model, _embedding, optimizer = _build_tiny_model()
        step_value = load_training_state(
            temp_dir, optimizer, torch.device("cpu")
        )
        assert step_value == 0
