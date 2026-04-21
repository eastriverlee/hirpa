"""PyTest tests for PyTorch checkpoint save/load."""

from __future__ import annotations

import os
import tempfile

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from src.torch_hirpa import BaseHIRPA, HIRPAConfig
from src.torch_hirpa.checkpoint import load_checkpoint, save_checkpoint
from src.torch_hirpa.embedding import TiedCharacterEmbedding


@pytest.fixture
def trained_model_and_embedding():
    torch.manual_seed(0)
    config = HIRPAConfig(
        slot_dimension=8, slot_count=4, batch_size=2,
        reference_turn_length=4.0, vocab_size=32,
        use_predictive_path=True,
        use_hebbian_plasticity=True,
    )
    model = BaseHIRPA(config)
    embedding = TiedCharacterEmbedding(
        vocab_size=config.vocab_size,
        slot_dimension=config.slot_dimension,
    )
    return config, model, embedding


def test_save_and_reload_preserves_weights(trained_model_and_embedding) -> None:
    config, model, embedding = trained_model_and_embedding
    with tempfile.TemporaryDirectory() as temp_dir:
        save_checkpoint(temp_dir, model, embedding, config)
        assert os.path.exists(os.path.join(temp_dir, "weights.safetensors"))
        assert os.path.exists(os.path.join(temp_dir, "config.json"))

        fresh_model = BaseHIRPA(config)
        fresh_embedding = TiedCharacterEmbedding(
            vocab_size=config.vocab_size,
            slot_dimension=config.slot_dimension,
        )
        # Confirm they start different
        assert not torch.allclose(fresh_model.w_v, model.w_v, atol=1e-6)

        loaded_config = load_checkpoint(temp_dir, fresh_model, fresh_embedding)

        # Check every parameter matches
        for original_name, original_parameter in model.named_parameters():
            loaded_parameter = dict(fresh_model.named_parameters())[original_name]
            assert torch.allclose(loaded_parameter, original_parameter)
        for original_name, original_parameter in embedding.named_parameters():
            loaded_parameter = dict(fresh_embedding.named_parameters())[original_name]
            assert torch.allclose(loaded_parameter, original_parameter)
        assert loaded_config.slot_dimension == config.slot_dimension
        assert loaded_config.slot_count == config.slot_count
        assert loaded_config.use_predictive_path == config.use_predictive_path
        assert loaded_config.use_hebbian_plasticity == config.use_hebbian_plasticity


def test_checkpoint_survives_training_step(trained_model_and_embedding) -> None:
    from src.torch_hirpa.training_step import training_step

    config, model, embedding = trained_model_and_embedding
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(embedding.parameters()),
        lr=1e-2,
    )
    input_tokens = torch.tensor([[1, 2, 3], [4, 5, 6]])
    target_tokens = torch.tensor([1, 4])
    slots = torch.zeros(
        config.batch_size, config.slot_count, config.slot_dimension
    )

    # Train a few steps to make weights non-default
    for _ in range(5):
        training_step(
            model, embedding, input_tokens, target_tokens, slots, optimizer
        )
    trained_w_v_snapshot = model.w_v.detach().clone()

    with tempfile.TemporaryDirectory() as temp_dir:
        save_checkpoint(temp_dir, model, embedding, config)
        fresh_model = BaseHIRPA(config)
        fresh_embedding = TiedCharacterEmbedding(
            vocab_size=config.vocab_size,
            slot_dimension=config.slot_dimension,
        )
        load_checkpoint(temp_dir, fresh_model, fresh_embedding)
        assert torch.allclose(fresh_model.w_v, trained_w_v_snapshot)
