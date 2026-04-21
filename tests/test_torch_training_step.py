"""PyTest tests for HIRPA single training step."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.torch_hirpa import BaseHIRPA, HIRPAConfig
from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.training_step import training_step


@pytest.fixture
def tiny_setup():
    torch.manual_seed(0)
    config = HIRPAConfig(
        slot_dimension=16,
        slot_count=4,
        batch_size=4,
        reference_turn_length=8.0,
        initialization_scale=0.05,
        vocab_size=32,
    )
    model = BaseHIRPA(config)
    embedding = TiedCharacterEmbedding(
        vocab_size=config.vocab_size,
        slot_dimension=config.slot_dimension,
        initialization_scale=config.initialization_scale,
    )
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(embedding.parameters()),
        lr=3e-2,
    )
    return config, model, embedding, optimizer


def test_single_training_step_reduces_loss(tiny_setup) -> None:
    config, model, embedding, optimizer = tiny_setup
    batch_size = config.batch_size
    sequence_length = 3

    # Fixed deterministic task: input tokens are k; target is k. Pure
    # autoencoder/identity task — the model + embedding only need to
    # learn to push u_0 into the right embedding row.
    input_token_ids = torch.tensor(
        [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
    )
    target_token_ids = torch.tensor([1, 4, 7, 10])

    slots = torch.zeros(
        batch_size, config.slot_count, config.slot_dimension
    )

    loss_values = []
    for _ in range(40):
        result = training_step(
            model, embedding,
            input_token_ids, target_token_ids,
            slots, optimizer,
        )
        loss_values.append(result.loss_value)

    initial_loss = sum(loss_values[:5]) / 5.0
    final_loss = sum(loss_values[-5:]) / 5.0
    assert final_loss < initial_loss, (
        f"expected loss to decrease, but final={final_loss} vs initial={initial_loss}"
    )


def test_training_step_returns_finite_metrics(tiny_setup) -> None:
    config, model, embedding, optimizer = tiny_setup
    batch_size = config.batch_size
    input_token_ids = torch.tensor([[0, 1, 2]] * batch_size)
    target_token_ids = torch.tensor([0] * batch_size)
    slots = torch.zeros(
        batch_size, config.slot_count, config.slot_dimension
    )
    result = training_step(
        model, embedding,
        input_token_ids, target_token_ids,
        slots, optimizer,
    )
    import math
    assert math.isfinite(result.loss_value)
    assert math.isfinite(result.halt_mean)
    assert math.isfinite(result.gradient_norm_pre_clip)
    assert result.loss_value > 0.0


def test_training_step_updates_model_parameters(tiny_setup) -> None:
    config, model, embedding, optimizer = tiny_setup
    batch_size = config.batch_size
    input_token_ids = torch.tensor([[0, 1, 2]] * batch_size)
    target_token_ids = torch.tensor([5] * batch_size)
    slots = torch.zeros(
        batch_size, config.slot_count, config.slot_dimension
    )
    parameter_snapshot = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }
    training_step(
        model, embedding,
        input_token_ids, target_token_ids,
        slots, optimizer,
    )
    any_updated = False
    for name, parameter in model.named_parameters():
        if not torch.allclose(parameter, parameter_snapshot[name]):
            any_updated = True
    assert any_updated
