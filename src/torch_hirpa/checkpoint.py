"""Safetensors-based checkpoint I/O for PyTorch HIRPA.

Weight exchange format between PyTorch training (Colab) and Mojo
inference (local/production). Safetensors was chosen over pickle /
torch.save because:
- Stable binary format readable from non-Python runtimes.
- No `pickle` code-execution risk when loading third-party checkpoints.
- Tensor-only — plain `dict[str, tensor]`. Config travels as a
  companion JSON file so the spec is recoverable without the Python
  class.

Write: `save_checkpoint(path, model, embedding, config, optimizer_state=None)`
Read:  `load_checkpoint(path, model, embedding)`

Tensor naming follows `module.parameter` convention so both
`torch.nn.Module.state_dict` and future Mojo loaders can match by string
key.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from src.torch_hirpa.config import HIRPAConfig
from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.model import BaseHIRPA


def _prefixed_state_dict(module: torch.nn.Module, prefix: str) -> dict[str, torch.Tensor]:
    return {
        f"{prefix}.{name}": parameter.detach().contiguous().cpu()
        for name, parameter in module.named_parameters()
    }


def save_checkpoint(
    directory_path: str,
    model: BaseHIRPA,
    embedding: TiedCharacterEmbedding,
    config: HIRPAConfig,
) -> None:
    """Save weights (safetensors) + config (json) to a directory."""
    os.makedirs(directory_path, exist_ok=True)
    state: dict[str, torch.Tensor] = {}
    state.update(_prefixed_state_dict(model, "model"))
    state.update(_prefixed_state_dict(embedding, "embedding"))
    weights_path = Path(directory_path) / "weights.safetensors"
    save_file(state, str(weights_path))
    config_path = Path(directory_path) / "config.json"
    with open(config_path, "w") as file_handle:
        json.dump(dataclasses.asdict(config), file_handle, indent=2)


def _load_prefixed_state_dict(
    full_state: dict[str, torch.Tensor], prefix: str
) -> dict[str, torch.Tensor]:
    trimmed: dict[str, torch.Tensor] = {}
    prefix_with_dot = f"{prefix}."
    for name, tensor in full_state.items():
        if name.startswith(prefix_with_dot):
            trimmed[name[len(prefix_with_dot):]] = tensor
    return trimmed


def load_checkpoint(
    directory_path: str,
    model: BaseHIRPA,
    embedding: TiedCharacterEmbedding,
) -> HIRPAConfig:
    """Load weights (in place) + config into a freshly-constructed model/embedding."""
    weights_path = Path(directory_path) / "weights.safetensors"
    state = load_file(str(weights_path))
    model.load_state_dict(_load_prefixed_state_dict(state, "model"))
    embedding.load_state_dict(_load_prefixed_state_dict(state, "embedding"))
    config_path = Path(directory_path) / "config.json"
    with open(config_path) as file_handle:
        config_data = json.load(file_handle)
    return HIRPAConfig(**config_data)


def save_fractal_checkpoint(
    directory_path: str,
    fractal_model,
    embedding: TiedCharacterEmbedding,
    config: HIRPAConfig,
) -> None:
    """Save a FractalHIRPA (outer + inner + embedding) with enough metadata
    to reload in either shared or separate mode."""
    os.makedirs(directory_path, exist_ok=True)
    state: dict[str, torch.Tensor] = {}
    state.update(_prefixed_state_dict(fractal_model.outer, "outer"))
    if not fractal_model.shared:
        state.update(_prefixed_state_dict(fractal_model.inner, "inner"))
    state.update(_prefixed_state_dict(embedding, "embedding"))
    weights_path = Path(directory_path) / "weights.safetensors"
    save_file(state, str(weights_path))
    config_path = Path(directory_path) / "config.json"
    with open(config_path, "w") as file_handle:
        json.dump(
            {
                **dataclasses.asdict(config),
                "_fractal_shared": fractal_model.shared,
            },
            file_handle,
            indent=2,
        )


def load_fractal_checkpoint(
    directory_path: str,
    fractal_model,
    embedding: TiedCharacterEmbedding,
) -> HIRPAConfig:
    weights_path = Path(directory_path) / "weights.safetensors"
    state = load_file(str(weights_path))
    fractal_model.outer.load_state_dict(_load_prefixed_state_dict(state, "outer"))
    if not fractal_model.shared:
        fractal_model.inner.load_state_dict(_load_prefixed_state_dict(state, "inner"))
    embedding.load_state_dict(_load_prefixed_state_dict(state, "embedding"))
    config_path = Path(directory_path) / "config.json"
    with open(config_path) as file_handle:
        raw = json.load(file_handle)
    raw.pop("_fractal_shared", None)
    return HIRPAConfig(**raw)


def save_training_state(
    directory_path: str,
    optimizer: torch.optim.Optimizer,
    step: int,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> None:
    """Persist optimizer + scheduler state + step counter for resume."""
    os.makedirs(directory_path, exist_ok=True)
    torch.save(optimizer.state_dict(), Path(directory_path) / "optimizer.pt")
    if scheduler is not None:
        torch.save(
            scheduler.state_dict(), Path(directory_path) / "scheduler.pt"
        )
    with open(Path(directory_path) / "progress.json", "w") as file_handle:
        json.dump({"step": int(step)}, file_handle)


def load_training_state(
    directory_path: str,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> int:
    """Load optimizer (+ optional scheduler) state. Returns step counter,
    or 0 if the checkpoint predates resume support."""
    optimizer_path = Path(directory_path) / "optimizer.pt"
    progress_path = Path(directory_path) / "progress.json"
    if not optimizer_path.exists() or not progress_path.exists():
        return 0
    optimizer_state = torch.load(
        str(optimizer_path), map_location=device, weights_only=True
    )
    optimizer.load_state_dict(optimizer_state)
    scheduler_path = Path(directory_path) / "scheduler.pt"
    if scheduler is not None and scheduler_path.exists():
        scheduler_state = torch.load(
            str(scheduler_path), map_location=device, weights_only=True
        )
        scheduler.load_state_dict(scheduler_state)
    with open(progress_path) as file_handle:
        progress = json.load(file_handle)
    return int(progress["step"])
