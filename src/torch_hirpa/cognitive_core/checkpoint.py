"""Safetensors checkpointing and optional HuggingFace Hub export for cognitive cores."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file


def _render_model_card(metadata: dict[str, Any]) -> str:
    lines = [
        "---",
        "license: apache-2.0",
        "tags:",
        "  - hirpa",
        "  - byte-level",
        "  - non-transformer",
        "  - gated-deltanet",
        "---",
        "",
        f"# {metadata.get('model_name', 'HIRPA Cognitive Core')}",
        "",
        "Tokenizer-free byte-level checkpoint exported by HIRPA.",
        "",
        "## Metadata",
        "",
        "```json",
        json.dumps(metadata, indent=2, ensure_ascii=False),
        "```",
        "",
    ]
    return "\n".join(lines)


def save_cognitive_checkpoint(
    model: nn.Module,
    output_directory: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    tensors = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in model.state_dict().items()
    }
    save_file(tensors, str(directory / "model.safetensors"))

    payload: dict[str, Any] = dict(metadata or {})
    payload.setdefault("model_class", model.__class__.__name__)
    if hasattr(model, "parameter_count"):
        payload.setdefault("parameter_count", int(model.parameter_count()))
    config = getattr(model, "config", None)
    if config is not None and is_dataclass(config) and not isinstance(config, type):
        payload.setdefault("config", asdict(config))

    (directory / "config.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (directory / "README.md").write_text(_render_model_card(payload), encoding="utf-8")
    return directory


def load_cognitive_checkpoint(
    model: nn.Module,
    checkpoint_directory: str | Path,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    directory = Path(checkpoint_directory)
    tensors = load_file(str(directory / "model.safetensors"), device=str(device))
    model.load_state_dict(tensors, strict=True)
    config_path = directory / "config.json"
    if not config_path.exists():
        return {}
    return json.loads(config_path.read_text(encoding="utf-8"))


def upload_checkpoint_to_hf(
    checkpoint_directory: str | Path,
    repo_id: str,
    private: bool = True,
    commit_message: str = "Upload HIRPA checkpoint",
) -> str:
    """Upload a saved checkpoint directory to HuggingFace Hub using ambient HF auth."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(checkpoint_directory),
        commit_message=commit_message,
    )
    return f"https://huggingface.co/{repo_id}"
