"""Unit tests for safetensors checkpoint round-trip and model card export."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.torch_hirpa.cognitive_core import (
    ProtectedByteSubwordTokenizer,
    SurprisalNativeHIRPA,
    load_cognitive_checkpoint,
    local_probe_config,
    save_cognitive_checkpoint,
)


def test_checkpoint_round_trip_exact_parity(tmp_path: Path) -> None:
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
    for use_bits in (False, True):
        torch.manual_seed(23)
        source = SurprisalNativeHIRPA(cfg, byte_dimension=32, use_bit_features=use_bits)
        source.eval()
        target_dir = tmp_path / f"sn_bits_{int(use_bits)}"
        save_cognitive_checkpoint(
            source,
            target_dir,
            metadata={"arm": f"sn_bits_{int(use_bits)}", "seed": 23},
        )
        assert (target_dir / "model.safetensors").exists()
        assert (target_dir / "config.json").exists()
        assert (target_dir / "README.md").exists()

        reloaded = SurprisalNativeHIRPA(cfg, byte_dimension=32, use_bit_features=use_bits)
        meta = load_cognitive_checkpoint(reloaded, target_dir)
        reloaded.eval()
        assert meta["arm"] == f"sn_bits_{int(use_bits)}"
        assert meta["parameter_count"] == source.parameter_count()
        assert json.loads((target_dir / "config.json").read_text(encoding="utf-8"))["seed"] == 23

        tokens = torch.randint(0, tokenizer.vocab_size, (2, 16))
        with torch.no_grad():
            diff = (source(tokens) - reloaded(tokens)).abs().max().item()
        assert diff < 1e-6
