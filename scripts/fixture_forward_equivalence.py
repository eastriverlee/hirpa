"""Forward-pass equivalence fixture: PyTorch vs Mojo must match.

Writes:
    /tmp/hirpa_forward_fixture/checkpoint/   PyTorch safetensors checkpoint
    /tmp/hirpa_forward_fixture/converted/    raw Float32 blobs + manifest.tsv
    /tmp/hirpa_forward_fixture/sample.f32    random input v_0 (1, d)
    /tmp/hirpa_forward_fixture/slots.f32     random initial slots (1, N, d)
    /tmp/hirpa_forward_fixture/u0_expected.f32  PyTorch-computed u_0 (1, d)
    /tmp/hirpa_forward_fixture/meta.json     {d, N, turn_length}

The Mojo side loads weights + sample + slots, runs `HIRPA.forward`,
and compares its `u_0` against `u0_expected.f32` within tolerance.
"""

from __future__ import annotations

import json
import os
import shutil

import numpy as np
import torch

from scripts.convert_safetensors_to_raw import convert
from src.torch_hirpa import BaseHIRPA, HIRPAConfig
from src.torch_hirpa.checkpoint import save_checkpoint
from src.torch_hirpa.embedding import TiedCharacterEmbedding


FIXTURE_ROOT = "/tmp/hirpa_forward_fixture"


def _write_tensor_as_raw_f32(tensor: torch.Tensor, path: str) -> None:
    flattened = tensor.detach().cpu().contiguous().to(torch.float32).flatten()
    with open(path, "wb") as file_handle:
        file_handle.write(flattened.numpy().tobytes())


def build_fixture() -> None:
    if os.path.exists(FIXTURE_ROOT):
        shutil.rmtree(FIXTURE_ROOT)
    os.makedirs(FIXTURE_ROOT, exist_ok=True)

    torch.manual_seed(13)
    slot_dimension = 8
    slot_count = 4
    config = HIRPAConfig(
        slot_dimension=slot_dimension,
        slot_count=slot_count,
        batch_size=1,
        vocab_size=16,
        initialization_scale=0.3,
        reference_turn_length=4.0,
    )
    model = BaseHIRPA(config)
    embedding = TiedCharacterEmbedding(
        vocab_size=config.vocab_size, slot_dimension=config.slot_dimension
    )

    checkpoint_directory = os.path.join(FIXTURE_ROOT, "checkpoint")
    save_checkpoint(checkpoint_directory, model, embedding, config)
    converted_directory = os.path.join(FIXTURE_ROOT, "converted")
    convert(checkpoint_directory, converted_directory)

    sample_v_0 = torch.randn(1, slot_dimension)
    sample_slots = torch.randn(1, slot_count, slot_dimension)

    with torch.no_grad():
        new_slots, u_0, p_halt, _ = model(
            sample_v_0, sample_slots, turn_length=1.0
        )

    _write_tensor_as_raw_f32(sample_v_0, os.path.join(FIXTURE_ROOT, "sample.f32"))
    _write_tensor_as_raw_f32(sample_slots, os.path.join(FIXTURE_ROOT, "slots.f32"))
    _write_tensor_as_raw_f32(u_0, os.path.join(FIXTURE_ROOT, "u0_expected.f32"))

    meta = {
        "slot_dimension": slot_dimension,
        "slot_count": slot_count,
        "reference_turn_length": config.reference_turn_length,
        "turn_length": 1.0,
        "initialization_scale": config.initialization_scale,
    }
    with open(os.path.join(FIXTURE_ROOT, "meta.json"), "w") as file_handle:
        json.dump(meta, file_handle, indent=2)

    print(f"forward fixture built at {FIXTURE_ROOT}")
    print(f"u_0 preview: {u_0.flatten()[:4].tolist()}")


if __name__ == "__main__":
    build_fixture()
