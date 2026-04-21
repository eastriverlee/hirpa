"""Creates a known-values PyTorch checkpoint + converted raw dir for Mojo tests.

Writes:
    /tmp/hirpa_weight_fixture/checkpoint/weights.safetensors
    /tmp/hirpa_weight_fixture/checkpoint/config.json
    /tmp/hirpa_weight_fixture/converted/manifest.tsv
    /tmp/hirpa_weight_fixture/converted/*.f32
"""

from __future__ import annotations

import os
import shutil

import torch

from scripts.convert_safetensors_to_raw import convert
from src.torch_hirpa import BaseHIRPA, HIRPAConfig
from src.torch_hirpa.checkpoint import save_checkpoint
from src.torch_hirpa.embedding import TiedCharacterEmbedding


FIXTURE_ROOT = "/tmp/hirpa_weight_fixture"


def build_fixture() -> None:
    checkpoint_directory = os.path.join(FIXTURE_ROOT, "checkpoint")
    converted_directory = os.path.join(FIXTURE_ROOT, "converted")
    if os.path.exists(FIXTURE_ROOT):
        shutil.rmtree(FIXTURE_ROOT)

    torch.manual_seed(42)
    config = HIRPAConfig(
        slot_dimension=4,
        slot_count=3,
        batch_size=1,
        vocab_size=8,
        initialization_scale=0.1,
    )
    model = BaseHIRPA(config)
    embedding = TiedCharacterEmbedding(
        vocab_size=config.vocab_size,
        slot_dimension=config.slot_dimension,
    )
    with torch.no_grad():
        model.w_v.fill_(0.5)  # every entry 0.5 → sanity constant
        embedding.table.fill_(0.0)
        embedding.table[0, 0] = 3.14
        embedding.table[1, 1] = 2.71

    save_checkpoint(checkpoint_directory, model, embedding, config)
    convert(checkpoint_directory, converted_directory)


if __name__ == "__main__":
    build_fixture()
