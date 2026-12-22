"""Convert PyTorch safetensors checkpoint → per-tensor raw Float32 files.

The Mojo inference runtime cannot parse safetensors directly (its
`open()` doesn't handle arbitrary bytes). Instead we export each
tensor as a plain little-endian Float32 binary blob and emit a simple
TSV manifest pointing to the files. Mojo reads the manifest, opens
each blob via Python interop, and copies bytes into `FloatStorage`.

Input:
    <checkpoint_dir>/weights.safetensors   (produced by PyTorch trainer)
    <checkpoint_dir>/config.json

Output:
    <output_dir>/manifest.tsv
    <output_dir>/<dotted__name>.f32        one per tensor
    <output_dir>/config.json               (copied verbatim)

Manifest columns (tab-separated):
    tensor_name  dtype  shape_comma_separated  filename

Example manifest row:
    model.w_in_per_slot\\tf32\\t4,16,16\\tmodel__w_in_per_slot.f32
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file


def tensor_filename(tensor_name: str) -> str:
    return tensor_name.replace(".", "__") + ".f32"


TRANSPOSE_LAST_TWO_SUFFIXES = (
    ".w_in_per_slot",
    ".w_out_per_slot",
    ".w_pred_per_slot",
)


def write_tensor_to_raw_float32(tensor: torch.Tensor, output_path: str) -> None:
    flattened = tensor.detach().cpu().contiguous().to(torch.float32).flatten()
    binary_payload = flattened.numpy().tobytes()
    with open(output_path, "wb") as file_handle:
        file_handle.write(binary_payload)


def convert(checkpoint_directory: str, output_directory: str) -> None:
    os.makedirs(output_directory, exist_ok=True)
    weights_path = Path(checkpoint_directory) / "weights.safetensors"
    config_path = Path(checkpoint_directory) / "config.json"

    if not weights_path.exists():
        raise FileNotFoundError(str(weights_path))

    tensors = load_file(str(weights_path))
    manifest_rows: list[tuple[str, str, list[int], str]] = []

    for tensor_name, tensor in tensors.items():
        if tensor.ndim >= 2 and tensor_name.endswith(TRANSPOSE_LAST_TWO_SUFFIXES):
            tensor = tensor.transpose(-1, -2)
        shape = list(tensor.shape)
        filename = tensor_filename(tensor_name)
        raw_output_path = os.path.join(output_directory, filename)
        write_tensor_to_raw_float32(tensor, raw_output_path)
        manifest_rows.append((tensor_name, "f32", shape, filename))

    manifest_path = os.path.join(output_directory, "manifest.tsv")
    with open(manifest_path, "w", encoding="utf-8") as file_handle:
        file_handle.write("# Mojo weight loader manifest — tensor_name\tdtype\tshape\tfilename\n")
        for tensor_name, dtype, shape, filename in manifest_rows:
            shape_text = ",".join(str(dimension) for dimension in shape)
            file_handle.write(f"{tensor_name}\t{dtype}\t{shape_text}\t{filename}\n")

    if config_path.exists():
        shutil.copyfile(config_path, os.path.join(output_directory, "config.json"))

    print(
        f"converted {len(manifest_rows)} tensors from {checkpoint_directory} "
        f"to {output_directory}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    arguments = parser.parse_args()
    convert(arguments.checkpoint_dir, arguments.output_dir)


if __name__ == "__main__":
    main()
