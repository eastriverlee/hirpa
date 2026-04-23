"""NaN-first-appearance diagnostic for a trained fractal checkpoint.

Loads a checkpoint, registers forward+backward hooks on every nn.Module
submodule, iterates training batches until a NaN/Inf appears, reports
the earliest offending tensor. Runs in-process so it has direct access
to the same tensors that would be used in real training.

Usage (local or via Modal wrapper):
    pixi run -e train python scripts/diagnose_nan.py \\
        --checkpoint out/phase1_fractal/last_good \\
        --corpus data/mixed/phase1_v2.txt \\
        --chunks-per-window 8 --chunk-size 8 --batch-size 4 \\
        --max-batches 200 --device auto
"""

from __future__ import annotations

import argparse
import json
import math
import os

import torch
from torch.utils.data import DataLoader

from src.torch_hirpa.config import HIRPAConfig
from src.torch_hirpa.checkpoint import load_fractal_checkpoint
from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.fractal import FractalHIRPA
from src.torch_hirpa.sequence_dataset import (
    ChunkedSlidingWindowDataset,
    collate_chunk_sequences,
)
from src.torch_hirpa.training_step import fractal_chunk_training_step, build_optimizer


def select_device(device_preference: str) -> torch.device:
    if device_preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_preference)


def tensor_status(tensor: torch.Tensor) -> tuple[bool, bool, float, float]:
    nan_present = bool(torch.isnan(tensor).any().item())
    inf_present = bool(torch.isinf(tensor).any().item())
    if nan_present or inf_present:
        finite_mask = torch.isfinite(tensor)
        finite_values = tensor[finite_mask]
        if finite_values.numel() == 0:
            return nan_present, inf_present, float("nan"), float("nan")
        return (
            nan_present, inf_present,
            float(finite_values.abs().max().item()),
            float(finite_values.abs().mean().item()),
        )
    return (
        nan_present, inf_present,
        float(tensor.abs().max().item()),
        float(tensor.abs().mean().item()),
    )


def make_forward_hook(name: str, findings: list[str]):
    def hook(module, inputs, output):
        outputs = output if isinstance(output, (tuple, list)) else (output,)
        for output_index, out in enumerate(outputs):
            if not isinstance(out, torch.Tensor):
                continue
            nan_present, inf_present, abs_max, abs_mean = tensor_status(out)
            if nan_present or inf_present:
                findings.append(
                    f"FWD {name}[{output_index}] "
                    f"shape={tuple(out.shape)} "
                    f"nan={nan_present} inf={inf_present} "
                    f"abs_max={abs_max:.3g} abs_mean={abs_mean:.3g}"
                )
    return hook


def make_backward_hook(name: str, findings: list[str]):
    def hook(module, grad_input, grad_output):
        for grad_index, grad in enumerate(grad_output or ()):
            if not isinstance(grad, torch.Tensor):
                continue
            nan_present, inf_present, abs_max, abs_mean = tensor_status(grad)
            if nan_present or inf_present:
                findings.append(
                    f"BWD {name} grad_out[{grad_index}] "
                    f"shape={tuple(grad.shape)} "
                    f"nan={nan_present} inf={inf_present} "
                    f"abs_max={abs_max:.3g} abs_mean={abs_mean:.3g}"
                )
    return hook


def register_hooks(fractal_model, embedding, findings: list[str]) -> list:
    handles: list = []
    modules: list[tuple[str, torch.nn.Module]] = []
    for module_name, module in fractal_model.outer.named_modules():
        if module_name == "":
            continue
        modules.append((f"outer.{module_name}", module))
    if not fractal_model.shared:
        for module_name, module in fractal_model.inner.named_modules():
            if module_name == "":
                continue
            modules.append((f"inner.{module_name}", module))
    for module_name, module in embedding.named_modules():
        if module_name == "":
            continue
        modules.append((f"embedding.{module_name}", module))
    for module_name, module in modules:
        handles.append(module.register_forward_hook(
            make_forward_hook(module_name, findings)
        ))
        handles.append(module.register_full_backward_hook(
            make_backward_hook(module_name, findings)
        ))
    return handles


def diagnose_nan(
    checkpoint_path: str,
    corpus_path: str,
    chunks_per_window: int,
    chunk_size: int,
    batch_size: int,
    max_batches: int,
    device_preference: str,
    learning_rate: float,
) -> None:
    device = select_device(device_preference)
    print(f"device: {device}")

    with open(os.path.join(checkpoint_path, "config.json")) as handle:
        raw = json.load(handle)
    shared_flag = bool(raw.pop("_fractal_shared", True))
    config = HIRPAConfig(**raw)

    fractal_model = FractalHIRPA(config, shared=shared_flag).to(device)
    embedding = TiedCharacterEmbedding(
        vocab_size=config.vocab_size,
        slot_dimension=config.slot_dimension,
        initialization_scale=config.initialization_scale,
    ).to(device)
    load_fractal_checkpoint(checkpoint_path, fractal_model, embedding)
    print(f"loaded checkpoint from {checkpoint_path}")

    for parameter_name, parameter in (
        list(fractal_model.named_parameters())
        + [(f"embedding.{n}", p) for n, p in embedding.named_parameters()]
    ):
        nan_present = bool(torch.isnan(parameter).any().item())
        inf_present = bool(torch.isinf(parameter).any().item())
        if nan_present or inf_present:
            print(f"!! LOADED PARAM has non-finite: {parameter_name}")
            return

    optimizer = build_optimizer(
        fractal_model, embedding,
        learning_rate=learning_rate, weight_decay=0.1,
    )

    dataset = ChunkedSlidingWindowDataset(
        corpus_path,
        chunks_per_window=chunks_per_window,
        chunk_size=chunk_size,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_chunk_sequences, drop_last=True,
    )
    print(f"dataset windows: {len(dataset)}")

    findings: list[str] = []
    handles = register_hooks(fractal_model, embedding, findings)

    batch_counter = 0
    for batch in loader:
        if batch_counter >= max_batches:
            break
        batch_counter += 1
        findings.clear()
        input_chunks = batch["input_chunks"].to(device)
        target_chunks = batch["target_chunks"].to(device)
        result = fractal_chunk_training_step(
            fractal_model, embedding,
            input_chunks, target_chunks,
            optimizer,
            gradient_clip_global=0.5,
        )
        if math.isnan(result.loss_value) or math.isinf(result.loss_value):
            print(
                f"\n=== NaN/Inf at batch {batch_counter} "
                f"(loss={result.loss_value}) ==="
            )
            if not findings:
                print("(no hooks fired — loss went non-finite but all outputs were finite??)")
            for finding in findings[:40]:
                print(finding)
            for parameter_name, parameter in (
                list(fractal_model.named_parameters())
                + [(f"embedding.{n}", p) for n, p in embedding.named_parameters()]
            ):
                nan_present = bool(torch.isnan(parameter).any().item())
                inf_present = bool(torch.isinf(parameter).any().item())
                if nan_present or inf_present:
                    print(f"PARAM now non-finite: {parameter_name}")
                if parameter.grad is not None:
                    grad_nan = bool(torch.isnan(parameter.grad).any().item())
                    grad_inf = bool(torch.isinf(parameter.grad).any().item())
                    if grad_nan or grad_inf:
                        print(
                            f"GRAD non-finite on: {parameter_name} "
                            f"(nan={grad_nan} inf={grad_inf})"
                        )
            for handle in handles:
                handle.remove()
            return
        if batch_counter % 20 == 0:
            print(
                f"batch {batch_counter}: loss={result.loss_value:.4f} "
                f"grad={result.gradient_norm_pre_clip:.3g} ok"
            )

    for handle in handles:
        handle.remove()
    print(
        f"\nno NaN in {batch_counter} batches — "
        "state is stable, rerun with different seed or more batches"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--chunks-per-window", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "mps", "cuda"]
    )
    arguments = parser.parse_args()

    diagnose_nan(
        checkpoint_path=arguments.checkpoint,
        corpus_path=arguments.corpus,
        chunks_per_window=arguments.chunks_per_window,
        chunk_size=arguments.chunk_size,
        batch_size=arguments.batch_size,
        max_batches=arguments.max_batches,
        device_preference=arguments.device,
        learning_rate=arguments.learning_rate,
    )


if __name__ == "__main__":
    main()
