"""Pre-step forward instrumentation — finds the first NaN intermediate.

For every batch, FIRST runs an instrumented forward of outer.forward
on chunk 0 (no grad, no optimizer.step). If that forward produces a
non-finite intermediate, we've caught the bug on the first batch
where it triggers, with pre-NaN params intact.

Only then does it run the real training step (which may then commit
NaN to params).
"""

from __future__ import annotations

import argparse
import json
import math
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.torch_hirpa.config import HIRPAConfig
from src.torch_hirpa.checkpoint import load_fractal_checkpoint
from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.fractal import FractalHIRPA
from src.torch_hirpa.model import BaseHIRPA, cumulative_softplus
from src.torch_hirpa.sequence_dataset import (
    ChunkedSlidingWindowDataset,
    collate_chunk_sequences,
)
from src.torch_hirpa.training_step import (
    fractal_chunk_training_step, build_optimizer,
)


def select_device(device_preference: str) -> torch.device:
    if device_preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_preference)


def bad(name: str, tensor: torch.Tensor) -> bool:
    is_nan = bool(torch.isnan(tensor).any().item())
    is_inf = bool(torch.isinf(tensor).any().item())
    if is_nan or is_inf:
        finite = tensor[torch.isfinite(tensor)]
        max_finite = (
            finite.abs().max().item() if finite.numel() > 0 else float("nan")
        )
        print(
            f"  !! {name}: shape={tuple(tensor.shape)} "
            f"nan={is_nan} inf={is_inf} finite_abs_max={max_finite:.3g}"
        )
        return True
    return False


@torch.no_grad()
def instrument_outer_forward(
    outer: BaseHIRPA,
    v_0: torch.Tensor,
    slots: torch.Tensor,
) -> bool:
    """Return True iff any intermediate is non-finite."""
    if bad("v_0 (input)", v_0): return True
    if bad("slots (input)", slots): return True

    v_0_normed = outer._rmsnorm(v_0, outer.ln_input)
    if bad("v_0_normed", v_0_normed):
        bad("  ln_input param", outer.ln_input)
        return True

    slots_normed = outer._rmsnorm(slots, outer.ln_slot)
    if bad("slots_normed", slots_normed):
        bad("  ln_slot param", outer.ln_slot)
        return True

    mlp_inputs = outer._default_path_inputs(v_0_normed, slots_normed)
    if bad("mlp_inputs", mlp_inputs): return True

    hidden_pre = torch.einsum(
        "nhj,bnj->bnh", outer.w_in_per_slot, mlp_inputs,
    )
    if bad("hidden_pre", hidden_pre):
        bad("  w_in_per_slot", outer.w_in_per_slot)
        return True

    hidden = F.silu(hidden_pre)
    if bad("hidden (silu)", hidden): return True

    candidates = torch.einsum("ndh,bnh->bnd", outer.w_out_per_slot, hidden)
    if bad("candidates", candidates):
        bad("  w_out_per_slot", outer.w_out_per_slot)
        return True

    gate_scores = torch.einsum("nh,bnh->bn", outer.w_gate_per_slot, hidden)
    if bad("gate_scores", gate_scores): return True

    gate_bias = cumulative_softplus(outer.gate_bias_raw)
    if bad("gate_bias (cum_softplus)", gate_bias): return True

    modulation = torch.ones(
        slots.shape[0], outer.slot_count,
        device=slots.device, dtype=slots.dtype,
    )
    raw_gate = torch.sigmoid(gate_scores - gate_bias) * modulation
    length_factor = 1.0 / outer.reference_turn_length
    gate = 1.0 - torch.pow(1.0 - raw_gate, length_factor)
    if bad("gate", gate): return True

    gate_expanded = gate.unsqueeze(-1)
    new_slots = gate_expanded * candidates + (1.0 - gate_expanded) * slots
    if bad("new_slots", new_slots): return True

    new_slots_normed = outer._rmsnorm(new_slots, outer.ln_slot)
    if bad("new_slots_normed", new_slots_normed): return True

    read_bias = cumulative_softplus(outer.read_bias_raw)
    if bad("read_bias (cum_softplus)", read_bias): return True

    query = v_0_normed @ outer.w_q
    keys = new_slots_normed @ outer.w_k
    if bad("query", query) or bad("keys", keys): return True

    attn_logits_raw = torch.einsum("bd,bnd->bn", query, keys)
    attn_logits = attn_logits_raw / math.sqrt(outer.slot_dimension) + read_bias
    if bad("attn_logits (pre-cap)", attn_logits): return True

    cap = outer.config.attention_soft_cap
    if cap > 0.0:
        attn_logits = cap * torch.tanh(attn_logits / cap)
    if bad("attn_logits (post-cap)", attn_logits): return True

    attention_weights = F.softmax(attn_logits, dim=-1)
    if bad("attention_weights", attention_weights): return True

    values = new_slots_normed @ outer.w_v
    if bad("values (w_v)", values): return True

    u_0_raw = torch.einsum("bn,bnd->bd", attention_weights, values)
    if bad("u_0_raw", u_0_raw): return True

    u_0 = outer._rmsnorm(u_0_raw, outer.ln_output)
    if bad("u_0 (ln_output)", u_0): return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--chunks-per-window", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "mps", "cuda"]
    )
    arguments = parser.parse_args()

    device = select_device(arguments.device)
    print(f"device: {device}")

    with open(os.path.join(arguments.checkpoint, "config.json")) as handle:
        raw = json.load(handle)
    shared_flag = bool(raw.pop("_fractal_shared", True))
    config = HIRPAConfig(**raw)

    fractal_model = FractalHIRPA(config, shared=shared_flag).to(device)
    embedding = TiedCharacterEmbedding(
        vocab_size=config.vocab_size,
        slot_dimension=config.slot_dimension,
        initialization_scale=config.initialization_scale,
    ).to(device)
    load_fractal_checkpoint(
        arguments.checkpoint, fractal_model, embedding,
    )
    print(f"loaded {arguments.checkpoint}")

    optimizer = build_optimizer(
        fractal_model, embedding,
        learning_rate=arguments.learning_rate, weight_decay=0.1,
    )

    dataset = ChunkedSlidingWindowDataset(
        arguments.corpus,
        chunks_per_window=arguments.chunks_per_window,
        chunk_size=arguments.chunk_size,
    )
    loader = DataLoader(
        dataset, batch_size=arguments.batch_size, shuffle=True,
        collate_fn=collate_chunk_sequences, drop_last=True,
    )

    for batch_index, batch in enumerate(loader):
        if batch_index >= arguments.max_batches:
            break
        input_chunks = batch["input_chunks"].to(device)
        target_chunks = batch["target_chunks"].to(device)

        batch_size = input_chunks.shape[0]
        initial_slots = torch.zeros(
            batch_size,
            fractal_model.slot_count, fractal_model.slot_dimension,
            device=device, dtype=embedding.table.dtype,
        )
        first_chunk_embeddings = embedding.table[input_chunks[:, 0, :]]
        v_0_first = first_chunk_embeddings.mean(dim=1)

        if instrument_outer_forward(fractal_model.outer, v_0_first, initial_slots):
            print(f"\n*** NaN detected at batch {batch_index} (chunk 0) ***")
            return

        result = fractal_chunk_training_step(
            fractal_model, embedding,
            input_chunks, target_chunks,
            optimizer, gradient_clip_global=0.5,
        )
        if math.isnan(result.loss_value) or math.isinf(result.loss_value):
            print(
                f"\n*** loss=NaN at batch {batch_index} but chunk 0 forward "
                "was clean — issue is later (inner decode, CE, or backward) ***"
            )
            return
        if batch_index % 10 == 0:
            print(f"batch {batch_index}: loss={result.loss_value:.4f}")

    print("no NaN in run")


if __name__ == "__main__":
    main()
