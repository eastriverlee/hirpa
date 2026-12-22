"""Run text generation from a fractal HIRPA checkpoint.

Loads a checkpoint saved by `scripts/train_phase1_fractal.py`,
feeds the prompt through the outer HIRPA chunk-by-chunk, and
generates text one chunk at a time via the inner HIRPA (K sequential
per-char forwards, teacher-forced on own previous char).

Usage:
    pixi run -e train python scripts/infer_fractal.py \\
        --checkpoint out/phase1_fractal/final \\
        --prompt "Once upon a time" \\
        --max-chunks 20 --chunk-size 8 \\
        --temperature 0.8 --device auto
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from src.torch_hirpa.checkpoint import load_fractal_checkpoint
from src.torch_hirpa.config import HIRPAConfig
from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.fractal import FractalHIRPA


def select_device(device_preference: str) -> torch.device:
    if device_preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_preference)


def read_shared_flag(checkpoint_directory: str) -> bool:
    config_path = os.path.join(checkpoint_directory, "config.json")
    with open(config_path) as file_handle:
        raw = json.load(file_handle)
    return bool(raw.get("_fractal_shared", True))


def tokenize(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def detokenize(token_ids: list[int]) -> str:
    return bytes(min(255, max(0, token_id)) for token_id in token_ids).decode(
        "utf-8", errors="replace"
    )


def sample_from_logits(
    logits: torch.Tensor, temperature: float, top_k: int | None
) -> int:
    if temperature <= 0.0:
        return int(logits.argmax(dim=-1).item())
    scaled = logits / temperature
    if top_k is not None and top_k > 0:
        top_values, top_indices = scaled.topk(top_k, dim=-1)
        probabilities = torch.softmax(top_values, dim=-1)
        choice_in_top = torch.multinomial(probabilities, num_samples=1).item()
        return int(top_indices[choice_in_top].item())
    probabilities = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probabilities, num_samples=1).item())


@torch.no_grad()
def feed_prompt(
    fractal_model: FractalHIRPA,
    embedding: TiedCharacterEmbedding,
    prompt_tokens: list[int],
    chunk_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the outer model over the prompt, chunk by chunk.

    Returns the final outer slot state and the last u_0_outer (seed
    for the first generated chunk's inner decode).
    """
    outer_slots = torch.zeros(
        1, fractal_model.slot_count, fractal_model.slot_dimension,
        device=device, dtype=embedding.table.dtype,
    )
    u_0_outer = torch.zeros(
        1, fractal_model.slot_dimension,
        device=device, dtype=embedding.table.dtype,
    )

    prompt_chunks = [
        prompt_tokens[index : index + chunk_size]
        for index in range(0, len(prompt_tokens), chunk_size)
        if prompt_tokens[index : index + chunk_size]
    ]
    for chunk_tokens in prompt_chunks:
        chunk_tensor = torch.tensor(chunk_tokens, dtype=torch.long, device=device)
        v_0 = embedding.table[chunk_tensor].mean(dim=0, keepdim=True)
        outer_slots, u_0_outer, _p_halt, _h = fractal_model.outer(v_0, outer_slots)
    return outer_slots, u_0_outer


@torch.no_grad()
def generate_one_chunk(
    fractal_model: FractalHIRPA,
    embedding: TiedCharacterEmbedding,
    u_0_outer: torch.Tensor,
    chunk_size: int,
    temperature: float,
    top_k: int | None,
) -> list[int]:
    inner_slots = torch.zeros(
        1, fractal_model.inner.slot_count, fractal_model.inner.slot_dimension,
        device=u_0_outer.device, dtype=embedding.table.dtype,
    )
    generated_tokens: list[int] = []
    v_0_inner = u_0_outer
    for _position in range(chunk_size):
        inner_slots, u_0_inner, _p_halt, _h = fractal_model.inner(
            v_0_inner, inner_slots
        )
        logits = embedding.decode_logits(u_0_inner).squeeze(0)
        token_id = sample_from_logits(logits, temperature, top_k)
        generated_tokens.append(token_id)
        v_0_inner = embedding.table[torch.tensor([token_id], device=u_0_outer.device)]
    return generated_tokens


@torch.no_grad()
def generate_text(
    fractal_model: FractalHIRPA,
    embedding: TiedCharacterEmbedding,
    prompt: str,
    max_chunks: int,
    chunk_size: int,
    temperature: float,
    top_k: int | None,
    device: torch.device,
) -> str:
    fractal_model.eval()
    embedding.eval()

    prompt_tokens = tokenize(prompt)
    outer_slots, u_0_outer = feed_prompt(
        fractal_model, embedding, prompt_tokens, chunk_size, device
    )

    generated_tokens: list[int] = []
    for _chunk_index in range(max_chunks):
        chunk_tokens = generate_one_chunk(
            fractal_model, embedding,
            u_0_outer, chunk_size, temperature, top_k,
        )
        generated_tokens.extend(chunk_tokens)

        chunk_tensor = torch.tensor(chunk_tokens, dtype=torch.long, device=device)
        v_0_outer = embedding.table[chunk_tensor].mean(dim=0, keepdim=True)
        outer_slots, u_0_outer, _p_halt, _h = fractal_model.outer(
            v_0_outer, outer_slots
        )

    return prompt + detokenize(generated_tokens)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-chunks", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "mps", "cuda"]
    )
    arguments = parser.parse_args()

    device = select_device(arguments.device)
    shared = read_shared_flag(arguments.checkpoint)

    with open(os.path.join(arguments.checkpoint, "config.json")) as file_handle:
        raw = json.load(file_handle)
    raw.pop("_fractal_shared", None)
    config = HIRPAConfig(**raw)

    fractal_model = FractalHIRPA(config, shared=shared).to(device)
    embedding = TiedCharacterEmbedding(
        vocab_size=config.vocab_size,
        slot_dimension=config.slot_dimension,
        initialization_scale=config.initialization_scale,
    ).to(device)

    load_fractal_checkpoint(arguments.checkpoint, fractal_model, embedding)

    output = generate_text(
        fractal_model, embedding,
        arguments.prompt,
        max_chunks=arguments.max_chunks,
        chunk_size=arguments.chunk_size,
        temperature=arguments.temperature,
        top_k=arguments.top_k if arguments.top_k > 0 else None,
        device=device,
    )
    print(output)


if __name__ == "__main__":
    main()
