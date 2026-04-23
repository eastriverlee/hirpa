"""Phase 2 D-only sanity: can a simple classifier tell real from fake?

Loads fix3 checkpoint (Phase 1 best). Samples N fake continuations
from a bank of prompts. Pulls N matching-length real excerpts from
the TinyStories prose in the v2 corpus. Trains `SimpleDiscriminator`
for up to 1000 steps and reports train/eval accuracy.

Pass criterion: eval accuracy > 70% within 1000 steps
 → Phase 2 discriminator signal is extractable from Phase 1 features.
Fail: D architecture or Phase 1 representation needs rework before
the full CrossAttentionPairCritic is worth implementing.

Usage:
    pixi run -e train python scripts/d_sanity.py \\
        --checkpoint out/phase1_fractal_fix3/final \\
        --corpus data/mixed/phase1_v2.txt \\
        --sample-count 1000 --steps 1000 --device auto
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.torch_hirpa.checkpoint import load_fractal_checkpoint
from src.torch_hirpa.config import HIRPAConfig
from src.torch_hirpa.discriminator import (
    SimpleDiscriminator, encode_text_through_outer,
)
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


def load_config_and_models(
    checkpoint_path: str, device: torch.device,
) -> tuple[HIRPAConfig, FractalHIRPA, TiedCharacterEmbedding]:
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
    fractal_model.eval()
    embedding.eval()
    return config, fractal_model, embedding


PROMPT_BANK = [
    "Once upon a time there was a little girl named",
    "The cat and the dog went to the",
    "Lily was happy because",
    "Tom and his friend found a",
    "The little boy saw a big",
    "One day a bird flew to",
    "She picked up the shiny",
    "The old man smiled and said",
    "In the forest there lived a",
    "The red ball rolled down the",
]


@torch.no_grad()
def generate_fake_sample(
    fractal_model: FractalHIRPA,
    embedding: TiedCharacterEmbedding,
    prompt_text: str,
    target_length: int,
    chunk_size: int,
    temperature: float,
    top_k: int,
    device: torch.device,
) -> list[int]:
    """Returns target_length token IDs continuing `prompt_text`."""
    prompt_tokens = list(prompt_text.encode("utf-8"))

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
        if len(prompt_tokens[index : index + chunk_size]) == chunk_size
    ]
    for chunk_tokens in prompt_chunks:
        chunk_tensor = torch.tensor(chunk_tokens, dtype=torch.long, device=device)
        v_0 = embedding.table[chunk_tensor].mean(dim=0, keepdim=True)
        outer_slots, u_0_outer, _p_halt, _h = fractal_model.outer(v_0, outer_slots)

    generated: list[int] = list(prompt_tokens)
    while len(generated) < target_length:
        inner_slots = torch.zeros(
            1,
            fractal_model.inner.slot_count,
            fractal_model.inner.slot_dimension,
            device=device, dtype=embedding.table.dtype,
        )
        chunk_output: list[int] = []
        v_0_inner = u_0_outer
        for _ in range(chunk_size):
            inner_slots, u_0_inner, _p_halt, _h = fractal_model.inner(
                v_0_inner, inner_slots
            )
            logits = embedding.decode_logits(u_0_inner).squeeze(0)
            scaled = logits / max(temperature, 1e-6)
            if top_k > 0:
                top_values, top_indices = scaled.topk(top_k, dim=-1)
                probabilities = torch.softmax(top_values, dim=-1)
                pick_in_top = torch.multinomial(probabilities, 1).item()
                token_id = int(top_indices[pick_in_top].item())
            else:
                probabilities = torch.softmax(scaled, dim=-1)
                token_id = int(torch.multinomial(probabilities, 1).item())
            chunk_output.append(token_id)
            v_0_inner = embedding.table[
                torch.tensor([token_id], device=device)
            ]
        generated.extend(chunk_output)

        chunk_tensor = torch.tensor(
            chunk_output[: chunk_size], dtype=torch.long, device=device
        )
        v_0_next_outer = embedding.table[chunk_tensor].mean(dim=0, keepdim=True)
        outer_slots, u_0_outer, _p_halt, _h = fractal_model.outer(
            v_0_next_outer, outer_slots
        )

    return generated[:target_length]


def sample_real_excerpts(
    corpus_path: str,
    excerpt_length: int,
    count: int,
    random_source: random.Random,
) -> list[list[int]]:
    """Pull `count` byte excerpts from prose continuations in the v2 corpus.

    v2 corpus structure: every record is Q/A formatted. Prose lines look
    like `A: <story text>`; dictionary/verifiable lines look like
    `A: {"answer": ...}`. We keep the prose-A payloads (strip the
    `A: ` prefix, skip JSON answers).
    """
    prose_stream: list[int] = []
    needed_bytes = count * excerpt_length * 4
    with open(corpus_path, "rb") as file_handle:
        for raw_line in file_handle:
            if raw_line.startswith(b"#") or raw_line.startswith(b"<schema>"):
                continue
            if raw_line.startswith(b"Q: "):
                continue
            stripped = raw_line.rstrip(b"\n")
            if not stripped:
                continue
            if stripped.startswith(b"A: "):
                payload = stripped[3:]
            else:
                payload = stripped
            if payload.startswith(b"{") or payload.startswith(b"["):
                continue
            if len(payload) < 20:
                continue
            prose_stream.extend(payload)
            prose_stream.append(ord("\n"))
            if len(prose_stream) > needed_bytes:
                break
    available = len(prose_stream) - excerpt_length
    if available <= 0:
        raise RuntimeError(
            f"prose corpus too short: collected {len(prose_stream)} bytes, "
            f"need at least {excerpt_length + 1}"
        )
    excerpts: list[list[int]] = []
    for _ in range(count):
        start = random_source.randint(0, available - 1)
        excerpts.append(prose_stream[start : start + excerpt_length])
    return excerpts


class LabeledTextDataset(Dataset):
    def __init__(self, tokens_by_label: list[tuple[list[int], int]]):
        self.items = tokens_by_label

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        tokens, label = self.items[index]
        return {
            "tokens": torch.tensor(tokens, dtype=torch.long),
            "label": torch.tensor(label, dtype=torch.float32),
        }


def run_d_sanity(
    checkpoint_path: str,
    corpus_path: str,
    sample_count: int,
    excerpt_length: int,
    chunk_size: int,
    batch_size: int,
    steps: int,
    learning_rate: float,
    temperature: float,
    top_k: int,
    device_preference: str,
    seed: int,
) -> dict:
    device = select_device(device_preference)
    print(f"device: {device}")

    torch.manual_seed(seed)
    random_source = random.Random(seed)

    config, fractal_model, embedding = load_config_and_models(
        checkpoint_path, device
    )
    for parameter in list(fractal_model.parameters()) + list(
        embedding.parameters()
    ):
        parameter.requires_grad = False
    print(f"loaded frozen fix3 checkpoint (d={config.slot_dimension})")

    print(f"generating {sample_count} fake samples...")
    fake_tokens: list[list[int]] = []
    for sample_index in range(sample_count):
        prompt = PROMPT_BANK[sample_index % len(PROMPT_BANK)]
        generated = generate_fake_sample(
            fractal_model, embedding, prompt,
            target_length=excerpt_length,
            chunk_size=chunk_size,
            temperature=temperature,
            top_k=top_k,
            device=device,
        )
        fake_tokens.append(generated)
        if (sample_index + 1) % 50 == 0:
            print(f"  generated {sample_index + 1}/{sample_count}")

    print(f"sampling {sample_count} real excerpts...")
    real_tokens = sample_real_excerpts(
        corpus_path,
        excerpt_length=excerpt_length,
        count=sample_count,
        random_source=random_source,
    )

    labeled: list[tuple[list[int], int]] = []
    for sample in real_tokens:
        labeled.append((sample, 1))
    for sample in fake_tokens:
        labeled.append((sample, 0))
    random_source.shuffle(labeled)

    train_count = int(len(labeled) * 0.8)
    train_items = labeled[:train_count]
    eval_items = labeled[train_count:]
    print(f"train: {len(train_items)}  eval: {len(eval_items)}")

    train_loader = DataLoader(
        LabeledTextDataset(train_items),
        batch_size=batch_size, shuffle=True, drop_last=True,
    )
    eval_loader = DataLoader(
        LabeledTextDataset(eval_items),
        batch_size=batch_size, shuffle=False, drop_last=False,
    )

    discriminator = SimpleDiscriminator(
        slot_dimension=config.slot_dimension
    ).to(device)
    optimizer = torch.optim.AdamW(
        discriminator.parameters(), lr=learning_rate, weight_decay=0.01,
    )

    def evaluate_accuracy(loader: DataLoader) -> tuple[float, float]:
        discriminator.eval()
        correct = 0
        total = 0
        loss_accumulator = 0.0
        with torch.no_grad():
            for batch in loader:
                tokens = batch["tokens"].to(device)
                labels = batch["label"].to(device)
                features = encode_text_through_outer(
                    fractal_model, embedding, tokens, chunk_size,
                )
                logits = discriminator(features)
                loss_accumulator += F.binary_cross_entropy_with_logits(
                    logits, labels, reduction="sum",
                ).item()
                predictions = (logits > 0.0).float()
                correct += int((predictions == labels).sum().item())
                total += labels.numel()
        discriminator.train()
        return correct / max(1, total), loss_accumulator / max(1, total)

    step = 0
    loss_window_sum = 0.0
    loss_window_count = 0
    results = {
        "per_step": [],
        "final_train_accuracy": None,
        "final_eval_accuracy": None,
        "passed_70_at_step": None,
    }
    while step < steps:
        for batch in train_loader:
            if step >= steps:
                break
            tokens = batch["tokens"].to(device)
            labels = batch["label"].to(device)
            features = encode_text_through_outer(
                fractal_model, embedding, tokens, chunk_size,
            )
            logits = discriminator(features)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_window_sum += loss.item()
            loss_window_count += 1
            step += 1

            if step % 50 == 0:
                train_accuracy, _ = evaluate_accuracy(train_loader)
                eval_accuracy, eval_loss = evaluate_accuracy(eval_loader)
                mean_training_loss = loss_window_sum / max(1, loss_window_count)
                print(
                    f"step {step}: loss={mean_training_loss:.4f} "
                    f"train_acc={train_accuracy:.3f} "
                    f"eval_acc={eval_accuracy:.3f} "
                    f"eval_loss={eval_loss:.4f}"
                )
                results["per_step"].append({
                    "step": step,
                    "train_accuracy": train_accuracy,
                    "eval_accuracy": eval_accuracy,
                })
                if (
                    results["passed_70_at_step"] is None
                    and eval_accuracy > 0.70
                ):
                    results["passed_70_at_step"] = step
                loss_window_sum = 0.0
                loss_window_count = 0

    train_accuracy, _ = evaluate_accuracy(train_loader)
    eval_accuracy, _ = evaluate_accuracy(eval_loader)
    results["final_train_accuracy"] = train_accuracy
    results["final_eval_accuracy"] = eval_accuracy
    print(
        f"\n=== D-sanity result ===\n"
        f"final train acc: {train_accuracy:.3f}\n"
        f"final eval acc:  {eval_accuracy:.3f}\n"
        f"passed >70 at step: {results['passed_70_at_step']}"
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--sample-count", type=int, default=500)
    parser.add_argument("--excerpt-length", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "mps", "cuda"]
    )
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()

    results = run_d_sanity(
        checkpoint_path=arguments.checkpoint,
        corpus_path=arguments.corpus,
        sample_count=arguments.sample_count,
        excerpt_length=arguments.excerpt_length,
        chunk_size=arguments.chunk_size,
        batch_size=arguments.batch_size,
        steps=arguments.steps,
        learning_rate=arguments.learning_rate,
        temperature=arguments.temperature,
        top_k=arguments.top_k,
        device_preference=arguments.device,
        seed=arguments.seed,
    )
    print(f"\nfull results: {json.dumps(results, indent=2)}")


if __name__ == "__main__":
    main()
