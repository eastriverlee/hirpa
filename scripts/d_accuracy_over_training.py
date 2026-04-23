"""Track D accuracy as G continues MLE training — Phase 2 first probe.

Runs the standard Phase 1 training loop from a warm-start fix3, but
periodically re-evaluates the Phase-2 discriminator (SimpleDiscriminator
trained against fix3 samples during d-sanity) against the *current*
generator's samples.

Hypothesis: if the HIRPA model keeps getting better with MLE alone, D's
accuracy distinguishing real TinyStories from current-G samples should
drop over time (current G produces text that's more real-like than
fix3 did). If D accuracy stays flat, MLE has plateaued and we need a
real adversarial signal.

Usage:
    pixi run -e train python scripts/d_accuracy_over_training.py \\
        --resume-from out/phase1_fractal_fix3/final \\
        --corpus data/mixed/phase1_v2.txt \\
        --max-steps 10000 --check-every 1000 --checkpoint-dir out/phase2_probe
"""

from __future__ import annotations

import argparse
import json
import math
import os

import torch
from torch.utils.data import DataLoader, Subset

from src.torch_hirpa.checkpoint import (
    load_fractal_checkpoint,
    load_training_state,
    save_fractal_checkpoint,
    save_training_state,
)
from src.torch_hirpa.config import HIRPAConfig
from src.torch_hirpa.discriminator import (
    SimpleDiscriminator, encode_text_through_outer,
)
from src.torch_hirpa.embedding import TiedCharacterEmbedding
from src.torch_hirpa.fractal import FractalHIRPA
from src.torch_hirpa.sequence_dataset import (
    ChunkedSlidingWindowDataset, collate_chunk_sequences,
)
from src.torch_hirpa.training_step import (
    build_optimizer, cosine_with_warmup_factor,
    fractal_chunk_training_step,
)


def select_device(device_preference: str) -> torch.device:
    if device_preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_preference)


@torch.no_grad()
def measure_discriminator_accuracy(
    fractal_model: FractalHIRPA,
    embedding: TiedCharacterEmbedding,
    discriminator: SimpleDiscriminator,
    real_text_tokens: list[list[int]],
    fake_text_tokens: list[list[int]],
    chunk_size: int,
    device: torch.device,
) -> float:
    """Binary classification accuracy over a balanced real/fake mix."""
    discriminator.eval()
    fractal_model.eval()
    embedding.eval()
    all_tokens = real_text_tokens + fake_text_tokens
    labels = [1] * len(real_text_tokens) + [0] * len(fake_text_tokens)

    correct = 0
    for tokens, label in zip(all_tokens, labels):
        token_tensor = torch.tensor(
            [tokens], dtype=torch.long, device=device,
        )
        features = encode_text_through_outer(
            fractal_model, embedding, token_tensor, chunk_size,
        )
        logit = discriminator(features).item()
        prediction = 1 if logit > 0 else 0
        if prediction == label:
            correct += 1

    fractal_model.train()
    embedding.train()
    return correct / max(1, len(all_tokens))


@torch.no_grad()
def sample_fakes_from_model(
    fractal_model: FractalHIRPA,
    embedding: TiedCharacterEmbedding,
    prompt_list: list[str],
    length: int,
    chunk_size: int,
    temperature: float,
    top_k: int,
    device: torch.device,
) -> list[list[int]]:
    """Autoregressively sample `length` bytes after each prompt."""
    fractal_model.eval()
    embedding.eval()
    generated_samples: list[list[int]] = []

    for prompt_text in prompt_list:
        prompt_bytes = list(prompt_text.encode("utf-8"))

        outer_slots = torch.zeros(
            1,
            fractal_model.slot_count,
            fractal_model.slot_dimension,
            device=device, dtype=embedding.table.dtype,
        )
        u_0_outer = torch.zeros(
            1, fractal_model.slot_dimension,
            device=device, dtype=embedding.table.dtype,
        )

        prompt_chunks = [
            prompt_bytes[index : index + chunk_size]
            for index in range(0, len(prompt_bytes), chunk_size)
            if len(prompt_bytes[index : index + chunk_size]) == chunk_size
        ]
        for chunk_tokens in prompt_chunks:
            chunk_tensor = torch.tensor(
                chunk_tokens, dtype=torch.long, device=device,
            )
            v_0 = embedding.table[chunk_tensor].mean(dim=0, keepdim=True)
            outer_slots, u_0_outer, _, _ = fractal_model.outer(
                v_0, outer_slots
            )

        generated = list(prompt_bytes)
        while len(generated) < length:
            inner_slots = torch.zeros(
                1,
                fractal_model.inner.slot_count,
                fractal_model.inner.slot_dimension,
                device=device, dtype=embedding.table.dtype,
            )
            chunk_output: list[int] = []
            v_0_inner = u_0_outer
            for _ in range(chunk_size):
                inner_slots, u_0_inner, _, _ = fractal_model.inner(
                    v_0_inner, inner_slots,
                )
                logits = embedding.decode_logits(u_0_inner).squeeze(0)
                scaled = logits / max(temperature, 1e-6)
                top_values, top_indices = scaled.topk(top_k, dim=-1)
                probabilities = torch.softmax(top_values, dim=-1)
                pick_in_top = torch.multinomial(probabilities, 1).item()
                token_id = int(top_indices[pick_in_top].item())
                chunk_output.append(token_id)
                v_0_inner = embedding.table[
                    torch.tensor([token_id], device=device)
                ]
            generated.extend(chunk_output)

            chunk_tensor = torch.tensor(
                chunk_output[:chunk_size], dtype=torch.long, device=device,
            )
            v_0_next_outer = embedding.table[chunk_tensor].mean(
                dim=0, keepdim=True,
            )
            outer_slots, u_0_outer, _, _ = fractal_model.outer(
                v_0_next_outer, outer_slots,
            )

        generated_samples.append(generated[:length])

    fractal_model.train()
    embedding.train()
    return generated_samples


def load_real_samples(
    corpus_path: str, count: int, length: int,
) -> list[list[int]]:
    import random as _random
    stream: list[int] = []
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
            stream.extend(payload)
            stream.append(ord("\n"))
            if len(stream) > count * length * 4:
                break
    usable = len(stream) - length
    random_source = _random.Random(123)
    return [
        stream[random_source.randint(0, usable - 1) : ][:length]
        for _ in range(count)
    ]


PROMPT_BANK = [
    "Once upon a time there was a little girl named",
    "The cat and the dog went to the",
    "Lily was happy because",
    "Tom and his friend found a",
    "The little boy saw a big",
    "One day a bird flew to",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-from", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--check-every", type=int, default=1000)
    parser.add_argument("--probe-sample-count", type=int, default=60)
    parser.add_argument("--probe-sample-length", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--chunks-per-window", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "mps", "cuda"]
    )
    arguments = parser.parse_args()

    device = select_device(arguments.device)

    with open(os.path.join(arguments.resume_from, "config.json")) as handle:
        raw = json.load(handle)
    shared_flag = bool(raw.pop("_fractal_shared", True))
    config = HIRPAConfig(**raw)

    fractal_model = FractalHIRPA(config, shared=shared_flag).to(device)
    embedding = TiedCharacterEmbedding(
        vocab_size=config.vocab_size,
        slot_dimension=config.slot_dimension,
        initialization_scale=config.initialization_scale,
    ).to(device)
    load_fractal_checkpoint(arguments.resume_from, fractal_model, embedding)
    print(f"loaded {arguments.resume_from}")

    optimizer = build_optimizer(
        fractal_model, embedding,
        learning_rate=arguments.learning_rate, weight_decay=0.1,
    )

    def lr_lambda(step: int) -> float:
        return cosine_with_warmup_factor(
            step, arguments.warmup_steps, arguments.max_steps,
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    discriminator = SimpleDiscriminator(
        slot_dimension=config.slot_dimension,
    ).to(device)
    # Train the probe D from scratch on fix3 samples vs real — same
    # setup as d-sanity but we skip loading a pre-trained D (the D-sanity
    # script didn't persist one). Phase 2 probe trains its own D at
    # start, then holds it fixed while G keeps training.
    print("bootstrapping probe discriminator (~1 min)...")
    probe_real = load_real_samples(
        arguments.corpus,
        count=arguments.probe_sample_count,
        length=arguments.probe_sample_length,
    )
    probe_fake = sample_fakes_from_model(
        fractal_model, embedding,
        prompt_list=[
            PROMPT_BANK[index % len(PROMPT_BANK)]
            for index in range(arguments.probe_sample_count)
        ],
        length=arguments.probe_sample_length,
        chunk_size=arguments.chunk_size,
        temperature=0.7, top_k=30, device=device,
    )
    # Train D briefly to ~80% on the starting distribution.
    d_optimizer = torch.optim.AdamW(
        discriminator.parameters(), lr=1e-3, weight_decay=0.01,
    )
    for _ in range(300):
        batch_real = probe_real[:arguments.batch_size]
        batch_fake = probe_fake[:arguments.batch_size]
        batch_tokens = torch.tensor(
            batch_real + batch_fake, dtype=torch.long, device=device,
        )
        batch_labels = torch.tensor(
            [1.0] * len(batch_real) + [0.0] * len(batch_fake),
            dtype=torch.float32, device=device,
        )
        with torch.no_grad():
            features = encode_text_through_outer(
                fractal_model, embedding, batch_tokens, arguments.chunk_size,
            )
        logits = discriminator(features)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, batch_labels,
        )
        d_optimizer.zero_grad(); loss.backward(); d_optimizer.step()
    initial_accuracy = measure_discriminator_accuracy(
        fractal_model, embedding, discriminator,
        probe_real, probe_fake,
        arguments.chunk_size, device,
    )
    print(f"probe D initial accuracy: {initial_accuracy:.3f}")

    dataset = ChunkedSlidingWindowDataset(
        arguments.corpus,
        chunks_per_window=arguments.chunks_per_window,
        chunk_size=arguments.chunk_size,
    )
    train_subset = Subset(dataset, list(range(int(len(dataset) * 0.98))))
    train_loader = DataLoader(
        train_subset, batch_size=arguments.batch_size, shuffle=True,
        collate_fn=collate_chunk_sequences, drop_last=True,
    )

    os.makedirs(arguments.checkpoint_dir, exist_ok=True)
    trajectory: list[dict] = [{
        "step": 0, "d_accuracy": initial_accuracy, "note": "warm-start from fix3",
    }]

    step = 0
    while step < arguments.max_steps:
        for batch in train_loader:
            if step >= arguments.max_steps:
                break
            input_chunks = batch["input_chunks"].to(device)
            target_chunks = batch["target_chunks"].to(device)
            result = fractal_chunk_training_step(
                fractal_model, embedding,
                input_chunks, target_chunks,
                optimizer, gradient_clip_global=1.0,
            )
            if math.isnan(result.loss_value):
                print(f"step {step}: NaN; stopping")
                break
            scheduler.step()
            step += 1

            if step % arguments.check_every == 0:
                probe_fake_current = sample_fakes_from_model(
                    fractal_model, embedding,
                    prompt_list=[
                        PROMPT_BANK[index % len(PROMPT_BANK)]
                        for index in range(arguments.probe_sample_count)
                    ],
                    length=arguments.probe_sample_length,
                    chunk_size=arguments.chunk_size,
                    temperature=0.7, top_k=30, device=device,
                )
                accuracy_now = measure_discriminator_accuracy(
                    fractal_model, embedding, discriminator,
                    probe_real, probe_fake_current,
                    arguments.chunk_size, device,
                )
                print(
                    f"step {step}: train_loss={result.loss_value:.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.3e} "
                    f"d_accuracy={accuracy_now:.3f} "
                    f"(Δ = {accuracy_now - initial_accuracy:+.3f})"
                )
                trajectory.append({
                    "step": step,
                    "train_loss": result.loss_value,
                    "d_accuracy": accuracy_now,
                })

    final_directory = os.path.join(arguments.checkpoint_dir, "final")
    save_fractal_checkpoint(final_directory, fractal_model, embedding, config)
    save_training_state(
        final_directory, optimizer, step, scheduler=scheduler,
    )
    trajectory_path = os.path.join(
        arguments.checkpoint_dir, "d_accuracy_trajectory.json",
    )
    with open(trajectory_path, "w") as file_handle:
        json.dump(trajectory, file_handle, indent=2)
    print(f"\nfinal checkpoint: {final_directory}")
    print(f"trajectory: {trajectory_path}")
    print("\n=== D-accuracy trajectory ===")
    for record in trajectory:
        print(f"  step {record['step']:>5}  accuracy {record['d_accuracy']:.3f}")


if __name__ == "__main__":
    main()
