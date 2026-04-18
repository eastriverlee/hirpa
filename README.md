# HIRPA

**HI**erarchical **R**ecursive **P**lastic **A**rchitecture

A small (0.5–0.8B parameter) non-transformer language model trained from scratch, designed around a novel **brain-inspired memory array** primitive with embedding-space self-play GAN training.

## Goals

- Explore post-transformer architectures as a learning project
- Operate at **character level** natively across 7 languages
- Support **long context** (target: 1M–6M characters)
- Combine **recursive chain-of-thought** with associative memory
- Train from scratch on a $150 compute budget (~10B tokens on Colab Pro+)

## Status

Design phase complete. Implementation begins with Milestone 1. See [architecture.md](architecture.md) for the full technical specification.

## Key Design Decisions

- **Memory array primitive** — 8 state slots with hierarchical timescales; no attention layers
- **Fractal recursion** — inner (char-level) and outer (turn-level) share the same primitive and weights
- **Brain-inspired plasticity** — Hebbian fast weights + Predictive Coding + Neuromodulation + Sleep-phase consolidation
- **Recursive CoT** — snapshot-restore semantics for internal reasoning turns
- **Char-level tokenization** — Unicode grapheme clusters, no BPE, no preprocessing compression
- **Self-play GAN from scratch** — two generator models A ⇄ B + shared cross-attention critic (WGAN-GP)
- **Multilingual** — English, Chinese, Japanese, Korean, Spanish, French, Hindi
- **Program-driven synthetic data** — templates + verifiable tasks + world-model scenarios + LLM rephrasing

## Repository Layout

```
hirpa/
├── architecture.md          # Full design document
├── ideas/                   # Design discussion archive
├── src/
│   ├── model/              # Memory array, brain features, encoder/decoder, discriminator
│   ├── data/               # Tokenizer, synthetic generators, loaders
│   ├── training/           # Phase 0–3 training loops, sleep consolidation
│   └── eval/               # Benchmarks, verifiable eval, LLM-as-judge
├── configs/                # Phase-specific YAML configs
├── notebooks/              # Colab notebooks for each phase
├── scripts/                # Setup and resume helpers
└── LICENSE-MIT / LICENSE-APACHE
```

## Setup

```bash
# Python 3.11+ recommended
pip install -e .
```

Detailed setup and phase-by-phase instructions will be added as implementation progresses.

## Selected References

- **OLMo 3** (Ai2, 2025) — fully open pretraining recipe, compute baseline
- **Mamba / Mamba-2** (Gu & Dao, 2023-24) — selective state-space models
- **Infini-attention** (Google, 2024) — compressive long-context memory
- **TTT-E2E** (2025) — end-to-end test-time training
- **Complementary Learning Systems** (McClelland et al., 1995; Kumaran et al., 2016) — hippocampal/cortical memory theory
- **Predictive Coding** (Rao & Ballard, 1999; Friston, 2010) — cortical prediction hierarchy
- **BeyondWeb** (DatologyAI, 2025) — synthetic data rephrasing
- **Absolute Zero Reasoner** (NeurIPS 2025) — zero-data self-play reasoning
- **IFEval** (Zhou et al., 2023) — verifiable instruction following
- **"Tokenization Is More Than Compression"** (Schmidt & Reddy, 2024) — tokenizer ≠ compressor
- **"Language Modeling Is Compression"** (DeepMind, ICLR 2024) — models as universal compressors

## License

Dual-licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.
