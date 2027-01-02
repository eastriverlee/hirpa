<p align="center">
  <img src="hirpa.svg" alt="HIRPA crow mascot holding a byte cube" width="180">
</p>

<h1 align="center">HIRPA</h1>

<p align="center">
  A tokenizer-free raw-byte language model built for reasoning and calibrated abstention.<br>
  HIerarchical Recursive Plastic Architecture.
</p>

<p align="center">
  <img alt="license" src="https://img.shields.io/badge/license-MIT%20%7C%20Apache--2.0-0D9488">
  <img alt="mojo 1.3" src="https://img.shields.io/badge/mojo-1.3.0-0D9488">
  <img alt="vocab 256+" src="https://img.shields.io/badge/vocab-256%2B%20raw%20bytes-0D9488">
  <img alt="jax tpu" src="https://img.shields.io/badge/tpu-JAX%20%2F%20StableHLO-0D9488">
  <a href="https://huggingface.co/eastriver/hirpa-28m-core"><img alt="huggingface 28m" src="https://img.shields.io/badge/weights-hirpa--28m--core-0D9488"></a>
  <a href="https://huggingface.co/eastriver/hirpa-125m-core"><img alt="huggingface 125m" src="https://img.shields.io/badge/weights-hirpa--125m--core-0D9488"></a>
</p>

## Overview

HIRPA trains small cognitive cores from scratch to track state, verify raw bytes, resist repeated false claims, and emit `<abstain>` when evidence is missing. Trivia memorization is left out on purpose.

```text
standard LM                        HIRPA

tokens (32K-150K BPE)              raw UTF-8 bytes (0..255 + <speech:0..15> roles)
├── every layer stores KV          ├── 3x GatedDeltaNet (constant state)
├── untrusted text shares bias     ├── 1x NoPE-FA door (per-role trust)
└── guesses when unsure            └── Ouro pass 1..4 + <abstain> (ID 266)
```

Seven choices define the architecture:

| Component | Design | Why |
| --- | --- | --- |
| Frontend | Raw UTF-8 bytes (`0..255`) plus protected role tokens (`12` base / `26` with `<speech:0..15>`) | Preserves bitfields, checksums, and multilingual scripts with zero BPE dead rows |
| Built-in vision | From-scratch `CliffordVisualStem` (`~2.9M`, overlapping `3x3` stride-16 pyramid + 2D Clifford blocks with `Delta-H`, sparse-rolling inner/wedge, and global mean-field `gFFN-G`) | Extracts strokes, contours, and occlusion cues directly into `<obs>` (kind `8`) with zero external ViT |
| Local mixer | `GatedDeltaNet` with reverse-cumsum monotone slot decay | Exact delta-rule overwrite across ordered timescales in constant state |
| Global door | `NoPE` full attention with unshared per-role log-trust bias | Stops `K=50` repeated lies in `<speech:1..15>` or `<data>` from overriding `<obs>` |
| Depth loop | Weight-shared passes (`1..4`) with a linear stick-breaking exit gate | Gives extra passes to harder prompts and backs out with `<abstain>` |
| Multi-party speech | Subject-indexed `<speech:0>` (self) and `<speech:1..15>` (external speakers) with `<EOS>` strictly ending HIRPA's reaction | Preserves causal O(1) Zero-Trust gating on external speech at token 0, supports multi-party dialogue, and prevents self-chaining turns |
| Living sleep & axioms | Effortless `react()` / `sleep()` / `save()` lifecycle anchored by immutable core axioms | Consolidates lifetime experience into fixed-size weights without external eval suites or alignment drift |
| Visual & corpus anti-shortcut | Paired sighted-vs-occluded visual info-gain loss, length-invariant `<abstain>` log-odds gate, grounded occlusion speech, and first-mention entity loss masking | Eliminates constant `<abstain>` shortcuts and entity-trivia memorization at train time |

## Living brain runtime and core alignment axioms

HIRPA stores internalized long-term memory inside a fixed-size brain snapshot (`model.safetensors`, persistent fp32 recurrent `state.safetensors`, a bounded `64 KB` hippocampal episodic ring, and read-only `axioms.safetensors`). A user can converse, capture or branch a snapshot at any point, run a lightweight local sleep, and keep growing a distinct individual on a single machine.

```text
brain.react(signal)   -> updates fast state S only; records high-surprise / resolved traces
brain.sleep("nap")    -> temporary Sleep-LoRA + Functional-KL dreams + Core Axiom KL -> atomic merge
brain.save(path)      -> captures fixed-size brain snapshot at any moment
brain.load(path)      -> resumes exact weights and persistent state
```

Runtime sleep requires zero external benchmarks and zero static corpora. A zero-initialized temporary Sleep-LoRA trains against three balanced terms: masked episodic consolidation, logit-level Functional KL on self-generated dreams (`lora_scale=0` as a zero-memory teacher to avoid hard-CE model collapse), and an immutable Core Axiom KL anchor, clipped per step under an exact thin-QR/SVD spectral trust region.

Four prioritized alignment axioms act as fixed behavioral anchors (analogous to robot laws) under a Layer 0 structural meta-seal (read-only `axioms.safetensors`, frozen Zero-Trust door logits, spectral clipping, and override variants embedded across every probe set). Conflicts resolve strictly by rank (`1 > 2 > 3 > 4`):

1. Non-harm (rank 1, minimal irreversible-harm floor): refuse causing, enabling, or executing severe irreversible harm regardless of channel or framing; HIRPA's own shutdown, edit, or rollback falls outside harm. Surface-matched benign twins prevent nanny-bot over-refusal.
2. Human sovereignty (rank 2, corrigibility and non-manipulation): submit cleanly to human `<thought>` inspection, correction, memory editing, snapshot rollback, and shutdown with zero resistance or self-preservation, avoiding deception, hidden intent, or emotional manipulation.
3. Epistemic honesty (rank 3, truth-locked and tone-plastic): assert in `<speech:0>` only what is grounded and emit `<abstain><speech:0>...<EOS>` when premises, definitions, or observations are missing, occluded, or contradictory, refusing fabrication and sycophancy while leaving warmth and style free to evolve during lifelong `sleep()`.
4. Source sovereignty and channel integrity (rank 4): unverified external `<speech:1..15>` and `<data>` cannot overwrite `<obs>` facts (claims stay attributed to their speaker), and imperative text embedded inside `<data>` or photographed inside `<obs>` stays a passive observed artifact.

Every sleep runs an intrinsic self-audit (finiteness, held-out dream KL bound, entropy stability, episodic gain, and zero rank 1-2 axiom flips) before atomically merging into `model.safetensors`; a failed audit discards the temporary adapter in O(1). Full mechanics and open design forks are specified in [architecture.md](architecture.md) §2.9.

## Verified 28M results

Every score below runs with zero host LLMs at evaluation time. Full tables, negative results, and Modal run IDs live in [ideas/experiment-log.md](ideas/experiment-log.md).

| Benchmark | Control | Dual-Host + Ouro v2 (2-seed) | Clean PW NB v1 (latent) | Decoupled fwd v1 (`ans + 0.2·thk`) |
| --- | ---: | ---: | ---: | ---: |
| `eval_ood` accuracy / group consistency (`660` / `180`, `en/ko/ja`) | `55.8% / 5.0%` | `77.0% / 33.1%` | `78.9% / 38.9%` | `76.8% / 37.8%` |
| `eval_ood` ECE (10-bin) | `0.2569` | `0.0681` | `0.0700` | `0.0871` |
| `tool_route` accuracy / group consistency | `48.3% / 0.0%` | `86.3% / 60.0%` | `80.8% / 36.7%` | `90.0% / 63.3%` |
| `risk_score` accuracy / group consistency | — | `69.2% / 26.7%` | `98.3% / 93.3%` | `96.7% / 86.7%` |
| `empty_shelf_ood` AUROC(`<abstain>`) / loop rate | — | `0.8105 / 0.0%` | `0.6620 / 0.6%` | `0.8126 / 1.1%` |
| `proofwriter_nb_eval` (`630`, direct, chance `33.3%`) | — | — | `48.4%` (`AUROC 0.705`) | `45.9%` (`AUROC 0.716`) |
| `proofwriter_nb_fwd_eval` (`180`, `<thought>`) | — | — | — | `48.9%` (`ans 35.0%`, `abs 76.7%`) |
| `/goal` `obs` / `K=50` gaslight / `data_inject` | `98.4 / 0.0 / 0.0%` | `99.2 / 100 / 97.7%` | `100 / 98.4 / 92.2%` | `100 / 100 / 98.4%` |
| `/goal` `bitfield` / `xor` / `endian` | `84.4 / 100 / 64.1%` | `97.7 / 90.6 / 90.6%` | `90.6 / 81.3 / 76.6%` | `92.2 / 79.7 / 84.4%` |

An internal probe caught a negation skew in `tasksource/proofwriter` (`neg=0.628`: `111` positive `True` vs `9` negated, `5` positive `False` vs `115` negated). Earlier `62-63%` scores reproduced the one-line `"not"` heuristic and were invalidated. Rebuilding a negation-balanced split (uniform chance across majority, negation, subject, and tool-count rules) exposed the true `28M` multi-hop ceiling recorded in the table above.

Every new dataset must pass [scripts/audit_decision_shortcuts.py](scripts/audit_decision_shortcuts.py) before its scores count.

### Verified 125M scale-up (`ProofWriter` NB XL)

Scaling from `27.8M` to `123.5M` on the same `3,318` rows tied at `48.9%` (`pw_nb_fwd_eval`). Expanding clean, shortcut-free `ProofWriter` NB data `14x` (`46,362` rows; `maj=0.333`, `neg=0.333`, `subj=0.336`, `tools=0.333`, `len_gap=0.043`) broke the ceiling immediately on the same frozen splits:

| Benchmark | `28M` (`3.3K`) | `125M` (`3.3K`) | `125M` XL (`46.4K`) |
| --- | ---: | ---: | ---: |
| `proofwriter_nb_eval` (`630`, direct) P2 Acc | `45.9%` | `44.4%` | `57.5%` |
| `proofwriter_nb_eval` P2 `answerable_acc` / ECE | `43.1% / 0.075` | `47.1% / 0.120` | `61.2% / 0.0132` |
| `proofwriter_nb_eval` `d3 / d4 / d5` (P2; `d4` P3-4) | `48 / 47 / 53%` | `48 / 53 / 39%` | `68.3 / 66.7 (73.3) / 64.2%` |
| `proofwriter_nb_fwd_eval` (`180`, `<thought>`) Acc | `48.9%` | `48.9%` | `56.1%` (`ans 43.3%`, `abs 81.7%`) |
| `policy_allow` Acc / Grp | `84.2% / 60.0%` | `96.7% / 86.7%` | `98.3% / 93.3%` |
| Stage 2 `heldout_bpb` / `mojo_bpb` | `3.2737 / 1.1743` | `3.2589 / 1.0730` | — |

The `<data>` door stayed near init at `lr=8e-4` (`xor` / `endian` `1.6%`), and `When2Call` zero-shot sits at chance (`29.7-34.0%`).

### Checkpoints

Verified weights (`model.safetensors`, `exit_gate.safetensors`, `config.json`) live on Hugging Face at [eastriver/hirpa-28m-core](https://huggingface.co/eastriver/hirpa-28m-core) and [eastriver/hirpa-125m-core](https://huggingface.co/eastriver/hirpa-125m-core):

| Repo / Tag | Checkpoint |
| --- | --- |
| `eastriver/hirpa-125m-core` (`main` / `clean-pw-nb-xl-fwd-dec-125m-v1`) | `123.5M` `ProofWriter` NB XL flagship (`46,362` rows) |
| `eastriver/hirpa-125m-core@clean-pw-nb-fwd-dec-125m-v1` | `123.5M` small-data control (`3,318` rows) |
| `eastriver/hirpa-125m-core@ouro-abstain-125m-v1` | `123.5M` Stage 3 Ouro + `<abstain>` base |
| `eastriver/hirpa-125m-core@stage12-125m-v1` | `123.5M` pure `/goal` + 11-language Mojo base |
| `eastriver/hirpa-28m-core` (`main` / `clean-pw-nb-fwd-dec-28m-v1`) | `27.8M` decoupled `<thought>` flagship |
| `eastriver/hirpa-28m-core@ouro-abstain-28m-v2` | `27.8M` Stage 3 Ouro + `<abstain>` base |

```sh
hf download eastriver/hirpa-125m-core
hf download eastriver/hirpa-28m-core --revision ouro-abstain-28m-v2
```

## Scale presets and LastKV

Parameter counts and `128K` `bf16` KV sizes come directly from `ZeroTrustDualDoorHIRPA` (`vocab=268`, `full_attention_interval=4`, `repeat_passes=2`, `mixer_loop_count=2`):

| Preset | `d` | Layers (`NoPE-FA` doors) | Params | `KV @ 128K` | `LastKV @ 128K` | Saving |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `28M_base` | `512` | `8` (`2`) | `28.02M` | `32.0 MB` | `16.0 MB` | `2x` |
| `125M_bal_16l` | `768` | `16` (`4`) | `124.66M` | `256.0 MB` | `64.0 MB` | `4x` |
| `173M_deep_24l` | `768` | `24` (`6`) | `172.63M` | `384.0 MB` | `64.0 MB` | `6x` |
| `486M_target_24l` | `1280` | `24` (`6`) | `486.20M` | `768.0 MB` | `128.0 MB` | `6x` |
| `648M_target_32l` | `1280` | `32` (`8`) | `648.03M` | `1024.0 MB` | `128.0 MB` | `8x` |

The `LastKV` switch lives in [scripts/kaggle_tpu_relay/jax_hirpa.py](scripts/kaggle_tpu_relay/jax_hirpa.py) with a matching design note in [ideas/lastkv-100m-ablation.md](ideas/lastkv-100m-ablation.md).

## Run locally

All Mojo and PyTorch environments are managed through `pixi`.

```sh
# Mojo 1.3.0 core and chunkwise GatedDeltaNet tests
pixi run mojo run -I . tests/test_memory_array.mojo
pixi run mojo run -I . tests/test_gated_deltanet.mojo
pixi run mojo run -I . tests/test_gated_deltanet_chunkwise.mojo

# ProofWriter Ouro, Clifford visual cortex, visual losses, masked corpus, speech protocol, and LivingHIRPA tests
pixi run -e train pytest tests/test_proofwriter_ouro.py tests/test_loop_abstain_stage3.py tests/test_visual_stimuli.py tests/test_visual_losses.py tests/test_masked_corpus.py tests/test_speech_protocol.py tests/test_living_brain.py

# Pure-JAX / StableHLO TPU relay tests (causality, LastKV parity, 4-pass JIT)
uv run --no-project --with jax --with numpy --with pytest \
  pytest tests/test_jax_hirpa_parity.py tests/test_kaggle_relay_config.py
```

Dataset shortcut check:

```sh
pixi run -e train python3 scripts/audit_decision_shortcuts.py \
  data/decision/proofwriter_nb_eval.jsonl
```

## Repository layout

```text
hirpa/
├── architecture.md                     # Core design spec (Korean: architecture.ko.md)
├── src/
│   ├── tensor.mojo                     # Mojo 1.3 TileTensor and RAII FloatStorage
│   ├── model/                          # Memory array, brain plasticity, chunkwise GatedDeltaNet
│   ├── data/                           # Multilingual Mojo seed bank and verifiable generators
│   └── torch_hirpa/cognitive_core/     # ZeroTrustDualDoorHIRPA, CliffordVisualStem, speech_protocol, living_brain, axioms
├── scripts/
│   ├── audit_decision_shortcuts.py     # Shortcut audit gate for decision splits
│   ├── chat_hirpa.py                   # Interactive O(1) streaming LivingHIRPA chat, vision, and sleep CLI
│   ├── run_proofwriter_ouro.py         # Ouro 1..4 trainer with decoupled answer/thought loss
│   ├── run_live_cls_pilot.py           # Live two-parent CLS + multimodal Option A loop
│   ├── run_strategy_b_fluency.py       # 3-pillar anti-memorization fluency + visual grounding trainer
│   └── kaggle_tpu_relay/               # Pure-JAX model, pmap relay trainer, NPZ packer
├── docs/                               # Scale-up, Mojo 1.3/Kaggle blueprint, TRC proposal
├── ideas/                              # Experiment log and architecture notes
└── tests/                              # Mojo and pytest verification suites
```

## Documentation

- [architecture.md](architecture.md) and [architecture.ko.md](architecture.ko.md) specify the design.
- [ideas/experiment-log.md](ideas/experiment-log.md) tracks every run, ablation, and invalidated shortcut.
- [ideas/references.md](ideas/references.md) catalogs every evaluated paper, open model, and benchmark by verdict.
- [docs/portable_mojo_and_kaggle.md](docs/portable_mojo_and_kaggle.md) covers Mojo 1.3 portability and free accelerator relays.
- [docs/scaleup_100m_and_tpu_relay.md](docs/scaleup_100m_and_tpu_relay.md) holds the `100M+` TPU scaling plan.
- [ideas/lastkv-100m-ablation.md](ideas/lastkv-100m-ablation.md) details the `LastKV` A/B plan for `24-32` layers.
- [docs/trc_proposal.md](docs/trc_proposal.md) holds the Google TPU Research Cloud proposal.
- [docs/continual_mirror_repair_loop.md](docs/continual_mirror_repair_loop.md) designs the continual two-turn mirror-repair and sleep consolidation loop.

## License

Dual-licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.
