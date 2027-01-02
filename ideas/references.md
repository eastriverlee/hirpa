# HIRPA Reference Ledger

External papers, open models, talks, kernels, and datasets evaluated during HIRPA design and training, grouped by verdict. Internal design notes and experiment logs live in [experiment-log.md](experiment-log.md), [nnt-loop-lessons.md](nnt-loop-lessons.md), [lastkv-100m-ablation.md](lastkv-100m-ablation.md), [compression-as-tokenization.md](compression-as-tokenization.md), and [next-stage-research.md](next-stage-research.md).

## 1. Adopted into HIRPA

### Architecture, Vision, and Plasticity

| Source | Identifier / Link | Adopted Element | Where It Lives |
| --- | --- | --- | --- |
| Gated Delta Networks (Yang, Kautz, Hatamizadeh, ICLR 2025) | [arXiv:2412.06464](https://arxiv.org/abs/2412.06464), [NVlabs/GatedDeltaNet](https://github.com/NVlabs/GatedDeltaNet) | `3:1` hybrid local mixer with gated delta-rule overwrite, chunkwise WY form, constant-state O(1) streaming, and free associative surprise telemetry `v_t - S^T k_t` | `src/model/gated_deltanet_chunkwise.mojo`, `src/torch_hirpa/cognitive_core/zero_trust.py`, `scripts/kaggle_tpu_relay/jax_hirpa.py` |
| Ouro: Scaling Latent Reasoning via Looped Language Models (ByteDance, 2025) | [arXiv:2510.25741](https://arxiv.org/abs/2510.25741) | Weight-shared latent depth passes (`1..4`), stick-breaking exit gate, and entropy-regularized deep supervision paired with `<abstain>` | `scripts/run_proofwriter_ouro.py`, `src/torch_hirpa/cognitive_core/zero_trust.py` |
| Clifford / Geometric Algebra Vision Backbone (2026) | [arXiv:2601.06793](https://arxiv.org/abs/2601.06793) | From-scratch `CliffordVisualStem` (`2.92M`): overlapping `3x3` stride-16 pyramid, 2D Clifford blocks with local differential `Delta-H`, sparse-rolling inner and wedge products, and global mean-field `gFFN-G` | `src/torch_hirpa/cognitive_core/vision.py`, `src/torch_hirpa/cognitive_core/visual_losses.py` |
| Predictive Coding, Hebbian Fast Weights, and Complementary Learning Systems (Rao and Ballard 1999; Friston 2010; McClelland 1995; Kumaran et al. 2016; Miconi et al. 2018; Schlag et al. 2021) | Foundational literature ([architecture-brain-inspired.md](architecture-brain-inspired.md)) | Layer 1 Mojo memory-array strategies (`PredictivePath`, `NeuromodGate`, `HebbianPlasticity`, `sleep.mojo`) and `LivingHIRPA` wake/sleep hippocampal consolidation | `src/model/brain/`, `src/torch_hirpa/cognitive_core/living_brain.py` |
| NVIDIA Nemotron-Labs Dory 2.0 4B (Dec 2026) | [arXiv:2612.47240](https://arxiv.org/abs/2612.47240), [HF Model](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) | RLVR boundary difficulty filtering (`0 < mean_reward < 1`) dropping saturated all-pass and all-fail rollout groups | `src/torch_hirpa/cognitive_core/decision_scorer.py` (`filter_boundary_scores`) |
| Rootstock-1B: Training a 1B Language Model from Scratch on One Consumer GPU (Capps, Dec 2026) | [arXiv:2612.45579](https://arxiv.org/abs/2612.45579) | Pre-committed held-out regression gates overriding KL ceilings alone, manual inspection of rewarded RL samples against reward hacking, `Muon + 8-bit AdamW`, WSD cooldown with `EMA (0.999)`, and prefix/n-gram decontamination | Training discipline in Option A / Strategy B checklists (`scripts/run_live_cls_pilot.py`, `masked_corpus.py`) |

### Training-Time Developmental Stimulus and Philosophy

External models listed below serve strictly as training-time conversational parents, embedding indexes, or local decision scorers. Zero external host models remain at HIRPA deployment.

| Source | Identifier / Link | License | Role in Training |
| --- | --- | --- | --- |
| `zils-ai/z3-lite-weekly` (`2026-w53`, `Qwen3.5-0.8B` bidirectional full-attention + 255-way FP32 readout + vision) | [HF Model](https://huggingface.co/zils-ai/z3-lite-weekly) | Apache-2.0 | Fast 1-pass Wake decision scorer (`noul` / `choice`) for `<obs>` coherence and plausibility, paired with explicit `anti_parrot_factor` |
| `Qwen/Qwen3.5-0.8B`, `Qwen3.5-0.8B-Base`, `Qwen3.5-9B-Base` | [HF Collection](https://huggingface.co/Qwen) | Apache-2.0 | Dual-Host Gram consensus stimulus, Parent 2 conversational partner, and System-1 byte fluency scorer |
| `google/gemma-4-E2B-it`, `gemma-4-12B`, `embeddinggemma-2` | [HF Collection](https://huggingface.co/google) | Gemma / Apache-2.0 | Dual-Host Gram stimulus, Parent 1 conversational partner, and offline hippocampal novelty deduplication (`768-dim`) |
| Botchen: Small, Quirky, Needy (Aurelie Herbelot, 40C3) | [media.ccc.de](https://media.ccc.de/v/40c3-3594-small-quirky-needy-building-language-models-from-scratch) | MIT (code) | Design philosophy: distinct idiolects and curated two-parent dialogue yield coherent small-model personality over homogenized web scraping |

## 2. Tracked for Scale-Up and v2 Ablations

| Source | Identifier / Link | Mechanism Tracked | Gate Before Adoption |
| --- | --- | --- | --- |
| Neural Network of Transformers (Hamdi and Sasano, Nagoya Univ., Dec 2026) | [nnt-loop-lessons.md](nnt-loop-lessons.md) | Per-pass input re-injection `h = rescale_rms(h) + tanh(alpha) * x_embed` and small parallel residual streams (`K=2..4`) | Ablate during `0.5B` scale-up once bilingual speech fluency stabilizes |
| LastKV: Last Layer Key-Value Cache is All You Need (Cai et al.) | [Project Page](https://zefancai.com/LastKV.github.io/), [lastkv-100m-ablation.md](lastkv-100m-ablation.md) | Cross-chunk KV sharing from the final `NoPE-FA` door with per-head boundary blend gate (`6x-8x` KV reduction at `24-32` layers) | Four-axis A/B at `24-32` layers verifying `K=50` gaslighting defense and raw-byte copy stay intact |
| NVIDIA Dory 2.0 4B (Dec 2026) | [arXiv:2612.47240](https://arxiv.org/abs/2612.47240) | `In / Shared / Out` sandwich with `h_in` re-injection, `Adaptive-Delta`, `Gated DeltaProduct` (`rank=3` Householder), and Depth Distillation once `k > 1` loops separate | Evaluate during `0.5B` architecture revision |
| TanPC and DeltaPC: Scaling Predictive Coding to Large Language Models (Forasassi, Qi, Salvatori, Dec 2026) | [arXiv:2612.49276](https://arxiv.org/abs/2612.49276) | Local gain-equilibrated precisions (`sigma_i`), separate delta-state buffer preventing low-precision mantissa underflow, local residual early stopping, and 3-bit tolerant `DeltaPC` | Reference for Mojo `PredictivePath` stability and long-term on-device edge adaptation |
| ConfuseBench / InteractDPO (Liu et al., ACL 2025) | [arXiv:2506.00780](https://arxiv.org/abs/2506.00780) | Three-way uncertainty taxonomy (missing context, term gap, ambiguity) and on-policy `InteractDPO` preference pairs from `K=4` wake rollouts | Pair with adult premise-gap tasks in `src/training/mirror_world.mojo` |
| EGGROLL: Evolution Strategies at the Hyperscale (2025) | [arXiv:2511.16652](https://arxiv.org/abs/2511.16652), [Project Page](https://eshyperscale.github.io/) | Low-rank antithetic perturbation updates for non-differentiable cognitive rewards | Experimental module in `src/torch_hirpa/cognitive_core/eggroll.py` |
| `deltanet-tpu` and `atomic_gdn2` | `maelie-labs/deltanet-tpu` (Apache-2.0), `Akseleu-J/atomic-ops` ([next-stage-research.md](next-stage-research.md)) | Fused Pallas/JAX Gated DeltaNet kernels (`head_dim=128`) for free Kaggle `TPU v5e-8` | Matches `0.5B` preset (`d=1536, H=12, head_dim=128`) |
| Integral: Let Vision-Language Models Generate Images through Their Representations (Kim et al., NAVER Cloud and KAIST, Nov 2026) | [arXiv:2611.31237](https://arxiv.org/abs/2611.31237) | Abstraction Fusion combining shallow spatial pyramid detail with deep semantic visual patches into one shared vision space | Feed into `CliffordVisualStem` multi-scale skip before adding symmetric visual output |
| Visual Generation Tuning (VGT, Nov 2025) and MAR Causal Flow Heads | [vnext-efficiency-design.md](vnext-efficiency-design.md) | Causal next-patch continuous prediction paired with a lightweight MLP flow-matching head and symmetric pixel decoder, avoiding a separate DiT backbone | Preserves unidirectional `GatedDeltaNet` O(1) streaming and `<obs>` vs generated-channel Zero-Trust isolation; stage after `vNext-0.5B` language and visual understanding converge |

## 3. Evaluated and Rejected or Blocked

| Source | Identifier / Link | Verdict | Reason |
| --- | --- | --- | --- |
| `fastino/GLiDE-0.8B` (2026) | [arXiv:2611.26509](https://arxiv.org/abs/2611.26509), [HF Model](https://huggingface.co/fastino/GLiDE-0.8B) | Blocked for training | `Fastino Community License` Clauses 5(b) and 6(e) restrict derivative model training and distillation, clashing with HIRPA's `MIT OR Apache-2.0` release |
| TypeSafe Jev / `jaredpalmer/kev-0.8b` | [HF Model](https://huggingface.co/jaredpalmer/kev-0.8b) | Superseded | Lower Decision Index (`23.3`) and text-only; replaced by Apache-2.0 `zils-ai/z3-lite-weekly` (`~52.8`, vision-capable) |
| NVIDIA Dory 2.0: `Last-Loop KV`, `Self-Speculative Decoding`, `ElasticLoopAdapter` | [arXiv:2612.47240](https://arxiv.org/abs/2612.47240) | Rejected at `126M` | `Last-Loop KV` adds complexity under HIRPA's 656-token 3-lane cache and mismatches pass-0 training; self-speculative rollback breaks O(1) `GatedDeltaNet` state; `ElasticLoopAdapter` duplicates `PassLoRA` (stripped in commit `29b9b71`) |
| `TanPC` and `DeltaPC` as GPU Pretraining Optimizer | [arXiv:2612.49276](https://arxiv.org/abs/2612.49276) | Rejected for GPU training | Reproduces backpropagation perplexity while running `12x-23x` slower on digital GPUs |
| Rootstock-1B: Zero-Init Depth Growth (LLaMA Pro) and 50K BPE | [arXiv:2612.45579](https://arxiv.org/abs/2612.45579) | Rejected | Spending `687` GPU-hours growing `681M -> 1.084B` via zero-init layers lowered code, math, and ARC-C scores below the smaller base; 50K BPE contradicts HIRPA's raw-byte frontend |
| NNT `8x8` (64-Cell) Grid | [nnt-loop-lessons.md](nnt-loop-lessons.md) | Rejected | Multiplies FLOPs and activation VRAM by `64 x P` and showed scale degradation at `3.3M` and `13M` |
| H-Net Dynamic Chunking and LeJEPA / SIGReg | [arXiv:2507.07955](https://arxiv.org/abs/2507.07955), [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) | Superseded | Explored in early prototypes (`hnet.py`, `jepa.py`) before `slot_delta_3to1` with raw UTF-8 bytes and Dual-Host Gram supervision won empirical ablations |
| Synthetic Boilerplate / Lecture Corpora (`Hypersniper/philosophy_dialogue`, `FreedomIntelligence/SocraticChat`, `maywell/korean_textbooks`, `gomlx-korean-opinion-dataset`) | [next-stage-research.md](next-stage-research.md) | Rejected | Audited directly and dropped for synthetic roleplay boilerplate, textbook formatting, or headline noise |
| Integral Block-wise MoT (Bidirectional DiT Stream) | [arXiv:2611.31237](https://arxiv.org/abs/2611.31237) | Rejected for HIRPA | Requires bidirectional diffusion attention across image tokens, clashing with HIRPA's unidirectional `GatedDeltaNet` O(1) streaming core |

## 4. Tokenization Theory, Scale Baselines, and Benchmarks

| Source | Identifier / Link | Takeaway / Use in HIRPA |
| --- | --- | --- |
| Language Modeling Is Compression (DeepMind, ICLR 2024) | [arXiv:2309.10668](https://arxiv.org/abs/2309.10668) | Establishes `bits per byte` (bpb) equivalence with next-symbol prediction and raw-byte asymptotic compression |
| Byte Latent Transformer (Meta, 2024) | [arXiv:2412.09871](https://arxiv.org/abs/2412.09871) | Proves tokenizer-free raw-byte models scale cleanly alongside BPE baselines |
| Tokenization Is More Than Compression (Schmidt and Reddy, 2024) | [arXiv:2402.18376](https://arxiv.org/abs/2402.18376) | Shows raw compression ratio correlates weakly (`r = 0.241`) with downstream accuracy, motivating raw bytes plus clean structural boundaries |
| Training LLMs over Neurally Compressed Text (2024) | [arXiv:2404.03626](https://arxiv.org/abs/2404.03626) | Documented statistical friction of pre-compressed byte streams ([compression-as-tokenization.md](compression-as-tokenization.md)) |
| PollikLabs / PollikAI (`1-1.3`, `97.5M`) | [HF Org](https://huggingface.co/PollikLabs) | Single-consumer-GPU scale reference (`7.5B` EN tokens on one RTX 5060) calibrating raw token-budget expectations |
| Beating Neural Nets | [trinkle23897.github.io](https://trinkle23897.github.io/beating-neural-nets/) | Reference for symbolic and compression baselines plus anti-shortcut evaluation hygiene |
| ProofWriter (`tasksource/proofwriter`) | [HF Dataset](https://huggingface.co/datasets/tasksource/proofwriter) | Multi-hop deductive reasoning (`QDep 0..5`); rebuilt into a negation-balanced split after detecting a `0.628` negation skew |
| `nvidia/When2Call` | [HF Dataset](https://huggingface.co/datasets/nvidia/When2Call) | Zero-shot tool-calling abstention probe |
| `Flickr8k` (`adityajn105/flickr8k`) | CC0-1.0 / Kaggle | Natural photo backgrounds for `CliffordVisualStem` text-over-image and occlusion training |
| `FineWeb-Edu`, `minpeter/fineweb-2-edu-korean`, `nayohan/SQuARe-response`, `ChangeMyView`, `Anthropic/persuasion`, `Kialo` | Hugging Face ([next-stage-research.md](next-stage-research.md)) | Bilingual fluency and adult logical/ethical dialogue sources audited under `assert_zero_boilerplate` |
| `lm-evaluation-harness` (EleutherAI) | Standard `<1B` suite | Target pretrain eval suite (HellaSwag, ARC, PIQA, WinoGrande, SciQ, OpenBookQA, LAMBADA) |
