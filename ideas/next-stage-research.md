# Next-Stage Research Notes (TPU v5e-8, Adult Reasoning Corpus, Stage A2, Mojo)

Research conducted during Option A v2.1 execution on Kaggle `T4 x2`. Every external repo, paper, and Hugging Face dataset listed below was inspected directly from live sources or streamed samples.

## 1. Free Kaggle `TPU v5e-8` Path for Stage A1 and `0.5B` Scale-Up

`hirpa-125m-core` Stage A1 runs at `1,188.5 bytes/s` (`~4.2 MB/hr`) on one Tesla T4 (`B=4, L=512, fp16`), while Kaggle provides `20 hr/wk` of free `TPU v5e-8` (`8` chips, `128 GB` HBM, pre-installed `jax 0.11.0` and `torch_xla 2.8.0`). Two open-source JAX/Pallas Gated DeltaNet kernels target TPU v5e directly:

| Kernel / Path | Repo / Package | Head Dim Constraint | Reported TPU v5e / v6e Throughput | Fit for HIRPA |
|---|---|---|---|---|
| `deltanet-tpu` (`chunk_gdn`, `chunk_gdn2`) | `maelie-labs/deltanet-tpu` (`pip install "deltanet-tpu[tpu]"`, Apache-2.0) | `K = V = 128`, `chunk_size = 128`, supports `segment_ids` packed docs | `1.15M–1.31M tok/s` prefill on 1× TPU v5e; analytical backward (`380/380` TPU tests) | Exact native shape match for `0.5B` presets (`d=1536, H=12, head_dim=128`) |
| `atomic_gdn2` | `Akseleu-J/atomic-ops` | `D = 128` | `204.7 ms/step` on 34.9M raw-byte LM (`B=8, L=2048`), `4.53×` over `JAX_REF` | Alternative fused TPU v5e GDN-2 training kernel |
| Pure-JAX chunked-WY (`JAX_REF` / `lax.scan`) | Matches `layers.py::_forward_chunkwise` | Arbitrary `head_dim` (works with `125M` `head_dim=32`) | `927.5 ms/step` per chip at `B=8, L=2048` (`~141 KB/s` across 8 chips) | Runs `125M` Stage A1 at `~50–100×` T4 speed while reading and writing exact `model.safetensors` |

A clean split across free Kaggle hardware uses `TPU v5e-8` for high-throughput Stage A1 language and reasoning absorption (`bpb 2.88 -> <1.4`), then loads the exact `model.safetensors` checkpoint onto `T4 x2` for Stage A2 live two-parent CLS (`Gemma 4 E2B-it bf16` + `Qwen3-0.6B` + `Qwen3-0.6B-Base`).

## 2. Live-Audited Adult Logical and Ethical Dialogue Datasets (KO + EN)

Candidate Hugging Face datasets were streamed and inspected directly to filter out AI chatbot boilerplate, news headlines, and encyclopedia trivia.

| Dataset | Language | Size | Audit Verdict | Sample Findings |
|---|---|---:|---|---|
| `nayohan/SQuARe-response` | KO + EN | `36,384` rows (`11.62 MB`) | Accept | Human Korean ethical and social dilemmas with multi-perspective rationales plus English translations |
| `Siddish/change-my-view-subreddit-cleaned` | EN | `1,917` rows (`8.53 MB`) | Accept | Real adult counter-arguments challenging hidden premises (`ChangeMyView`) |
| `Anthropic/persuasion` | EN | `3,939` rows (`6.94 MB`) | Accept (human split) | Structured policy and ethical claims paired with reasoned arguments; filter to human-authored rows |
| `timchen0618/Kialo` | EN | Validation/test splits | Accept (seed prompts) | Clean binary philosophical and civic dilemma framing (`question` + opposing `perspectives`) |
| `Hypersniper/philosophy_dialogue` | EN | — | Reject | Synthetic Socrates roleplay boilerplate (`"Ah, dear interlocutor..."`) |
| `FreedomIntelligence/SocraticChat` | EN | — | Reject | Generic instruction dump (`The Office` scripts, CBT study outlines) |
| `maywell/korean_textbooks` | KO | — | Reject | Markdown lecture style (`"**2의 거듭제곱의 개념**"`) |
| `Mireu-Lab/gomlx-korean-opinion-dataset` | KO | `132.94 MB` | Reject | News headlines (`ynat`) |
| `HAERAE-HUB/Korean-Human-Judgements` | KO | `1.31 MB` | Reject | Hallucinated trivia lists |
| `91veMe4Plus-Project/korean_conversational_dialogue` | KO | — | Reject | Synthetic typo obfuscation pairs |

Combining the existing `27.63 MB` balanced everyday bilingual split with the accepted adult argumentation splits yields roughly `45–50 MB` of trivia-free Korean and English conversation spanning daily speech and logical debate.

## 3. Stage A2 Clarification Upgrades (`ConfuseBench` / `InteractDPO`, ACL 2025)

Liu et al. (`arXiv:2506.00780`, "Do not Abstain! Identify and Solve the Uncertainty") isolate three root causes of uncertainty: missing context, capability/term gaps, and query ambiguity. Two ideas transfer directly to HIRPA without ghostwriting:

1. On-policy `InteractDPO` preference pairs from the existing `K=4` wake rollouts: pair the highest-dopamine or parent-`CLEAR` rollout against the lowest-dopamine, looping, or `UNCLEAR` rollout from the same prompt so optimization actively suppresses vague refusals and repetition alongside positive reinforcement.
2. Expand `src/training/mirror_world.mojo` beyond concrete object scenes with an adult logical-premise family (unstated definitions, missing exception conditions, and hidden conditional premises) in pure Mojo with matched `all_present` minimal pairs.

## 4. Mojo Core vs Autograd Runtime Boundary

Inspection of `src/` (`Mojo 1.3.0`) confirms that `src/model/gated_deltanet_chunkwise.mojo`, `src/training/mirror_world.mojo`, and `src/training/wake_sleep_engine.mojo` already live in Mojo. Modular MAX targets inference and custom GPU kernels, while community trace-based autograd (`nabla-ml/nabla`) requires nightly `modular` + `nabla-ml` packages and remains early for `125M–0.5B` multi-accelerator training. Keeping world generation, shortcut audits, wake-sleep state control, and custom kernels in pure Mojo while delegating heavy `125M–0.5B` backprop to JAX/TPU (`deltanet-tpu`) or PyTorch/T4 matches the project's boundary rule.

## 5. Co-Design Choices for `0.5B` Loop Architecture

`src/torch_hirpa/cognitive_core/zero_trust.py` repeats `self.blocks` across `repeat_passes` without re-injecting token embeddings between passes. From *Neural Network of Transformers* (Hamdi and Sasano), two zero-parameter or near-zero-parameter loop candidates stand ready for co-design before scaling to `0.5B`:

1. Per-pass input re-injection: add `embedding(token_ids)` (optionally with one learned scalar gate per pass) at the entry of pass `p >= 1` so deep reasoning passes never overwrite raw observation bytes.
2. Unit-RMS pass-boundary rescaling: normalize the hidden state to unit RMS between passes so recurrent state norms stay bounded if `repeat_passes` scales from `2` to `4–8`.
