# Google TPU Research Cloud (TRC) Proposal — HIRPA

Copy the sections below into the TRC application form (`https://sites.research.google/trc/`). Everything stated reflects verified logs in `ideas/experiment-log.md` and code in `https://github.com/eastriverlee/hirpa` (dual MIT OR Apache-2.0).

---

## Project Title

**HIRPA: Scaling a Tokenizer-Free 3:1 GatedDeltaNet + NoPE-FA Cognitive Core from 28M to 0.5B with Adaptive Depth Loops and LastKV Sharing**

## Short Abstract (Form Summary)

HIRPA is an open-source (MIT OR Apache-2.0), tokenizer-free raw-byte language model architecture (`vocab=268`, UTF-8 bytes plus 12 role tokens) designed for epistemic robustness, calibrated abstention, and multi-hop reasoning without memorizing trivia. At `28M` parameters, our `3:1` hybrid core (`GatedDeltaNet` with monotone slot decay plus `NoPE` full-attention global read doors, Ouro `1..4` adaptive depth loops, and coordinate-free dual-teacher relational Gram supervision discarded at eval time) achieves `98–100%` defense against `K=50` gaslighting and data injection, `77.0%` accuracy / `33.1%` contrast-group consistency (`6.6×` over control) on multilingual (`en/ko/ja`) OOD decision groups, and `0.813` AUROC on same-format unanswerable ("empty shelf") abstention with `≤1.1%` loop traps. On a shortcut-audited, negation-balanced `ProofWriter` split (`d0..d5`, exact `33.3%` chance across majority, negation, subject, and tool-count baselines), three controlled `28M` runs plateau at `46–49%`, exposing a capacity ceiling rather than a loss or prompt flaw. We request Cloud TPU `v5e` / `v4` access via TRC to run open, reproducible scaling experiments (`125M` → `173M` → `486M/648M`) and a `LastKV` cross-layer KV-sharing ablation using our existing pure-JAX/StableHLO implementation (`scripts/kaggle_tpu_relay/jax_hirpa.py`).

## Research Questions & Experimental Plan

1. **Scaling shortcut-free multi-hop reasoning (`28M → 125M → 173M → 486M/648M`):**
   We previously audited `tasksource/proofwriter` and uncovered a severe negation shortcut (`neg=0.628`), invalidating earlier `62–63%` scores. On our balanced `proofwriter_nb` split (`630` direct / `180` `<thought>`, `neg=subj=tools=0.333`), `28M` models hit `48.4%` (latent-only), `46.2%` (token-mean forward `<thought>`), and `48.9%` (decoupled `answer_ce + 0.2 * thought_ce`, `abstain_recall=76.7%`, `answerable_acc=35.0%`). Using identical frozen splits, we will measure whether `125M_bal_16l` (`d=768, L=16`), `173M_deep_24l` (`d=768, L=24`), and `486M_target_24l` / `648M_target_32l` (`d=1280, L=24–32`) break through that ceiling while preserving `gaslight K=50 = 100%` and raw-byte tasks (`bitfield_flag`, `checksum_xor`, `endian_uint16`).
2. **`LastKV` ablation inside a `3:1` recurrent-attention hybrid (`24–32` layers):**
   At `24–32` layers (`6–8` `NoPE-FA` global read doors), sharing only the final `NoPE-FA` door's long-term chunk KV (with a learned per-head blend gate on the immediately preceding chunk) compresses `128K` `bf16` KV cache `6×–8×` (`384–1024 MB → 64–128 MB`) and introduces deep-to-shallow temporal feedback across chunks. We will A/B test standard per-door KV vs `LastKV` on four axes simultaneously: long-context retrieval, multi-hop state tracking, `K=50` gaslighting defense, and raw-byte fidelity.
3. **Real-world tool-calling abstention (`When2Call` `has_tools`):**
   Evaluating separately on `has_tools` (`281` items, removing the `0`-tools trivial shortcut), we will measure whether scaled HIRPA models move beyond chance (`28–35%` zero-shot) on real JSON tool schemas without losing zero-loop abstention.

## Compute Request & Readiness

- **Requested hardware:** Cloud TPU `v5e-8` (or equivalent `v4-8`) slice(s), ~2–4 weeks for controlled ablations (`125M`, `173M` standard vs `LastKV`, `486M` baseline) and multi-seed replications.
- **Software readiness (already implemented & unit-tested):**
  - Pure-JAX / XLA / StableHLO model with `GatedDeltaNet` WY chunkwise `lax.scan`, `LastKV` switch, Ouro 4-pass stick-breaking loop, and decoupled answer/thought loss (`scripts/kaggle_tpu_relay/jax_hirpa.py`).
  - `jax.pmap` session-relay trainer with atomic `.npz` checkpointing and SHA-256 resume manifests (`scripts/kaggle_tpu_relay/relay_entry.py`, `relay_config.py`).
  - Unit tests verifying strict causality (both standard and `LastKV`), single-chunk parity (`< 1e-5`), and finite 4-pass JIT gradient descent (`tests/test_jax_hirpa_parity.py`, `10/10` passing).
  - Pre-packed shortcut-free dataset bundle ready (`12,078` train rows, `0` truncated, `2.25 MB` total compressed).
  - Portable `Mojo 1.3.0 / MAX 26.8.0` reference kernels (`src/model/gated_deltanet_chunkwise.mojo`, `43/43` runnable Mojo tests passing).

## Open-Source Commitment & Planned Deliverables

- **Repository:** `https://github.com/eastriverlee/hirpa` (dual MIT OR Apache-2.0).
- **Planned public releases:** all JAX/Mojo source code, shortcut audit scripts (`scripts/audit_decision_shortcuts.py`), frozen evaluation harnesses, complete experiment logs including negative results (`ideas/experiment-log.md`), and resulting model weights / technical write-up.
