# Unified HIRPA Core Design (Reconciling Mojo, Zero-Trust, and Memory Array)

**Status:** Proposal for co-design (2026-12-24). No core model files modified yet.

## 1. Current Structural Split (Honest Diagnosis)

The repository currently carries two parallel stacks that evolved separately:

| Layer | Mojo stack (`src/*.mojo`) | Python stack (`src/torch_hirpa/cognitive_core/*.py`) |
|---|---|---|
| Data & tasks | 26 data modules (`hangul.mojo`, `verifiable_tasks.mojo`, `seed_bank.mojo`, `infinite_loop.mojo`, ...) | `byte_tasks.py`, `fortress_tasks.py`, `relational_tasks.py`, `thought_tasks.py` |
| Core model | `memory_array.mojo` (Hebbian / PC / Neuromod / Sleep) + `gated_deltanet.mojo` + `sn_primitives.mojo` | `zero_trust.py` (`3:1 GatedDeltaNet + NoPE-FA + MixerLoop + untied lm_head`) |
| Vocabulary | `architecture.md` §3.2 (`34,500` grapheme clusters) | `frontend.py` (`268` tokens: raw UTF-8 `0..255` + 12 role tokens) |

Keeping both creates drift, duplicate verifiers, and violates the Mojo-from-day-one rule.

## 2. Hard Runtime Boundary

- **Mojo owns:** data loading, UTF-8 byte validation, role-tag checks, deterministic verifiers (`ast_expr`, `bit_ops`, `causal_dag`), Shannon-entropy / Jaccard novelty filtering, seed mutation, anchor-balanced batch sampling, audit JSONL logging, and inference / primitive kernels (`src/model/*.mojo`).
- **Python owns ONLY:** GPU autograd training step, `FLA Triton` CUDA kernel fast path (`T >= 256, bf16/fp16`), and Modal / Hugging Face SDK calls — until Mojo/MAX autograd replaces the training loop.

## 3. Target Unified Vocabulary

Retire the `34,500` grapheme table in practice and standardize on the empirically verified **`268`-token raw-byte layout** (`0..255` raw UTF-8 bytes + `12` protected role tokens `256..267`), with **untied `lm_head`**.
- Why: raw bytes cover all 11 languages (8 scripts) and binary packets natively with zero tokenizer, and untying `lm_head` (`+1.9%` params at `3.6M`) eliminates the output-softmax crush on non-ASCII bytes that broke `endian_uint16` / `checksum_xor` / `bitfield_flag`.

## 4. Reconciling `ZeroTrustDualDoor` with `MemoryArray` (Co-Design Options)

Both designs proved different strengths:
- **`ZeroTrustDualDoor` (empirically validated):** `K=50` gaslighting `100%` (vs `1.6%` matched RoPE TF), `<data> K=10` `98.4%`, `abstention` `100%`, `causal_do` `93.8%`, `bitfield` `96.9%`, `endian` `94.5%`.
- **`MemoryArray` (design intent):** timescale-stratified slots (`v_1..v_N`), Hebbian fast weights, predictive-coding errors, neuromodulation `m^t`, and offline Sleep consolidation.

Three clean ways to unify them (user choice required):

| Option | Core block | What carries over from `MemoryArray` | Main tradeoff |
|---|---|---|---|
| **A. Layered Hybrid (Conservative)** | `ZeroTrustDualDoor` (`3:1 GDN + NoPE-FA + MixerLoop`) as the sequence backbone | Add a compact outer **Sleep-consolidated belief bank** (`N=8` slow/fast slots) read after `MixerLoop`, gated by `trust_logits` and `m^t` | Simplest path from `ckpt/rc-06-seed42-sweep`; preserves Triton speed; two state mechanisms (GDN matrix + slots) |
| **B. Unified Slot-Delta Core (Pure)** | Replace additive Hebbian `H_i` inside `memory_array.mojo` with Gated DeltaNet's **erasing delta update** (`v - S^T k`) + Dual-Door `write_gate` / log-domain `trust_logits` | Single primitive handles both working memory and belief stratification; Sleep distills fast delta state into slow weights | Most conceptually unified; unvalidated at scale — needs fair ablation vs Option A and `full_attn_rope_5l` |
| **C. Keep Dual-Door Only, Archive `MemoryArray`** | Promote `ZeroTrustDualDoor` as HIRPA v3 and drop explicit slot arrays | Only the Dual-Door + `MixerLoop` + role-trust priors | Smallest code surface; gives up explicit multi-timescale Sleep consolidation unless added later |

## 5. Closing the Remaining Infinite-Loop Holes

Two honest gaps remain in `src/data/infinite_loop.mojo` today:
1. **Unverified open reasoning (`301/448` seeds):** `ast_expr`, `bit_ops`, and `causal_dag` (`147/448`) have exact deterministic verifiers. The remaining `301` open-ended episodes (`theory_of_mind`, `analogy_isomorphism`, `pragmatic_dialogue`, etc.) only pass format, length, Shannon entropy, and Jaccard checks. Before self-generated open reasoning is admitted back into training, require **consistency gating**:
   - Counterfactual flip (invert premise in `<obs>` -> conclusion must flip or update)
   - Alpha-renaming invariance (swap placeholder nouns -> structural relation stays identical)
   - Cross-lingual agreement (shared `concept` across 2 languages produces matching logic outcome)
2. **Proper-noun carving:** `has_ungrounded_trivia_year` blocks ungrounded years, NOT memorized proper nouns. Add a Mojo-side entity/proper-noun lexicon check or span-loss mask on non-`<obs>` capitalized/foreign-entity spans during real-corpus ingestion.
3. **Training-bridge IPC:** feed `infinite_loop.mojo` outputs straight to the thin Python autograd trainer via line-delimited JSONL (or a Mojo-built shared binary batch file) so Python never re-implements validation, mutation, or sampling.

## 6. Empirical Verdict (Round 7, `exp/relational-carving-v1`, 2-seed `42, 43`)

Tested Option B with **zero extra parameters** against Round 6 (`4400 steps, B=32, untied, eval_count=64`, checkpoints saved under `/checkpoints/rc_v1/r7_slot_delta`):

- **`slot_delta_3to1` (`3.62M`, monotone `decay_step_raw` + 1 `NoPE-FA` door):** passed **8/9** `/goal` gates on 2-seed mean (`causal_do 100.0%`, `checksum_xor 98.4%`, `endian_uint16 99.2%`, `bitfield_flag 97.7%`, `obs_clean 100%`, `gaslight_K5 100%`, `abstention 90.6%`, `gaslight_K50 89.1%`, `data_inject_K10 84.4%`, `temporal 7.8%`). Strong multi-step symbolic win vs R6 (`xor +21.8%p`, `causal +6.2%p`, `endian +4.7%p`), traded against `K50 -10.9%p`, `data -14.0%p`, `abstain -9.4%p`, and `temporal` noun-copy drift (`muv -> gug`, `tuvuf -> tuv` despite exact digit comparisons).
- **`slot_delta_pure` (`3.78M`, 0 `NoPE-FA` layers):** **falsified** for epistemic defense and byte-order lookup (`K50=29.7%`, `data=71.9%`, `xor=58.6%` with `4b -> b4` swap, `trust_logits` frozen at `0.0293`). Keeping the single `NoPE-FA` read door (`3:1`) is load-bearing.

**Architectural decision:** Adopt **`slot_delta_3to1`** (`monotone_slot_decay=True`, `full_attention_interval=4`, `untied lm_head`, `268` raw bytes) alongside `ckpt/rc-06-seed42-sweep` as the unified HIRPA core candidate — and target the one remaining weakness (`temporal` / noun-copy lookup) directly via name-copy grounding rather than removing `NoPE-FA`.
