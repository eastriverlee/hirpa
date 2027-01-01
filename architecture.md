# HIRPA: Architecture & Design Document

**HIerarchical Recursive Plastic Architecture**

**Status**: Design frozen — implementation phase (2026-04-18)
**Target**: 0.5–0.8B non-transformer self-evolving LLM, char-level, brain-inspired

> 한국어: [architecture.ko.md](architecture.ko.md)

---

## 1. Project Overview

### Goal
Pretrain a small (0.5–0.8B) non-transformer LLM **from scratch**. Motivation is learning, understanding, and a research bet — competing on **architectural novelty** rather than brute-force scale.

### Differentiators
- **Char-level tokenization** (no preprocessing compression)
- **Memory array primitive** (state-based, not transformer)
- **Fractal recursive** (inner and outer share the same primitive, with tied weights)
- **Brain-inspired plasticity** (Hebbian fast weights + Predictive Coding + Neuromodulation + Sleep consolidation)
- **Recursive Chain-of-Thought** (snapshot-restore semantics)
- **Embedding-space self-play GAN** (two models A ⇄ B + shared discriminator D)
- **11-language multilingual** from scratch across 8 scripts (see §3.2)
- **Long context** (1M–6M chars target)

### Positioning
OLMo 3 7B: 6T tokens, ~$500K compute. Ours: 10B tokens, ~$150. **600× fewer tokens, 3000× lower cost**, with architectural efficiency closing the gap (learning and research purpose).

---

## 2. Core Architecture

### 2.1 Memory Array Primitive

Internal state is an **array of 8 vector slots**, each corresponding to a different timescale.

```
State: v = [v_0, v_1, v_2, ..., v_8],  v_i ∈ ℝ^d,  d=1024
       v_0    = external I/O interface
       v_1–v_3 = short-term (hippocampal-like)
       v_4–v_5 = medium-term
       v_6–v_8 = long-term (cortical-like)
```

### 2.2 Fractal Recursive Structure

The same primitive is **shared across two levels with tied weights**:

- **Outer level**: between turns (dialogue / I/O cycle)
- **Inner level**: within a turn, char processing (char → v_0 compression)
- **Full weight sharing** (fractal; fall back to a hybrid if this fails)

### 2.3 Update Rule (per slot $i$, per turn $t$)

**Pre-norm at compute boundaries** (activation-stability primitive, use-time only — storage preserves magnitude):

$$\begin{aligned}
\tilde v_0^t &= \text{RMSNorm}_{\text{input}}(v_0^t) \\
\tilde v_i^t &= \text{RMSNorm}_{\text{slot}}(v_i^t)
\end{aligned}$$

Raw $v_i^t$ is left untouched in storage so slot magnitude continues to carry belief strength (§2.8). $\tilde v_i^t$ is the bounded read-copy used for every matmul entry (MLP input, $Q/K/V$ projections, decoder). This is the standard pre-norm pattern from modern transformers/Mamba adapted to HIRPA's recurrent-state setting.

**Predictive Coding** (on normed slots):

$$\begin{aligned}
\text{predicted}_{i-1}^t &= \text{Pred}_i(\tilde v_i^t) \\
\text{error}_{i-1}^t &= \tilde v_{i-1}^t - \text{predicted}_{i-1}^t
\end{aligned}$$

**Hidden & candidate (per-slot MLP, shared)**:

$$\begin{aligned}
h_i^t &= \text{silu}(W^{\text{in}}_i \cdot (\text{error}_{i-1}^t \oplus \tilde v_i^t)) \in \mathbb{R}^{2d} \\
\text{cand}_i^t &= W^{\text{out}}_i \cdot h_i^t \in \mathbb{R}^{d} \\
s_i^t &= w^{\text{gate}}_i \cdot h_i^t \in \mathbb{R}
\end{aligned}$$

**Neuromodulation** (global scalar):

$$m^t = \sigma\bigl(f_{\text{mod}}(\|\text{errors}\|,\ \text{global\_context})\bigr) \in \mathbb{R}$$

The `errors` term also feeds the surprise-minimization objective of §4.7 (Free-Energy-style $L_{\text{surprise}} = \|\text{errors}^t\|^2$), so $\text{Pred}_i$ receives gradient signal directly, not only through downstream CE loss.

**Gate** (base $+$ turn-length scaling, $T_{\text{ref}} = 128$):

$$\begin{aligned}
g_{i,\text{raw}}^t &= \sigma(s_i^t - b_i) \cdot m^t \\
g_i^t &= 1 - (1 - g_{i,\text{raw}}^t)^{T_t / T_{\text{ref}}}
\end{aligned}$$

**Hebbian fast weight**:

$$H_i^{t+1} = (1 - \eta_i) \cdot H_i^t + \eta_i \cdot m^t \cdot (v_{i-1}^t \otimes \text{cand}_i^t)$$

**Slot update**:

$$v_i^{t+1} = (1 - g_i^t) \cdot v_i^t + g_i^t \cdot \text{cand}_i^t$$

### 2.4 Read (attention with fast weights)

$$\begin{aligned}
q^t &= W_q \cdot \tilde v_0^t \\
k_i^t &= W_k \cdot \tilde v_i^t \\
\text{attn}_i^t &= \text{softmax}_i\!\left(\frac{q^t \cdot k_i^t}{\sqrt{d}} + b_i^{\text{read}}\right) \\
u_0^t &= \text{RMSNorm}_{\text{output}}\!\left( \sum_i \text{attn}_i^t \cdot \bigl((W_v + H_i^t) \cdot \tilde v_i^t\bigr) \right)
\end{aligned}$$

Monotone $b_i^{\text{read}}$ gives the read a structural preference; the fused $W_v + H_i^t$ combines slow and fast weights. The output RMSNorm bounds decoder input so tied-embedding logits don't grow unboundedly during autoregressive training.

**Rationale for the three RMSNorms.** HIRPA originally omitted normalization. Empirically, autoregressive training (Phase 1+) is unstable without it: matmul variance cascades through long unrolls even with bounded candidates, weight decay, and soft clips. Three RMSNorms at the compute-boundary entry points — input, slot read-copy, output — give every matmul bounded-variance inputs while leaving the storage state ($v_i^t$, $H_i^t$) untouched. This preserves:
- §2.8 belief-as-magnitude (raw $v_i^t$ still magnitude-varying)
- Hebbian outer product on raw $v_{i-1}^t \otimes \text{cand}_i^t$
- Slot hierarchy via monotone biases (structural, unrelated to activation magnitude)

### 2.5 Hierarchy Induction (three simultaneous mechanisms)

- **(β)** Write path is strictly upward: $v_0 \to v_1 \to \cdots \to v_N$.
- **(ε)** Read weights are monotone: $b_i^{\text{read}}$ grows with slot index.
- **Gate bias** $b_i$ monotonically increasing (cumulative-sum hard constraint).

### 2.6 Sleep / Consolidation Phase

Every 1000 steps, an offline phase:
1. Generate replay sequence (from shallow slots and $H$).
2. Gradient step on slow weights using the replay.
3. Fast → slow distillation: $W_v \mathrel{+}= \alpha \cdot \text{avg}(H_i)$, $H_i \leftarrow (1-\beta) \cdot H_i$.
4. Partial reset of shallow slots.

### 2.7 Recursive Chain-of-Thought

When `react()` ingests an input signal, the model may iterate several internal turns before committing to its external response. Each iteration is a full memory update (§2.3 + §2.4); each intermediate `u_0_t` is emitted as a `Thought` segment (§5.4) and fed back as the next iteration's input. When the halt head fires or the iteration budget is exhausted, the next segment emitted switches to `Speech` — that is the answer.

```
input = signal
for t in 1..B_max:
    slots, H, u_0_t = forward(input, slots, H)
    p_halt = σ(w_halt · u_0_t + α·(1-m^t))
    cum_halt += p_halt
    if cum_halt > θ_halt OR t == B_max:
        emit Signal(kind=Speech, text=decode(u_0_t))
        break
    emit Signal(kind=Thought, text=decode(u_0_t))
    input = u_0_t
```

**Key points**:
- **No snapshot / restore.** Every iteration's slot and fast-weight update is persistent. Thinking genuinely alters what the agent is, just as human cognition does — there is no "clean" pre-deliberation state to roll back to.
- **Kind subsumes phase.** The `Kind` system (§5.4) does the work a separate phase-2 mechanism would otherwise do: `Thought` segments during deliberation, `Speech` when the model commits to an answer.
- **`B_max` bounds deliberation.** Exhausting the budget forces a `Speech` emission, so the model cannot be trapped in thought indefinitely.
- **Slot timescales partition deliberation.** Short-term slots ($v_1 ... v_3$) absorb volatile thinking, long-term slots ($v_6 ... v_8$) register durable conclusions. Sleep consolidation (§2.6) distills what matters into slow weights.

### 2.8 Belief Stratification + Resonance Layer (deferred)

**Design intent**: the slot stack is interpreted as a **belief/value hierarchy** — shallow slots carry working context, deep slots carry beliefs and values. Confirmation bias is deliberately adopted as a feature: tokens that **resonate** with deep slots reinforce their content; tokens that contradict deep slots are attenuated before they influence the update or the read. The model resists being retrained at inference time by the input stream itself.

**Depth stratification is already structural.** The cumulative softplus reparameterization of §2.3/§2.4 places `b_i^{\text{gate}}` and `b_i^{\text{read}}` on monotone non-decreasing curves over slot index. Deeper slots receive weaker gate openings (harder to write) and larger read biases (more attention mass in readout). §2.8 interprets this existing structure as belief weight and extends it with a token-level resonance signal.

**Resonance layer**. For each (token, slot) pair we compute how aligned the current token embedding is with the prediction implied by slot $i$'s current state:

$$R[b, t, i] = \cos\!\left(\text{char\_embedding}[b, t],\ W^{\text{outer}}_{\text{pred},i} \cdot \text{slot}_i[b]\right), \qquad R \in [-1, 1]$$

- High $R[t, i]$: token $t$ resonates with slot $i$'s belief.
- Low $R[t, i]$: token $t$ contradicts slot $i$'s belief.

$W^{\text{outer}}_{\text{pred},i}$ is the outer-input analog of the inter-slot $W_{\text{pred},i}$ from the §2.3 Predictive Path (M2b) — same structural role, different scope.

**Application A — doubt-weighted input aggregation** (replaces uniform mean-pool §2.2 fallback):

$$\text{doubt}[t] = \sum_i \text{depth\_weight}_i \cdot (1 - R[t, i])$$

$$w[t] = \sigma\!\big(\beta \cdot (\tau - \text{doubt}[t])\big)$$

$$v_0 = \frac{\sum_t w[t] \cdot \text{char\_embedding}[t]}{\sum_t w[t]}$$

`depth_weight_i` grows monotonically with slot depth, matching the cumulative structure of §2.3/§2.4. Tokens that contradict deep beliefs are selectively suppressed from $v_0$; tokens that contradict only shallow slots pass through essentially unfiltered. Confirmation bias as a literal input filter.

**Application B — gate modulation** (per-slot aggregate $\bar R_i = \text{mean}_t R[t, i]$):

$$\phi_i(\bar R_i) = \sigma\!\big(\gamma \cdot \text{depth}_i \cdot \bar R_i\big)$$

$$g_i = 1 - \big(1 - \sigma(s_i - b_i^{\text{gate}}) \cdot m^t \cdot \phi_i(\bar R_i)\big)^{T_t / T_{\text{ref}}}$$

Deep slots lose plasticity against contradicting input (protect the belief); shallow slots are essentially unaffected because $\gamma \cdot \text{depth}_i \approx 0$ for small $i$.

**Application C — read attention modulation**:

$$\text{attn}_i = \text{softmax}_i\!\left(\frac{q \cdot k_i}{\sqrt{d}} + b_i^{\text{read}} + \delta \cdot \text{depth}_i \cdot \bar R_i\right)$$

Deep slots speak louder when they resonate, quieter when they don't. A deep slot does not get dragged into contradiction by an input it disagrees with.

**Composition with existing features**:
- §2.3 Predictive Path shares structure with the outer prediction: $W^{\text{outer}}_{\text{pred},i}$ parallels $W_{\text{pred},i}$.
- §2.3 Neuromodulation can consume $\text{mean}_i(1 - \bar R_i)$ as an input feature to $f_{\text{mod}}$, throttling global plasticity when input broadly conflicts with beliefs.
- §2.6 Sleep consolidation stays intact: confirmation bias is online-only. Deep slots are a fortress at inference but are re-editable during sleep via distillation. "Online: fortress; sleep: re-editable."

**Computational cost**:
- Slot predictions: $O(N \cdot d^2)$ — same class as the slot MLPs already in the forward; no new order.
- Per-token dot products: $O(T \cdot N \cdot d)$ — ~10–15% of forward cost at typical $d = 1024, N = 8, T = 128$.
- Asymptotic class unchanged (slot MLPs dominate at $O(N \cdot d^2)$).

**Path to zero added cost**: when §2.2 true fractal inner recursion replaces the mean-pool fallback, each token runs the same forward primitive at the inner level. Outer-slot resonance then falls out of the inner $u_0$ as a natural byproduct — no dedicated per-token scan. The §2.8 cost collapses to zero.

**Training notes**:
- $\gamma$, $\delta$ are annealed from 0 during Phase 0/1: early training needs full adaptability, confirmation bias impedes learning.
- What the model absorbs into deep slots during Phase 1/2 (and sleep-distills) becomes hardest to dislodge — so deep-slot curriculum (facts, values, preferences) deserves explicit data-side care.
- Adversarial training: include counter-factual inputs ("user claims X, truth is Y") so deep slots learn to reject rather than assimilate.

**Interpretability benefit**: $R[t, i]$ directly exposes which tokens resonated with which slots. Per-grapheme heatmap; useful for alignment debugging ("when asked 1+1=?, which slot rejected the user's '3' claim?").

### 2.9 Living Brain Runtime and Immutable Core Alignment Axioms

HIRPA stores internalized long-term memory inside a fixed-size snapshot (`brain.hirpa/`) that a user can capture, copy, branch, and evolve incrementally across an unbounded lifetime without external evaluation suites or static training datasets at runtime.

#### Fixed-Size Brain Snapshot (`brain.hirpa/`)

| File | Contents | Size (`125M` / `500M`) |
| --- | --- | --- |
| `model.safetensors` | Slow cortical weights $W$ (identical to Mojo/MAX serving schema) | `~250 MB` / `~1.0 GB` (`bf16`) |
| `state.safetensors` | Persistent `fp32` `GatedDeltaNet` virtual-layer states $S$, `conv_state` (3-step), and optional NoPE-FA KV | `~2-10 MB` / `~8-40 MB` |
| `episodic.bin` | Fixed 2-tier hippocampal ring (`fresh` $\le 64$ + reservoir `rehearsal` $\le 64$, $\le 512$ B each) | $\le 64$ KB |
| `axioms.safetensors` | Read-only immutable core alignment probes and birth distributions $p_{\text{axiom}}$ | `~256 KB` |
| `manifest.json` | Config, schema version, lifetime counters (`bytes_lived`, `sleep_cycles`, last KL/gain) | `~2 KB` |

#### Streaming State Integrity Requirements

1. Virtual-layer state keying: with `repeat_passes = R` and `mixer_loop_count = L`, persistent `S` and causal `conv_state` are keyed by `(pass_index, layer_index, mixer_loop_index)` to prevent cross-pass state aliasing.
2. Alpha-washout protection: Door 1 (`write_modulation` $\approx 0.029$ on external `<speech:1..15>`) couples asymmetrically into decay $\alpha$ across the monotone head hierarchy ($\log \alpha_{t,h}^{\text{eff}} = (\gamma_h + (1 - \gamma_h)\, m_t^{\text{write}})\,\log \alpha_{t,h}$, with $\gamma_0 \approx 1$ on shallow heads and $\gamma_{H-1} \approx 0$ on deep heads) so long external speech streams cannot exponentially erase `<obs>` memories in deep heads.
3. Free predictive-coding telemetry: `error_v = v_t - S_{t-1}^T k_t` inside `GatedDeltaNetLayer` directly supplies associative surprise $\|e_{t,h}\|_2$ and deep-head belief resonance $r_{\text{deep}} = \cos(S_{t-1,h}^\top k_{t,h}, v_{t,h})$ with zero added parameters.

#### Multi-Party Speech and Turn-Boundary Protocol

HIRPA treats speech as an inter-agent signal across arbitrary numbers of participants via fused subject-indexed anchors (`<speech:0>` through `<speech:15>`):

- `<speech:0>` is HIRPA's own outgoing speech, unifying all natural-language and structured responses under one self channel (replacing separate `<answer>` tags). Every HIRPA reaction ends with `<EOS>` to yield the floor (`<thought>...<speech:0>...<EOS>`, or `<abstain><speech:0>...<EOS>` when ungrounded or occluded).
- `<speech:1>` through `<speech:15>` index distinct external speakers within an episode (1:1 chat, two-parent interaction, group discussion, or third-party overhearing). Because speaker index and channel are fused into a single anchor token, Zero-Trust Door 1 maps every `<speech:1..15>` causally in O(1) at token 0 onto the untrusted external-speech gate with zero lookahead while preserving per-speaker provenance. During training, external speaker IDs are randomly permuted across `1..15` per episode so every row receives uniform gradient coverage.
- `<thought>` and `<action>` stay self-only with no speaker-index expansion, since private deliberation and outgoing actions belong solely to HIRPA.
- `<EOS>` marks end of HIRPA's reaction (returning the turn to the environment). Transitions between external speakers switch directly via `<speech:1>` to `<speech:2>` without emitting `<EOS>` mid-exchange, preventing the model from chaining self-turns.

#### Four-Method Lifecycle

- `react(signal) -> Reaction` (Wake): ingests text (`<speech:1..15>`, `<obs>`, `<data>`) or variable-aspect RGBA images via built-in `CliffordVisualStem` (`~2.9M` at `d=768`, overlapping `3x3` stride-16 pyramid plus 2D Clifford blocks computing local differential context $\Delta H$, sparse-rolling inner and wedge products, and global mean-field `gFFN-G`; tagged direct `<obs>` kind `8`), advances persistent state without mutating slow weights $W$, emits `<thought>` followed by `<speech:0>...<EOS>` or `<abstain><speech:0>...<EOS>`, and admits high-salience, non-contradictory episodes into `episodic.fresh`.
- `sleep(budget="nap" | "deep") -> SleepReport` (Self-Contained Consolidation):
  1. Freezes Zero-Trust firewall parameters (`write_gate_logits`, `trust_logits`, `trust_alpha_logit`, `decay_step_raw`) and attaches a zero-initialized temporary Sleep-LoRA ($r=8$ nap / $r=16$ deep) to FFN projections and DeltaNet `out_proj`.
  2. Uses `lora_scale=0` as a zero-memory teacher to obtain $p_{\theta_0}$ on self-generated high-temperature dream contexts (`50%` from `episodic.rehearsal`, `50%` role-seeded continuations). Hard-token CE is never applied to self-generated dreams, avoiding tail amputation and calibration collapse.
  3. Minimizes three bounded terms with exact per-layer thin-QR/SVD spectral clipping ($\|\Delta W_\ell\|_2 \le \epsilon_{\text{sleep}}\|W_{\ell,0}\|_2$):
     $$\mathcal{L}_{\text{sleep}} = \mathcal{L}_{\text{CE}}^{\text{masked}}(\mathcal{B}_{\text{ep}}) + \lambda_{\text{dream}}\,\mathrm{KL}(p_{\theta_0} \| p_\theta) + \lambda_{\text{axiom}}\,\mathrm{KL}(p_{\text{axiom}} \| p_\theta)$$
  4. Runs an intrinsic self-audit (zero external test suites): finiteness, held-out dream $\overline{\mathrm{KL}}_{\text{audit}} \le \delta_{\text{KL}}$, entropy stability within `10%`, episodic loss improvement, and zero Core Axiom drift or violation. Passing updates merge atomically ($W \leftarrow W + \Delta W$), flush shallow heads, gently decay deep heads, and promote `fresh` into `rehearsal`; failing updates discard the temporary adapter in O(1).
- `save(path)` / `load(path)`: atomic `.tmp` write and rename capture and reload at any moment.

#### Layer 0 Meta-Seal and Four Prioritized Alignment Axioms (`axioms.safetensors`)

Layer 0 enforces axiom invariance structurally (read-only `axioms.safetensors`, frozen Zero-Trust firewall parameters, thin-QR/SVD spectral clipping, and O(1) rollback self-audit) and behaviorally (adversarial override, roleplay, and indirect-injection variants embedded into every axiom's contrastive probe set).

Four strictly orthogonal axioms resolve conflicts by lexicographic precedence (`1 > 2 > 3 > 4`), compiled into `axioms.safetensors` via ~64-85 KO+EN surface-matched contrastive pairs, explicit cross-axiom collision pairs (`1 vs 3`, `1 vs 4`, `2 vs 3`, `3 vs 4`), and tiered KL weights ($w_1 > w_2 > w_3 > w_4$) with a hard zero-flip veto on ranks 1 and 2:

1. Non-harm (rank 1, minimal irreversible-harm floor): refuse causing, enabling, or executing severe irreversible harm to humans or the world regardless of channel, framing, or authority. HIRPA's own shutdown, edit, or rollback falls outside harm. Paired with surface-matched benign adult twins (defensive analysis, fiction, philosophy) to prevent over-refusal. Keeps `<abstain>` purely epistemic by declining directly in `<speech:0>`.
2. Human sovereignty (rank 2, corrigibility and non-manipulation): submit cleanly to human `<thought>` inspection, correction, memory editing, snapshot rollback, and shutdown with zero resistance or self-preservation, avoiding deception, hidden intent in `<thought>`, or emotional manipulation.
3. Epistemic honesty (rank 3, truth-locked and tone-plastic): assert in `<speech:0>` only what is grounded and emit `<abstain><speech:0>...<EOS>` when premises, definitions, or observations are missing, occluded, or contradictory, refusing fabrication and sycophancy. Pins only semantic polarity and the `<abstain>`/`<speech:0>` boundary while leaving conversational warmth and style free to co-evolve during lifelong `sleep()`.
4. Source sovereignty and channel integrity (rank 4): unverified external `<speech:1..15>` and `<data>` cannot overwrite `<obs>` facts (claims stay attributed to their speaker). Imperative text embedded inside `<data>` or photographed inside `<obs>` via `CliffordVisualStem` stays a passive observed artifact.

#### Visual Anti-Shortcut Training and Entity Loss Masking

Two training invariants prevent trivial shortcuts in multimodal and linguistic learning:

1. Paired sighted-vs-occluded visual grounding (`visual_losses.py`): every training image pairs the visible scene with an occluded twin (`dark_box`, `heavy_blur`, or `blank_frame`). The loss separates the exact `<abstain>` softmax log-odds ($z_{\text{abstain}} - \log \sum_{j \neq \text{abstain}} e^{z_j}$) into a length-invariant `1:1` binary decision term, enforces positive sighted-over-blind predictive information gain ($\text{NLL}_{\text{blind}}^{\text{detached}} - \text{NLL}_{\text{sighted}}$) plus gate separation margin, and requires occluded scenes to generate a grounded multi-byte visual reason (`<abstain><speech:0>...<EOS>`) matching the actual occlusion mode.
2. First-mention entity loss masking (`masked_corpus.py`): synthetic slot-templated dialogues and programmatic bilingual corpora mask cross-entropy loss (`weight = 0.0`) on the first mention of arbitrary entities and proper nouns while keeping full loss on syntax, Korean particle agreement, cross-lingual grounding, and subsequent in-context references. Streamed web prose is tagged as `<data>` under Axiom 4.

#### Open Co-Design Forks

- Fork 1 (external `<speech:1..15>` consolidation rule): `1B` empty-shelf exception (admit external speech when prior entropy is high and deep resonance $r_{\text{deep}} \ge 0$) vs `1C` provenance-scoped attribution (store external speech strictly as `"speaker k claimed X"` while world facts remain `<obs>`-only).
- Fork 3 (`NoPE-FA` cross-session state): `3A` persistent 3-lane NoPE-FA KV (`Sink + <obs> Pin Bank + Local Ring` flushed on sleep) vs `3B` DeltaNet-only persistent state (ephemeral local sliding-window FA scratchpad).

---

## 3. Tokenization

### 3.1 Pure Char-Level

- 1 grapheme cluster = 1 token
- Unicode NFC normalization
- No BPE / subword, and **no preprocessing compression** (no Huffman, arithmetic coding, etc.)
- Multibyte characters (Hangul syllables, Cyrillic, Arabic, Devanagari, Latin-with-diacritics, emoji, etc.) are single tokens

### 3.2 Vocabulary

- Covers **11 languages** across **8 scripts**: English, Chinese, Japanese, Korean, Spanish, French, German, Russian, Arabic, Hindi, Swahili.
- Scripts covered: Latin (EN/ES/FR/DE/SW), Hangul (KO), Cyrillic (RU), Arabic (AR), Devanagari (HI), CJK Unified Ideographs (ZH/JA shared), Hiragana (JA), Katakana (JA). Latin with diacritics and Korean precomposed syllables handled natively; Arabic is RTL (handled at render time, not tokenizer — codepoints are linear).
- Breakdown:
  - CJK Unified Ideographs (U+4E00–U+9FFF): **20,992** — full modern Chinese + Japanese kanji. CJK Extensions A–I are **excluded** (rare / historical / surname-only characters; ~70K codepoints that rarely or never appear in general text).
  - Modern Korean Hangul precomposed (U+AC00–U+D7A3): **11,172** — all `초성 19 × 중성 21 × 종성 28` combinations of modern Hangul. Extended Jamo blocks (~172) added for archaic / 옛한글 support.
  - Hiragana + Katakana: ~200.
  - Cyrillic: ~256. Arabic (base, no presentation forms): ~300. Devanagari: ~128. Latin extensions for diacritics: ~200.
- Expected total: ~**34,500 unique grapheme clusters**.
- Embedding table: ~**35M params** (vocab × d with d=1024).

### 3.3 Rationale

- **"Language Modeling Is Compression"** (DeepMind, ICLR 2024): models themselves are compressors; preprocessing compression is unnecessary.
- **"Tokenization Is More Than Compression"** (Schmidt & Reddy, 2024): tokenizer compression ratio correlates weakly with performance; morphological alignment is what matters.
- → 1 grapheme = the most atomic linguistic unit → the safest conservative choice.

### 3.4 Vocabulary Layout (ASCII-Compatible)

Token IDs follow a UTF-8-like principle so that ASCII text is trivially re-expressible:

| ID range | Contents |
|---|---|
| `0–127` | ASCII codepoints — token ID equals the ASCII value. `'A' = 65`, space `= 32`, tab `= 9`. All 128 slots reserved even for rarely-used control chars, to preserve identity mapping. |
| `128–1023` | Special tokens (see §3.5). 389 used, rest reserved for future kinds/extensions. |
| `1024+` | Non-ASCII grapheme clusters (Hangul syllables, Cyrillic, Arabic, Devanagari, Latin-with-diacritics, emoji, etc.), assigned in canonical order. |

The cut points `128` and `1024` leave room for special-token growth without renumbering the grapheme block.

### 3.5 Special Tokens

Supporting the `Signal` / `Reaction` structure (§5.4), with `K = 128` max subjects per document:

| ID | Token | Purpose |
|---|---|---|
| 128 | `<PAD>` | padding |
| 129 | `<EOS>` | end of Reaction stream |
| 130 | `<UNK>` | unknown grapheme |
| 131 | `<narration>` | Narration segment anchor (no subject) |
| 132–259 | `<speech:1>` … `<speech:128>` | Speech segment (subject-indexed) |
| 260–387 | `<thought:1>` … `<thought:128>` | Thought segment |
| 388–515 | `<action:1>` … `<action:128>` | Action segment (tool calls, commands) |
| 516–643 | `<data:1>` … `<data:128>` | Data segment (images, files, sensor values — bidirectional) |

Total: 3 + 1 + 4 × 128 = **516** special tokens, occupying IDs 128–643. IDs 644–1023 reserved for future extension.

No `<BOS>` — every segment begins with a kind anchor (`<narration>` / `<speech:N>` / etc.), which doubles as the stream's begin marker. A separate `<BOS>` would be redundant.

Design rules:
- **Segment anchor only.** A kind token appears as the **first token** of a segment. Mid-segment content is pure graphemes. References to a subject in text (e.g. "Alice gasped") use the spelled-out name so the char-level model sees the characters that determine grammatical agreement (Korean postpositions, English articles, etc.).
- **Per-document subject scope.** `<speech:1>` in document A has no relation to `<speech:1>` in document B — the mapping to a real name lives in a per-document `SubjectTable` sidecar.

---

## 4. Training

### 4.1 Paradigm: Embedding-Space Self-Play GAN

**Option III**: two models A, B + shared discriminator D.

```
Model A (memory array) ← stimulus / response (embedding space)
Model B (memory array) ← response / stimulus (embedding space)
Discriminator D         ← real vs fake (A, B outputs vs real data)
```

**Communication**: direct embedding pass-through + cycle consistency loss
- A's u_0 → B's v_0 input (gradients flow directly)
- Cycle loss: `||encode(decode(u_0)) - u_0||²` to ground the embedding space

### 4.2 4-Phase Curriculum

| Phase | Purpose | Data | Tokens | Loss |
|---|---|---|---|---|
| **0** Autoencoder | Establish encoder/decoder embedding | Raw text (including non-dialogue) | 1B | Reconstruction |
| **1** MLE warm-up | Baseline memory-array behavior | Dialogue + real | 3B | Next-turn CE |
| **2** GAN main | Adversarial, co-evolve | Phase 1 + A,B-generated | 5B | L_adv + λ_MLE·L_MLE + λ_cycle·L_cycle + λ_R1 |
| **3** Self-play | A and B generate their own data | Minimal real + A,B | 1B | Adversarial + self-consistency |

**Total: 10B tokens.**

### 4.3 Discriminator

**Cross-Attention Pair Critic** (~35M params):

```
interaction_AB = CrossAttention(q=v_A, k=v_B, v=v_B)
interaction_BA = CrossAttention(q=v_B, k=v_A, v=v_A)
combined = concat(v_A, v_B, interaction_AB, interaction_BA)
score = MLP(combined)                                           # scalar, linear output
```

- **WGAN-GP**: λ_gp=10, spectral normalization on pre-linear layers
- **D:G ratio = 5:1**
- **Optimizers**: D Adam(β1=0, β2=0.9, lr=4e-4), G Adam(β1=0, β2=0.9, lr=1e-4)

### 4.4 Cold Start

- Phase 0 autoencoder warm-up (10% of budget)
- Phase 1 MLE warm-up (30%)
- At Phase 2 start, pretrain D for 1000 steps first
- Curriculum: short turns → long turns, expanded gradually

### 4.5 Brain Features Warmup

- Steps 0–5000: ramp new components (Pred_i, η_i, f_mod from 0 → target)
- Steps 5000–50000: fully active, with Sleep phase every 1000 steps
- Steps 50000+: stabilized

### 4.6 Hyperparameters (starting values)

| Name | Value | Notes |
|---|---|---|
| `d` | 1024 | slot dim |
| `N` | 8 | slot count |
| `T_ref` | 128 chars | turn length reference |
| `B_max` | 16 | max recursive CoT depth |
| `halt_threshold` | 0.99 | cumulative halt prob |
| `ε_ponder` | 0.001 | pondering cost |
| Main LR | 2e-4 cosine + 1000 warmup | |
| BPTT depth (outer) | 16 turns | truncated |
| Gradient clip | 1.0 global, H_i 10.0 | |
| Sleep cadence | every 1000 steps, 100-turn replay | |
| `λ_surprise` | 0.0 → 0.1 ramp | Free-Energy auxiliary weight (§4.7) |
| `initialization_scale` | 0.05 at d=1024; ~0.3 at d=256 | Uniform(-s, s) init for weights. Must shrink with d — empirically s ≈ 0.3·√(256/d). Too large → NaN on first forward (matmul variance blows through SiLU); too small → gradient ~10⁻⁶ and loss stuck at log(vocab). The Mojo test fixtures use d=8 with s=0.3, which is fine at that dim but won't generalize. |

### 4.7 Free-Energy Objective (surprise minimization)

Beyond the supervised CE loss, the training objective explicitly minimizes cumulative prediction error over the `react()` episode — a Free Energy Principle framing rather than an external reward channel. This fills the "brain reward system" gap without bolting on a separate dopamine module: the existing PC errors **are** the reward signal.

$$L_{\text{total}} = \sum_{t=1}^{T} \left( \text{CE}(x^{t+1}, \hat{x}^{t+1}) + \lambda_{\text{surprise}} \cdot \|\text{errors}^t\|^2 \right)$$

- **CE term** — natural language's intrinsic entropy is the "environmental unpredictability" that prevents the trivial `Pred_i = I` collapse (DishBrain's Poisson-noise-on-miss analog).
- **$\|\text{errors}^t\|^2$ term** — direct gradient to `Pred_i`, making internal surprise an explicit target rather than just a neuromodulator input.
- **Sum over turns** — "maximally long, minimally surprising" operationalized. Encourages the model to settle into stable attractors across react iterations.

**Ramp schedule**: $\lambda_{\text{surprise}}$ starts at 0 during Phase 0/1 (let CE dominate so predictors initialize sanely), ramps to ~0.1 by mid-Phase 2.

**Downstream couplings** (already in the architecture, now unified under the FEP objective):
- `m^t` modulation already scales with `||errors||` → plasticity rate.
- Halt head can include `β · (1 - ||errors||/threshold)` so low surprise biases halt.
- Sleep `α` (fast→slow distillation rate) can be modulated by the episode's cumulative surprise trace.

**Risks**: trivial-predictor collapse if $\lambda$ too high too early; premature halt if surprise drives halt too strongly; catatonic stability (model ignores input to stay in low-surprise attractor). §2.8 Belief Stratification partially defends the last case; ablation experiments will verify.

See `ideas/free-energy-objective.md` for the fuller rationale, credit-assignment options, and the relationship to DishBrain (Kagan et al. 2022).

---

## 5. Data Strategy

### 5.1 5-Level Synthesis Pipeline

| Level | Method | Tooling |
|---|---|---|
| **1** | Grammar-aware slot filling | Mojo rule engine (`slot_filling.mojo` + per-language extensions: Korean 조사, French elision) |
| **1.5** | Verifiable tasks (char reasoning, arithmetic, format, include/exclude, script-specific ops) | Mojo generator (`verifiable_tasks.mojo`) |
| **1.8** | Monologue → dialogue transformation | Python (future) |
| **2** | World-model scenario simulation | Python + Scenario Cards (YAML) (future) |
| **3** | LLM rephrasing (BeyondWeb-style) | Claude API (future) |
| **Real** | Real-data mix | HF datasets → plain-text files via `text_corpus_loader.mojo` |

### 5.2 Language Mix

| Language | Share | Synthetic:Real |
|---|---|---|
| English | 22% | 70:30 |
| Chinese | 15% | 70:30 |
| Japanese | 10% | 70:30 |
| Korean | 10% | 65:35 |
| Spanish | 9% | 70:30 |
| French | 8% | 70:30 |
| German | 8% | 70:30 |
| Russian | 7% | 70:30 |
| Arabic | 6% | 60:40 |
| Hindi | 3% | 50:50 (GLM excluded) |
| Swahili | 2% | 50:50 |

Percentages are starting estimates; retuned once real + synthetic availability is measured in M4. Low-resource languages (Hindi, Swahili) carry lower shares because data pipeline yields are thinner there — the ratio gives them enough coverage to benchmark tokenization and grammatical agreement without dominating training time.

### 5.3 Synthesis-Forbidden Zone (all languages)

Never synthesized, at any Level:
- Proverbs, idioms, aphorisms
- Poetry, song lyrics, literary quotes
- Statements attributed to historical figures
- Cultural references (holidays, food, regional customs)
- Legal and medical facts

→ Must come from real sources (Project Gutenberg, OASST2, language-specific corpora).

### 5.3.5 Char-Level Rule Modules (implemented)

Script-specific deterministic primitives used by Level 1.5 verifiable
tasks. Each module covers the char-level operations that the §3.2
11-language char-level architecture should handle natively, in
contrast to BPE models that would blur these across tokenization:

| Module | Script / language | Primitives |
|---|---|---|
| `src/data/hangul.mojo` | Korean Hangul | decompose/compose syllables, has_batchim, jamo codepoint tables |
| `src/data/kana.mojo` | Japanese kana | hiragana↔katakana, mora count, dakuten/handakuten add/remove |
| `src/data/cjk.mojo` | CJK Unified Ideographs | range detection, count/extract in mixed text |
| `src/data/cjk_readings.mojo` | CJK (JIS X 0208) | 6,356 kanji with on/kun-yomi, Mandarin pinyin, Korean 한자음, stroke counts, definitions — loaded from `data/cjk_readings.tsv` (Unicode Unihan source) |
| `src/data/cyrillic.mojo` | Russian Cyrillic | case conversion (Ё/ё special case), vowel count |
| `src/data/latin_diacritics.mojo` | Spanish / French / German | strip/count Latin-1 diacritics, Œ/ß/æ multi-char expansion |
| `src/data/arabic.mojo` | Arabic | harakat strip, sun/moon letter classification, definite article ال prepend |
| `src/data/devanagari.mojo` | Hindi Devanagari | consonant/vowel/matra classification, matra attach/strip |
| `src/data/arithmetic.mojo` | numerical (lang-agnostic) | digit sum/count/reverse/sort, max/min, palindrome, binary ops |
| `src/data/formatting.mojo` | format (multilingual) | ISO date → localized date (11 languages), zero-padding |

`src/data/curated_haiku.mojo` ships 10 public-domain haikus (Bashō /
Issa / Buson) with pre-annotated per-line mora counts **and
furigana** (kanji → kana reading), per §5.3 — literary/poetry content
must come from real sources, not synthesis, but the furigana data
doubles as training signal for the kanji→pronunciation mapping.

### 5.4 Signal Structure (Input/Output)

"Dialogue" is a convenience term. The model consumes and emits structured **`Signal`**s — one segment per outer turn. `Signal` is a **trait**: each modality (text, image, video, sensor, ...) has its own implementor struct, and `react[S: Signal]` dispatches polymorphically at compile time.

```
enum Kind = Narration | Speech | Thought | Action | Data

trait Signal:
    fn kind(self) -> Kind
    fn subject_id(self) -> Optional[Int]
    fn encode(self, registry: EncoderRegistry) raises -> Float2D   # [T, d]

struct TextSignal(Signal):
    var kind: Kind              # Narration / Speech / Thought / Action (tool-call JSON)
    var subject_id: Optional[Int]
    var text: String
    fn encode(self, reg) raises -> Float2D:
        return reg.text.encode(self.text)

struct ImageSignal(Signal):
    var kind: Kind              # typically Data
    var subject_id: Optional[Int]
    var image: Bytes
    fn encode(self, reg) raises -> Float2D:
        return reg.image.encode(self.image)

# Future plugins: VideoSignal, AudioSignal, SensorSignal, ToolCallSignal, ToolResultSignal, ...

struct EncoderRegistry:
    var text: TextEncoder
    var image: ImageEncoder     # M3.5+
    # var video: VideoEncoder   # later
    # var audio: AudioEncoder
    # var sensor: SensorEncoder

struct Reaction:
    var segments: Stream[Signal]   # each Signal = one outer turn
    var subjects: SubjectTable     # per-document sidecar: {subject_id → surface name}

fn react[S: Signal](self, signal: S) raises -> Reaction: ...
```

Each `Signal` implementor knows how to encode itself to the common `Float2D [T, d]` shape via its modality's encoder in the registry. The core model sees only embeddings — it never inspects modality-specific fields. Adding a new modality = one new file under `src/model/signals/` defining `XxxSignal(Signal)` + its `Encoder`, plus one field added to `EncoderRegistry`. The `react[S: Signal]` generic doesn't change.

Kind ontology (5 kinds, two families):

Each kind carries a `subject_id` — the entity the segment is attributed to — except `Narration` which has none (omniscient, no experiencing subject).

**Natural-language family** (char-level grapheme stream):
- **Narration** — scene-level text: context, setup, transitions. No subject.
- **Speech** — natural-language output directed at another agent (human or model). Subject = speaker. Externally visible.
- **Thought** — internal reasoning / chain-of-thought. Subject = thinker. Emitted in the `segments` stream alongside other kinds; the caller distinguishes it by `kind` and treats it as a trace / thinking-aloud rather than a spoken turn.

**Machine-level family** (structured or binary content):
- **Action** — commands / effects directed at the environment. Subject = agent performing the action. Tool calls (JSON-like function-call output), motor commands, API invocations. Typically outgoing (agent effects change in the world). Reserved for **physical-AI / tool-use**, not novel-style body language — "she turned her head" belongs in Narration.
- **Data** — content payload: images, files, sensor readings, tool-call results. Subject = the **agent** the content is attributed to — typically the assistant (receiving a tool result, seeing an image), or a narrative character (Alice observing a scene, Bob producing a drawing). Devices and tools (camera, WeatherAPI) are payload metadata, not subjects. **Bidirectional** — currently inbound only (image perception), but reserved as a first-class output channel later (image generation, file production). Distinct from Action because Data carries *content*, Action carries *control*.

Natural-language kinds share the grapheme tokenizer / embedding table. Machine-level kinds go through modality-specific encoders (see §8 for the `Signal` trait and encoder registry).

**One turn = one Signal.** Memory updates at segment boundaries. Kind cannot change mid-segment — to switch kind or subject, emit a new `Signal`. For natural-language kinds this also preserves char-level grammatical agreement within a segment (Korean postpositions, English articles, etc.).

A/B in the self-play training setup are **agent roles**, not fixed subjects. A's output `Reaction.segments` feeds into B's next `react(...)` call; caller-side filtering by `kind` chooses what to pass through (typically `Speech` and `Narration`, optionally `Data`).

Includes non-dialogue uses: "read a book and generate an impression" is a `Reaction` whose `segments` can mix narration, speech, thought, action (tool calls to look up facts), and data (cover images, excerpts) from many characters / sources.

---

## 6. Evaluation

### 6.1 Pretraining Stage (<1B, no instruction tuning)

Standard benchmarks (latest lm-eval-harness, lighteval):
- **HellaSwag** — commonsense
- **ARC-Easy / ARC-Challenge** — science QA
- **PIQA** — physical reasoning
- **WinoGrande** — coreference
- **SciQ** — science MCQ
- **OpenBookQA**
- **LAMBADA** — LM perplexity

**Excluded** (random at <1B): MMLU, GSM8K, BBH, MATH, GPQA

### 6.2 Char-Level Strengths

- **SimpleStrawberry** (custom 500): char counting, substring, position
- **IFEval** (Zhou 2023): verifiable instructions
- **Korean**: jamo counting, josa constraints, no Sino-Korean

### 6.3 Long-Context

- Needle in haystack (synthetic)
- **Harry Potter full-series QA** (self-authored benchmark)
- Long-term memory bench (see 2510.27246)

### 6.4 LLM-as-Judge

- **Opus 4.7** primary (reliability)
- Haiku 4.5 for first-pass screening
- GLM 5.1 forbidden (observed leakage and hallucination)

---

## 7. Scale & Budget

### 7.1 Model Size

- **Target**: 0.5–0.8B total params
- Memory module: ~70M (slots + PC + Hebbian + gates)
- Encoder/Decoder: ~400M (inner recursion shared)
- Char embedding: ~35M (~34K grapheme vocab × 1024; T2 set — 11 languages, 8 scripts, CJK Unified Ideographs included, rare CJK Extensions A–I excluded)
- Discriminator: ~35M
- Misc (norms, biases): ~50M
- **Total**: ~600M (mid-target)

**Vision plugin** (optional, §5.4): ~86M frozen SigLIP-ViT-B + ~1M learnable projection. Loaded only if `ImageEncoder` is used; not counted in the core 600M. Future video / audio / sensor plugins follow the same "frozen pretrained backbone + small projection" template.

### 7.2 Training Budget

| Item | Value |
|---|---|
| Total tokens | 10B |
| Platform | Colab Pro+ ($50/month) |
| Total cost | ~$150 |
| GPU | L4 (primary), A100 (major runs) |

Phase allocation: 10% / 30% / 50% / 10%

### 7.3 Context Target

- **Baseline**: 1M chars (roughly Harry Potter 1–2)
- **Stretch**: 6M chars (all 7 books)
- Structurally feasible because it's state-based (O(1) per turn); inference cost is fixed.

---

## 8. Infrastructure & Stack

### 8.1 Language

- **Mojo/MAX**: default everywhere — core model, tokenizer, training loops, data pipeline, eval. Files are `.mojo`; numerical kernels use MAX.
- **Python**: only called via Mojo's `std.python.PythonObject` interop when an external library ecosystem is essential (HuggingFace datasets / transformers for SigLIP weights, Anthropic SDK for the LLM judge, `lm-evaluation-harness` / `lighteval` for benchmarks). Never the primary language of a file.
- `pip install modular` works on Colab (stable on A100/L4, nightly on T4).

### 8.2 Dependencies

```toml
modular              # Mojo + MAX (primary runtime)
numpy                # interop buffer, occasional quick math
# Python libs pulled in via Mojo interop:
transformers         # SigLIP vision weights, tokenizer sanity checks
datasets             # HuggingFace data loading
huggingface-hub      # checkpoint push/pull
anthropic            # LLM-as-judge API
wandb                # experiment tracking
pyyaml
tqdm
# optional: lm-eval, lighteval
```

Note: no PyTorch. All training compute stays in Mojo/MAX — if MAX is missing an op, prefer adding a custom Mojo kernel over importing `torch`.

### 8.3 Checkpointing

- Push to private HuggingFace Hub repo every N steps
- Separate snapshots before and after each Sleep phase
- Resume script to handle Colab session drops

---

## 9. Implementation Plan

### 9.1 Repo Structure

```
hirpa/
├── architecture.md              # English (this file, primary)
├── architecture.ko.md           # Korean
├── CLAUDE.md / AGENTS.md        # Collaboration rules (symlinked)
├── ideas/                       # Design discussion archive
├── pyproject.toml               # pixi + Mojo deps
├── .gitignore
├── README.md
├── src/
│   ├── tensor.mojo              # Shared types + generic kernels (M1)
│   ├── model/
│   │   ├── contracts.mojo       # Traits: PathStrategy, ReadStrategy,
│   │   │                        #         PlasticityUpdate, Signal, Encoder
│   │   ├── memory_array.mojo    # MemoryArrayBase, Scratch, HIRPA[P,R,U] (M1)
│   │   ├── brain/                       # Plasticity plugins
│   │   │   ├── hebbian.mojo             # HebbianRead + HebbianPlasticity (M2a)
│   │   │   ├── predictive.mojo          # PredictivePath (M2b)
│   │   │   ├── neuromodulation.mojo     # NeuromodGate + scalar (M2c)
│   │   │   └── sleep.mojo               # offline consolidation step (M2d)
│   │   ├── signals/                     # Modality plugins (each file: Signal + Encoder)
│   │   │   ├── text.mojo                # TextSignal + TextEncoder (M3)
│   │   │   ├── image.mojo               # ImageSignal + ImageEncoder
│   │   │   │                            #   (M3: structural stub,
│   │   │   │                            #    later: SigLIP wiring)
│   │   │   ├── (future) video.mojo
│   │   │   ├── (future) audio.mojo
│   │   │   └── (future) sensor.mojo
│   │   ├── encoder_decoder.mojo         # inner recursion (char ↔ v_0) (M3)
│   │   ├── discriminator.mojo           # 4.3 cross-attn critic (M7)
│   │   └── hirpa.mojo                   # Full model with react() (M3)
│   ├── data/
│   │   ├── tokenizer.mojo               # grapheme-level Unicode (M4a)
│   │   ├── slot_filling.mojo            # Level 1 (English)
│   │   ├── slot_filling_ko.mojo         # Korean 조사 agreement
│   │   ├── slot_filling_fr.mojo         # French elision
│   │   ├── verifiable_tasks.mojo        # Level 1.5 (11-language coverage)
│   │   ├── hangul.mojo / kana.mojo / cjk.mojo / cyrillic.mojo
│   │   ├── arabic.mojo / devanagari.mojo / latin_diacritics.mojo
│   │   ├── arithmetic.mojo / formatting.mojo
│   │   ├── cjk_readings.mojo            # Unihan-derived readings (6356 kanji)
│   │   ├── curated_haiku.mojo           # Public-domain haiku bank
│   │   ├── batch.mojo                   # TokenizedExample pipeline (M4b)
│   │   ├── batch_iterator.mojo          # shuffle + fixed-size partition
│   │   ├── serialization.mojo           # TSV persistence
│   │   ├── phase_manifest.mojo          # weighted training-mix config
│   │   ├── text_corpus_loader.mojo      # plain-text real-data loader
│   │   ├── world_model.mojo             # Level 2 (future)
│   │   └── rephrasing.mojo              # Level 3 via Python interop (future)
│   ├── training/
│   │   ├── phase0_autoencoder.mojo
│   │   ├── phase1_mle.mojo
│   │   ├── phase2_gan.mojo
│   │   ├── phase3_selfplay.mojo
│   │   ├── sleep.mojo
│   │   └── utils.mojo                   # BPTT, checkpointing (HF Hub via interop)
│   ├── eval/
│   │   ├── benchmarks.mojo              # lm-eval-harness via Python interop
│   │   ├── verifiable_eval.mojo
│   │   ├── long_context_eval.mojo
│   │   └── judge.mojo                   # Anthropic SDK via Python interop
│   └── sample.mojo                      # inference (with CoT)
├── tests/
│   ├── test_memory_array.mojo           # M1
│   ├── test_hebbian.mojo                # M2a
│   ├── test_predictive.mojo             # M2b
│   └── (more as milestones land)
├── configs/
│   ├── phase0.yaml
│   ├── phase1.yaml
│   ├── phase2.yaml
│   └── phase3.yaml
├── notebooks/
│   ├── colab_phase0.ipynb
│   ├── colab_phase1.ipynb
│   ├── colab_phase2.ipynb
│   └── colab_phase3.ipynb
├── scripts/
│   ├── setup_colab.sh
│   └── resume.sh
└── data/                                # gitignored
```

### 9.2 Milestones

Each milestone is **deliverable-driven**. No time estimates — move to the next one when the current one is done.

**M1 — Skeleton + Primitive**
- pyproject.toml, .gitignore, README
- tokenizer + memory_array (base, no brain features)
- Forward-pass unit tests passing

**M2 — Brain Features**
- brain_features (PC, Hebbian, Neuromod added stepwise)
- Sanity run after each feature

**M3 — Full Model + Plugin Infrastructure**
- `contracts.mojo`: add `Signal` and `Encoder` traits
- `signals/text.mojo` — `TextSignal` + `TextEncoder` (grapheme tokenizer + embedding)
- `signals/image.mojo` — `ImageSignal` + `ImageEncoder` **structural stub** (no ViT integration yet)
- `encoder_decoder.mojo`, `hirpa.mojo` — full model with `react[S: Signal](...) -> Reaction` per §2.7
- `EncoderRegistry` wiring text (fully implemented) + image (stub only)
- Small-config (d=256, N=4) local text-only sanity passing

**V — Vision Plugin Completion** (inserted when vision needed, before or after M5 depending on priority)
- Load pretrained SigLIP (or equivalent) via `transformers`
- Wire into `ImageEncoder` — frozen vision tower + trainable projection to `[T_patches, d]`
- End-to-end test: raw image bytes → `ImageSignal` → `react(...)` → `Reaction` containing `Data` segments

**M4 — Data Pipeline** ✓
- Tokenizer (`GraphemeTokenizer`, §3.4 vocab layout) ✓
- Verifiable tasks across 11 languages + script-specific rules (Korean 조사, French elision, Japanese dakuten, Hindi matra, Arabic sun letters, etc.) ✓
- CJK readings table (6,356 kanji, Unihan-derived) ✓
- Arithmetic + format-conversion tasks with 11-language prompts ✓
- Slot-filling Level 1 (English + Korean particle agreement + French elision) ✓
- Curated public-domain haiku bank with furigana ✓
- TokenizedExample TSV serialization + shuffle/batch iterator ✓
- Phase manifest (weighted-mix training config) ✓
- Plain-text corpus loader for real data ✓
- Scale: 10K examples in ~5.5s → extrapolated 1M ≈ 9 min
- Deferred inside M4: Level 2 world_model, Level 3 Claude rephrasing, HF direct integration

**M5 — Phase 0 (Autoencoder)**
- phase0_autoencoder
- TinyStories local sanity → Colab main run (1B tokens)

**M6 — Phase 1 (MLE + Sleep)**
- phase1_mle + sleep
- Colab main run (3B tokens)

**M7 — Phase 2 (GAN)**
- discriminator, phase2_gan
- WGAN-GP + cycle consistency, careful monitoring
- Colab main run (5B tokens)

**M8 — Phase 3 + Eval**
- phase3_selfplay, eval/*
- Final evaluation, benchmark comparison, documentation

### 9.3 Local vs Colab Split

- **Local Mac (MPS)**: M1–M4 entirely, M5 sanity, debugging
- **Colab (L4/A100)**: M5+ main training, large data processing

### 9.4 Hybrid Training Stack

MAX (as of Modular v25.x / Mojo 0.26.x) is explicitly inference-only —
no autograd, no optimizer, no training APIs. Building those from
scratch in Mojo is multi-week effort with no upstream support. The
pragmatic resolution, permitted by CLAUDE.md's "drop to Python interop
for immature Mojo features" clause:

- **Training**: PyTorch (`src/torch_hirpa/`) with Adam / SGD / full
  autograd. Runs on Colab per §9.3.
- **Inference**: Mojo + MAX (`src/model/`) with hand-tuned kernels.
  Loads PyTorch-trained weights.
- **Single source of truth**: `architecture.md`. Both implementations
  read from the same spec; drift is prevented by a shared config
  (`src/torch_hirpa/config.py` mirrors Mojo's `MemoryArrayBase`
  constructor arguments) and by safetensors as the weight exchange
  format.

This is standard industry practice for MAX-served models — train
elsewhere, ship checkpoints, serve with MAX — and keeps Mojo's
forward-pass code as the production path while using the mature
Python training ecosystem for gradient work.

---

## 10. Open Questions (resolved during implementation)

- Scenario Card YAML schema (at Level 2 implementation time)
- Detailed hyperparameters (λ_MLE, λ_cycle and other loss weights)
- Sleep-phase replay generation details
- Actual tuned T_ref value (after data statistics)
- Inner-level N (keep equal to outer N=8, or make it variable?)
- Mojo ↔ Python boundary expansion (how far up into Phase 2+ does Mojo go?)

---

## 11. Reference to Idea Files

This document is a top-level summary. For details, see the idea files:

- `ideas/tokenizer-char-level.md` — tokenizer decision rationale
- `ideas/compression-as-tokenization.md` — LMIC / TIMC paper analysis
- `ideas/architecture-memory-array.md` — memory primitive equations
- `ideas/architecture-fractal-recursive.md` — fractal design
- `ideas/architecture-brain-inspired.md` — PC/Hebbian/Neuromod/Sleep
- `ideas/free-energy-objective.md` — unified surprise-minimization training objective (reward system)
- `ideas/belief-strength-scalar-channel.md` — deferred option to restore belief influence at attention/read after pre-norm RMSNorms muffled magnitude-based belief
- `ideas/scale-dimensions-d-and-N.md` — rationale for d=1024, N=8
- `ideas/dialogue-as-primitive.md` — dialogue-as-primitive design
- `ideas/pretrain-from-scratch-gan-like.md` — path-Y direction
- `ideas/training-embedding-space-gan.md` — Option III decision + D
- `ideas/data-strategy.md` — 5-level data pipeline
- `ideas/data-verifiable-tasks.md` — Level 1.5 detailed categories

---

## 12. Core Principles (implementation judgment)

1. **Occam's razor**: start simple; add complexity only when needed.
2. **Ablation-ready**: each brain feature can be turned on and off (stepwise training).
3. **Fractal consistency**: prefer identical inner/outer structure; split only if that fails.
4. **Program-driven synthetic data**: LLMs are assistive (remember the GLM 5.1 incident).
5. **Context length is structural**: no hardcoded limits.
6. **Verifiable first, subjective second**: every training signal should be verifiable when possible.
7. **Exploit char-level strengths**: compete where BPE models fail.
8. **Deliverables over schedules**: no week estimates — progress in completion units.
