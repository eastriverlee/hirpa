# Phase 2 Design — Embedding-Space Self-Play GAN

Complement to `architecture.md` §4.1–§4.3. Translates the spec-level
paradigm into a concrete implementation plan that takes the lessons
from Phase 1 (PPL 5.37, NaN ceiling, schema-following absent) into
account rather than pretending Phase 1 is "done".

## 1. Goals and non-goals

**Goal.** Two HIRPA checkpoints (`Model A`, `Model B`) co-evolve via a
shared discriminator `D`. Each model is conditioned on the other's
output embedding (`u_0`), so the pair form a dialogue whose turns
gradients flow through without detokenization. `D` judges whether
`(a_embedding, b_embedding)` came from a real conversational pair or
from the generators.

**Non-goals.**
- Replacing Phase 1 MLE training. Phase 2 starts from Phase 1
  weights and keeps a `λ_MLE` term in the loss (§4.2 table).
- Instruction tuning. Phase 3 handles that.
- Producing a production model. This is research: validate that the
  adversarial signal produces distributional shifts that MLE alone
  does not.

## 2. Architecture

### 2.1 Generator pair

Two separate `FractalHIRPA` instances (same config as Phase 1: `d=1024`,
`N=8`, `chunk_size=8`). At each conversational turn:

```
t=0: A(v_0_real, slots_A_0) → u_0_A_0, slots_A_1
t=1: B(u_0_A_0, slots_B_0) → u_0_B_1, slots_B_1
t=2: A(u_0_B_1, slots_A_1) → u_0_A_2, slots_A_2
...
```

Slots chain across turns within a conversation (this is the
long-range memory property). Both models see each other's `u_0`
directly — no tokenize / detokenize step, so gradients flow from
`D`'s verdict all the way back through both generators.

### 2.2 Discriminator — cross-attention pair critic

Per `architecture.md` §4.3:

```
interaction_AB = CrossAttention(q=v_A, k=v_B, v=v_B)  # A attends to B
interaction_BA = CrossAttention(q=v_B, k=v_A, v=v_A)  # B attends to A
combined = concat(v_A, v_B, interaction_AB, interaction_BA)  # [B, 4d]
score = MLP(combined)                                         # [B, 1]
```

~35M parameters. Single multi-head attention block per direction;
the head count defaults to 8 (match N). `v_A`, `v_B` are the
chunk-decoded `u_0` pairs from a conversational window of `T` turns
— flatten to `[B, T, d]` then stack.

**Why this shape (not token-level D).** We evaluate
*interactions*, not individual utterances. Two utterances can each
be grammatical yet their joint distribution be artificial (e.g.
wrong turn-taking, inconsistent topic). Cross-attention lets `D`
see both sides simultaneously.

**Normalization.** Pre-norm RMSNorm at every boundary (same pattern
that stabilized Phase 1). Spectral norm on the pre-score linear
layer — WGAN-GP convention.

### 2.3 Loss

```
L_D    =  E[D(fake)]                       - E[D(real)] + λ_gp·GP
L_G    = -E[D(generator_output_pairs)] + λ_MLE·L_MLE + λ_cycle·L_cycle
```

Term semantics:
- `L_adv` — Wasserstein-GAN with gradient penalty (Gulrajani et al.).
- `L_MLE` — Next-chunk CE against real data. **Load-bearing**: this
  is what prevents catastrophic forgetting of Phase 1's language
  structure. Phase 1 taught "this is English". Phase 2 adversarial
  alone would drift toward whatever distribution fools D best.
- `L_cycle` — `‖encode(decode(u_0)) − u_0‖²`. Keeps the `u_0` embedding
  space pinned to actual text; without this the generators can drift
  into "adversarial noise" vectors that D can't distinguish from real
  but that decode to gibberish.

Recommended starting weights: `λ_gp=10, λ_MLE=0.5, λ_cycle=0.1,
D:G training ratio = 5:1`.

### 2.4 Optimizers

Both `Adam(β1=0, β2=0.9)` per WGAN convention:
- D: LR `4e-4`
- G (each of A, B): LR `1e-4`

Lower than usual because our Phase 1 NaN ceiling showed the fractal
model needs gentle updates. Gradient clip global 0.5 (inherit Phase 1
config).

## 3. Training schedule

### 3.1 Warm-up sequence (order matters)

1. **Load Phase 1 weights** into both A and B (identical
   initialization). They diverge via the adversarial signal itself
   plus random-turn-order batching.
2. **D warm-up**, 1000 steps, G frozen. D learns to tell real
   dialogue from real monologue or random-pair noise. Prevents D
   from being useless at step 0.
3. **Joint training**, up to max_steps. Per the `D:G=5:1` rule: 5
   D steps then 1 G step.

### 3.2 Curriculum over turn count

Start with `T=2` (one A turn, one B turn). After 2k joint steps,
increase to `T=4`. After another 2k, `T=8`. Long dialogues are
harder for both G and D; stability requires ramping.

### 3.3 NaN contingency

Phase 1 taught us the model NaNs around the 2k–8k step mark. For
Phase 2:
- Inherit the rollback harness (`max_rollback_attempts=20`,
  scheduler state saved, stale-last-good rejection).
- Add a second "D-only" fallback: if G explodes, freeze G's weights
  to last_good and train only D for 500 steps before unfreezing.
- Explicit NaN checkpoint tripwire: if `L_MLE` alone (without
  adversarial) goes above 3× its Phase 1 value, abort.

## 4. Data

### 4.1 Real-dialogue bootstrap

Phase 2 needs **actual dialogues** as the `real` distribution for D.
Sources:
- Existing verifiable-task corpus (Q/A pairs already have
  two-turn structure).
- TinyStories has embedded dialogue ("..." said X) — parseable by
  regex to `(utterance, response)` pairs; lossy but plentiful.
- OpenSubtitles / tatoeba / MultiWOZ — real conversational data,
  larger download.

Store as JSONL: `{"turns": [{"speaker": "A", "text": "..."}, ...]}`.
`src/torch_hirpa/dialogue_dataset.py` yields teacher-forced turn
pairs for the D warm-up and the MLE term.

### 4.2 Generator-produced fake pairs

During joint training, each batch contains:
- `B_real` real dialogue windows.
- `B_fake` sampled from A↔B inference at current weights (no grad
  on D through the sample, standard WGAN detach).

`B_real == B_fake` balanced.

## 5. Infrastructure

### 5.1 Files to add

- `src/torch_hirpa/discriminator.py` — `CrossAttentionPairCritic`
  class, ~150 lines.
- `src/torch_hirpa/dialogue_dataset.py` — JSONL reader, turn-pair
  yielder, collate that stacks to `[B, T, chunk_size]`.
- `src/torch_hirpa/phase2_training_step.py` — `wgan_step`,
  `generator_step`, orchestration.
- `scripts/train_phase2.py` — CLI.
- `scripts/modal_train_phase2.py` — Modal wrapper.

### 5.2 Files to reuse

- `src/torch_hirpa/fractal.py` — `FractalHIRPA` unchanged.
- `src/torch_hirpa/checkpoint.py` — extend save/load to handle
  `(model_A, model_B, discriminator, embedding)`.
- `src/torch_hirpa/training_step.py` — `build_optimizer` reusable,
  rollback harness portable.

## 6. Metrics and stopping

Track every 250 steps:
- `L_MLE` on held-out real dialogue. Must not regress from Phase 1
  plateau by more than 10%.
- `L_adv` trajectory for G and D. Healthy shape: oscillate, both
  trending toward balance.
- Qualitative: sample one conversation at temperature 0.7, log the
  text. Human reads periodically for sanity.

Stop criteria:
- Either G or D loss diverges > 10× initial.
- `L_MLE` regression > 20% from Phase 1.
- 20 hours Modal compute budget hit.

## 7. Honest risks

1. **Phase 1 NaN ceiling is a hard architectural limit.** Phase 2
   compounds instability — both G's now chained + D's gradient path.
   Likely outcome: NaN ceiling falls sooner, not later.
2. **Mode collapse.** A and B converge to one canned "safe"
   conversation. Classic GAN failure mode; addressed by cycle loss
   and MLE regularization but not guaranteed.
3. **D gets too strong too fast.** 35M parameters against ~50M
   generators means D can win decisively before G learns anything.
   The `D:G=5:1` rule can swing either way; monitor.
4. **Compute budget.** At 20 hours A100 ≈ $50 Modal credits, we
   can run 1–2 full phase-2 attempts. Not enough for meaningful
   ablation.
5. **Phase 1 foundation too weak.** We start from PPL 5.37 babble.
   Adversarial signal on top of babble may just produce more
   exotic babble. May need Phase 1 stability fix *before* Phase 2
   is worth trying at all.

## 8. Minimum viable first experiment (if we proceed)

Before building the full pair-critic / A↔B / cycle stack:

1. **D-only sanity pass.** Train D alone on (real dialogue) vs
   (MLE generator samples from Phase 1 checkpoint). Does D reach
   > 70% accuracy in 1000 steps? If no, D architecture is off.
2. **Single-G WGAN**, no A↔B chaining. Phase 1 HIRPA's `u_0` as
   the sole generator, D as critic, adversarial + MLE only.
   Measures whether adversarial signal moves our model at all.

These are 1–2 days of work and ~$10 Modal. If they fail, the pair-
critic design is moot; we go back to Phase 1 stability or a
different direction.

## 9. Decision gates

Before committing to full Phase 2 implementation (~1 week effort):

**Gate 1 — Phase 1 stability.** Is the NaN ceiling addressed or
at least characterized? If NaN at 1.7k–8k persists, Phase 2 will
inherit it.

**Gate 2 — D sanity.** Does the minimum D-only pass (§8) work?

**Gate 3 — Compute. ** $50+ Modal budget allocated, A100 hours
confirmed.

If any gate fails: park Phase 2, return to Phase 1 architecture
fixes or Mojo porting.
