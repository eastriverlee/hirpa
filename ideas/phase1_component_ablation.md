# Phase 1 Component Ablation — What's Actually Load-Bearing?

**Status:** Idea / deferred experiment. Not blocking Phase 2.

## Context

Phase 1 landed at eval PPL 4.29 after a 10K-step stable run. During
the path to that result we added several stability measures at
different times. After diagnosing the real NaN cause (pow gradient
divergence on saturated gates), we know *some* of those additions
were symptom attacks that may not have been load-bearing. We keep
most of them on the "defensible general practice" basis, but we
have no empirical evidence for each individually.

## What's currently in the stack

| Component | Commit intent | Evidence of benefit |
|---|---|---|
| `pow` base clamp `1e-6` | Fix the NaN ceiling | **Definitively necessary** (before: NaN by step 2k) |
| Pre-norm RMSNorm `ln_input` / `ln_slot` / `ln_output` | Pre-norm hygiene + stability | None specific — inherited general consensus |
| AdamW `weight_decay=0.1` | Transformer-style regularization | None specific — convention |
| `gradient_clip_global=1.0` (was 0.5) | Cap runaway grads | Standard practice, never observed to fire usefully post-fix |
| `attention_soft_cap=0.0` (was 10.0) | Gemma-2-style cap | **Evidence of marginal benefit** — delayed NaN by ~130 steps; removed from default, kept as knob |

## Proposed ablation runs (deferred)

Each run is 10K steps, fresh start, v2 corpus, same as the baseline
`phase1_fractal_fix` run. Cost per run ≈ $1.5 on Modal A10G.

| Tag | Change vs baseline | Question |
|---|---|---|
| `no_ln_input` | set `ln_input` to frozen 1s | Does input RMSNorm carry weight? |
| `no_ln_slot` | frozen 1s on slot-read norm | Does slot RMSNorm carry weight? |
| `no_ln_output` | frozen 1s on u_0 norm | Does output norm carry weight? |
| `no_all_rmsnorm` | all three frozen | Can we drop pre-norm entirely? |
| `wd_0` | `weight_decay=0` | Is decay doing anything? |
| `gc_0_1` | `gradient_clip_global=0.1` | Tighter clip change PPL? |
| `softcap_10` | reintroduce `attention_soft_cap=10.0` | Any measurable benefit? |

Total ≈ 7 × $1.5 = **$10.50 Modal**.

## When to run

- Before cleaning up the code for Mojo port (§ `docs/mojo_port_plan.md`):
  removing a dead component is cheap, porting a dead component
  wastes a day.
- Before Phase 2 full implementation (§ `docs/phase2_design.md`):
  fewer moving parts in the generator means clearer discriminator
  signal.

Not worth running if we are still actively tuning the base
architecture — every change to `BaseHIRPA.forward` invalidates the
ablation results. Run once the architecture is frozen.

## Why not run now

Current priority is to see if Phase 1 can push below PPL 4 with
more training (warm-start with fresh LR schedule). PPL movement
below 4.0 is more informative than component attribution at 4.29.
If the next run hits PPL ~3, we have a better reference point for
any ablation — smaller-effect components become visible against a
lower-noise baseline.

## Related

- `docs/phase1_sample_spectrum.md` — current output quality
- `docs/mojo_port_plan.md` — what gets ported depends on what
  survives ablation
- `docs/phase2_design.md` § "Honest risks" #5 — the note that
  "Phase 1 foundation may be too weak" is relevant here: component
  attribution helps clarify how weak the foundation is, vs how
  under-trained it is.
