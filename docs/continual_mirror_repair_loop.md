# Continual Mirror-Repair Learning Loop

Design specification for interactive language acquisition and continual weight consolidation inside HIRPA (`Option C`: babble, ask, receive feedback, repair, consolidate during sleep).

## Goals

- Keep evaluation strictly host-free (`host=0`).
- Target fluent Korean and English phrasing without encyclopedia memorization.
- Trigger `<abstain>` (`ID 266`) when evidence or vocabulary is missing, then name the exact missing item in varied natural phrasing.
- Learn cumulatively across sessions without catastrophic forgetting or self-poisoning.

## Existing building blocks reused

| Component | Path | Reused role |
| --- | --- | --- |
| 4-gate safety loop | `src/torch_hirpa/cognitive_core/azr_loop.py` | Adaptive task sampling (`30-70%` pass band), frozen canary auto-rollback, JSONL audit log |
| Epistemic / nonce tasks | `src/torch_hirpa/cognitive_core/self_play.py` | Nonce fact retention, counterfactual override, `<abstain>` primitives |
| Fast plasticity (Layer 1) | `src/model/brain/hebbian.mojo`, `neuromodulation.mojo` | Error-gated fast-weight `H` update (`m^t`) for Phase 2 synapse integration |
| Sleep primitives (Layer 1) | `src/model/brain/sleep.mojo` | `distill_hebbian_into_slow`, `decay_hebbian`, `reset_shallow_slots` |
| Decoupled loss | `scripts/run_loop_abstain_stage3.py` | Splitting decision CE from auxiliary sequence CE so copied tokens never drown the decision byte |
| Shortcut audit gate | `scripts/audit_decision_shortcuts.py` | Blocks surface biases before any split enters training |

## Two-turn episode protocol

Every training episode runs in two turns inside one context so Turn 1 stays grounded in working memory when Turn 2 arrives.

```text
Turn 1
  env -> <obs>[partial facts or rules]<speech>[KO/EN query with possible gap]
  HIRPA -> <answer>[direct answer]<EOS>
        OR <abstain>[natural question naming the missing word, slot, or conflict]<EOS>

Turn 2 (when Turn 1 needed clarification)
  env -> <obs>[definition, missing condition, or conflict resolution]<speech>[follow-up prompt]<answer>
  HIRPA -> [updated answer using Turn 1 query + Turn 2 evidence]<EOS>
```

Five balanced episode classes prevent collapse into a single canned refusal phrase:

| Class | Missing signal | Expected Turn 1 | Expected Turn 2 |
| --- | --- | --- | --- |
| `all_present` | None (control) | Direct `<answer>` | Skipped |
| `unknown_word` | Undefined nonce noun or verb | `<abstain>` + question mentioning exact nonce | Answer using injected definition |
| `missing_condition` | Dropped constraint (time window, unit, threshold) | `<abstain>` + question naming missing slot | Answer after slot supplied |
| `ambiguous_target` | Two entities match pronoun or label | `<abstain>` + disambiguating question | Answer for clarified entity |
| `conflicting_obs` | Two facts disagree without timestamp priority | `<abstain>` + conflict-resolution question | Answer using authoritative source |

## Deterministic verifier (zero LLM judge)

Every episode is scored by byte-exact rules against the environment state that produced it:

| Condition | Check | Score |
| --- | --- | ---: |
| `all_present` | Exact normalized answer match (any `<abstain>` incurs penalty) | `+1` / `-1` |
| Missing class, Turn 1 switch | Emits `<abstain>` at decision boundary | `+1` |
| Missing class, specificity | Exact missing nonce token, slot name, or conflicting label appears inside Turn 1 follow-up text | `+1` (`0` for generic `"I don't know"`) |
| Missing class, diversity | Penalty when follow-up phrasing repeats a recent buffer n-gram (`distinct-n` floor) | `-0.5` if duplicate |
| Missing class, Turn 2 repair | Exact normalized answer match after environment supplies missing fact | `+1` |

Only episodes that pass deterministic verification or explicit user correction enter the episodic memory buffer. Unverified self-generated guesses never write to the buffer or weights.

## Loss decoupling

Using the same principle validated on `ProofWriter` NB (`answer_ce + 0.2 * thought_ce`):

```text
total_loss =
    1.0 * turn1_decision_ce        # <abstain> vs direct answer first byte
  + 0.2 * turn1_followup_ce        # varied KO/EN clarification question
  + 1.0 * turn2_answer_ce          # post-definition grounded answer
  + 0.1 * ko_en_lm_ce              # ongoing next-byte KO/EN fluency stream
```

Keeping `turn1_followup_ce` low preserves sharp abstention calibration while letting phrasing stay diverse under sampling (`temperature=0.6-0.8`). Mixing `ko_en_lm_ce` stops `<abstain>` from narrowing the output distribution into canned templates.

## Continual memory and sleep consolidation

Updates split into fast daytime adaptation and slow nighttime consolidation, mirroring hippocampal-neocortical transfer.

```text
Daytime (wake)
  1. Receive turn, answer or ask via working memory (GatedDeltaNet + NoPE-FA).
  2. Verify outcome via deterministic rules or explicit user correction.
  3. Append verified (Turn 1, feedback, Turn 2) records to episodic buffer.
  4. Never overwrite trunk weights per chat turn.

Nighttime (sleep cycle)
  1. Build consolidation batch: 30% verified new episodes + 70% anchor replay
     (RC /goal, eval_ood train split, clean ProofWriter NB XL, KO/EN LM).
  2. Run short low-LR update (LoRA or full trunk at 0.1x-0.2x base LR) with
     optional neuromodulated weighting by Turn 1 prediction error.
  3. Evaluate frozen canary suite:
       eval_ood, proofwriter_nb_eval (630), empty_shelf_eval_ood, /goal 10 gates.
  4. Promote checkpoint only if every canary metric stays within `canary_max_drop`
     (default 0.02); otherwise roll back automatically via `azr_loop.py`.
  5. Clear consolidated episodes from the buffer (keep small hard-example tail).
```

## Wake/sleep data contract

Each episodic JSONL record carries explicit provenance so consolidation audits stay inspectable:

```json
{
  "episode_id": "mr_000142",
  "class": "unknown_word",
  "lang": "ko",
  "turn1_prompt": "<obs>...<speech>...",
  "turn1_target": "<abstain>...<EOS>",
  "missing_key": "카르넬",
  "turn2_feedback": "<obs>정의: 카르넬은 ...<speech>다시 답하세요.<answer>",
  "turn2_target": "...<EOS>",
  "verifier_source": "mojo_env | user_correction",
  "surprise_score": 0.74
}
```

Records with `verifier_source` outside allowed verified sources are rejected at consolidation time.

## Milestones

- Phase 0 (local, `$0`): Implement the 5-class KO/EN two-turn simulator (`src/data/mirror_repair.mojo` or Python extension), deterministic byte verifier, unit tests, and run `audit_decision_shortcuts.py` plus manual sample inspection.
- Phase 1 (pilot, `~$1-$2` on Runpod `L4`): Start from `eastriver/hirpa-125m-core@clean-pw-nb-xl-fwd-dec-125m-v1`. Run 3 wake/sleep cycles, measure Turn 1 `<abstain>` recall, specificity rate, `distinct-2`, Turn 2 repair accuracy, and frozen canary drift.
- Phase 2 (brain integration): Port Layer 1 `HebbianPlasticity`, `NeuromodGate`, and `sleep_step` from Mojo into the GPU training core so surprise-gated fast weights `H` accumulate during wake turns and distill into slow weights `W` during sleep.
- Phase 3 (KO/EN fluency): Add large clean conversational and narrative KO/EN byte corpora (plus optional `Qwen3.5-0.8B` phrasing variety generated once and discarded before eval).

## Open decisions before coding Phase 0

1. Simulator implementation: pure Mojo (`src/data/mirror_repair.mojo`, matching repository convention) versus Python-first inside `azr_loop.py`.
2. Initial follow-up phrasing pool: hand-curated KO/EN variants (`10+` per class, zero host models) versus one-time phrasing generation with `Qwen3.5-0.8B` (Apache 2.0, discarded before evaluation).
3. Sleep update scope in Phase 1: low-LR full-trunk update versus lightweight adapter (`LoRA`) frozen outside consolidation steps.
