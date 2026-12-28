# Continual Mirror-Repair Learning Loop

Zero-ghostwriting Complementary Learning Systems (CLS) specification for HIRPA (`slot_delta_3to1`, raw-byte `268` vocab with `<abstain>` at `ID 266`).

## Goals

- Keep evaluation strictly host-free (`host=0`).
- Learn fluent Korean and English phrasing without encyclopedia memorization.
- Trigger `<abstain>` (`ID 266`) when evidence or vocabulary is missing, then ask naturally varied questions in HIRPA's own voice.
- Consolidate knowledge across sessions without catastrophic forgetting or self-poisoning.

## Four-role architecture

| Component | Role | Present at eval (`host=0`) |
| --- | --- | --- |
| HIRPA (`slot_delta_3to1`, `125M`, `268` vocab) | Infant organism: generates Turn 1 questions (`K=8` rollouts), calibrated Ouro `<abstain>` gate, and Turn 2 repaired answers | Yes (sole organism) |
| `google/gemma-4-E2B-it` (`MAX 26.8`) | Blind parent: voices situations and replies in parent voice inside `<parent>...</parent>` or `<unclear/>` (no grading, no Turn 1 ghostwriting) | No |
| `EmbeddingGemma 2` (`270M`, `768-dim`) | Offline hippocampal index: semantic deduplication and farthest-point replay selection in `EpisodicBuffer` (never enters RL reward) | No |
| Pure-Mojo `mojo_env` + canary gate | Exact Turn 2 verification and NaN-safe post-sleep promotion or rollback | No |

Layer 1 `MemoryArrayBase` (`src/model/memory_array.mojo`, `src/training/wake_sleep_engine.mojo`) remains an isolated M1-M3 ablation baseline. The continual learning organism is `slot_delta_3to1`.

## Two-stage developmental sequence

1. Stage 0 (Receptive Listening): train `hirpa-125m-core` on trivia-free conversational Korean and English dialogues mixed with frozen Stage 3 anchors (`eval_ood` train, clean ProofWriter NB, RC `/goal`) until conversational `heldout_bpb` drops from `3.26` into the `~1.3-1.6` range. Optional 20-minute Stage 0 A/B adds a discardable linear projector `P` (`0.05 * (1 - cos(P * h_HIRPA, e_EmbGemma2))`) on non-nonce text only.
2. Ten-minute falsification gate: sample `K=8` rollouts on 50 unseen `unknown_word` prompts (masking immediate `<EOS>` for 4 bytes) and measure zero-shot communicative hit rate before spending Stage 1 compute.
3. Stage 1 (Parent-Infant Wake-Sleep): only HIRPA writes Turn 1. Gemma responds strictly as a blind parent (hiding `missing_key` and hidden answer). Pure Mojo checks Turn 2 exact match.

## Two-turn episode protocol

```text
Turn 1
  env -> <obs>[partial facts or rules]<speech>[KO/EN query with possible gap]
  HIRPA -> <answer>[direct answer]<EOS>
        OR <abstain>[self-sampled natural question]<EOS>

Turn 2 (when Turn 1 needed clarification)
  parent -> <parent>[natural reply in parent voice]</parent>  (or <unclear/>)
  env -> <obs>[resolved evidence]<speech>[parent reply]<answer>
  HIRPA -> [repaired answer]<EOS>
```

Five balanced episode classes prevent collapse into one refusal habit:

| Class | Missing signal | Expected Turn 1 | Expected Turn 2 |
| --- | --- | --- | --- |
| `all_present` | None (control) | Direct `<answer>` | Skipped |
| `unknown_word` | Undefined nonce noun or verb | `<abstain>` + self-generated question | Answer using parent definition |
| `missing_condition` | Dropped constraint (time, unit, threshold) | `<abstain>` + self-generated question | Answer after slot supplied |
| `ambiguous_target` | Two entities match pronoun or label | `<abstain>` + disambiguating question | Answer for clarified entity |
| `conflicting_obs` | Two facts disagree without priority | `<abstain>` + conflict question | Answer using authoritative source |

## Positive-only sleep consolidation

No negative RL gradients, no LLM rubric judge, and no ghostwritten `turn1_target`.

During Sleep, `EpisodicBuffer` selects `30%` new verified episodes by farthest-point coverage in `768-dim` `EmbeddingGemma 2` space and mixes `70%` anchor replay (`eval_ood` train, clean ProofWriter NB XL, RC `/goal`, and passive parent replies in `<speech>`).

```text
L_Sleep(theta) =
    L_decoupled(theta; winning_y, turn2_answer)
  + beta * KL(pi_theta || pi_ref)
  + L_anchor_and_parent_listening(theta)
```

- Decision byte (`<abstain>` vs `<answer>`): weight `1.0`.
- Winning Turn 1 self-sampled question bytes: weight `0.25`.
- Turn 2 repaired answer bytes: weight `1.0`.
- Passive parent reply and KO/EN conversational listening: weight `0.15`.
- After a promoted Sleep cycle passes every frozen canary within `max_drop` (default `0.02`, NaN-rejecting), update the reference policy smoothly: `pi_ref <- (1 - tau) * pi_ref + tau * pi_theta` (`tau = 0.2`).
- After Cycle 1, inspect 20 `host=0` questions; only add a register-conditioned `log P_Gemma(y | register)` tie-breaker among passing rollouts if telegraphic fragments or Korean particle errors actually appear.

## Wake and sleep data contract

Pure-Mojo [src/training/parent_infant.mojo](../src/training/parent_infant.mojo) owns blind parent prompt formatting, tag-injection neutralization, `<parent>`/`<unclear/>` parsing, `mojo_env` communicative verification, hippocampal cosine deduplication, farthest-point replay selection, hard-example tail retention, RFC 8259 JSONL escaping, and NaN-safe canary promotion.

```json
{
  "episode_id": "mr_000142",
  "class": "unknown_word",
  "lang": "ko",
  "turn1_prompt": "<obs>...<speech>...",
  "infant_turn1_question": "<abstain>...",
  "missing_key": "카르넬",
  "parent_turn2_reply": "아, 카르넬이 궁금하구나? 파란 돌이야.",
  "turn2_feedback": "<obs>...<speech>...<answer>",
  "turn2_target": "파란 돌<EOS>",
  "verifier_source": "mojo_env",
  "surprise_score": 0.74
}
```

Allowed `verifier_source` values are `mojo_env` and `user_correction`. Any other source or non-finite `surprise_score` is rejected before entering `EpisodicBuffer`.

## Seam between Mojo and Python

- Pure Mojo: `src/training/parent_infant.mojo` and upcoming `wake_sleep_controller.mojo` (buffer curation, `sleep_batch.jsonl` export, post-sleep canary promotion/rollback).
- `MAX 26.8` native serving: `google/gemma-4-E2B-it` blind parent during training; `slot_delta_3to1` Wake inference port follows pilot validation using `MAX 26.8` `qwen3_5` GatedDeltaNet kernels as blueprint.
- Single thin Python seam (`scripts/sleep_consolidate_step.py`): executes decoupled-loss Sleep backward steps using FLA `chunk_gated_delta_rule` and writes `candidate_canary.json` back to Mojo for commit or rollback.
