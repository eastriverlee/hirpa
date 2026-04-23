# Phase 1 Sample Spectrum (PPL ~5.4)

Snapshots of what the best Phase 1 Fractal HIRPA checkpoint produces.
Captured on 2026-04-23 from `phase1_fractal_openrouter/last_good`
(step 7750, eval PPL 5.37 on the v1 openrouter mixed corpus —
prose + dictionary + verifiable tasks at weight ratio 3:2:3) and
`phase1_fractal_v2/last_good` (step 1750, PPL 5.99 on the v2
continuation-Q/A corpus). Both use architecture defaults:
`d=1024, N=8, K=8, chunks_per_window=8, separate outer/inner cores`.

All samples use the OpenRouter-style `sample_from_checkpoint` Modal
function (`scripts/modal_train_phase1_fractal.py::sample`).

---

## Checkpoint A — v1 (PPL 5.37, 7750 steps)

Training corpus: `corpus/phase1_openrouter.txt` — raw prose
(TinyStories) + schema-wrapped dictionary + schema-wrapped
verifiable tasks.

### Prose continuation (temperature 0.8)

> **Prompt**: `Once upon a time there was a little girl named`
>
> **Output**: `little f could monser to said, tso his indy to aher
> foreis mom sork and fullow ne did flas cat. it coortt the piuping
> thk saw a outher f frow fole list They fro`

Observations: TinyStories vocabulary surfaces (`mom`, `cat`, `saw`,
`said`, `They`). Word boundaries bleed across chunk edges (`monser`,
`fullow`, `coortt`). Not yet reading as English.

### Prose continuation (temperature 0.5)

> **Prompt**: `The cat sat on the mat and`
>
> **Output**: `the too friends the smaed to thhe park. had a wbig
> hogend said, was fri could a and thaw a big ut of thbear ande the
> biound it ing his hat the ray and they now`

Observations: Short English tokens recur (`friends`, `park`, `said`,
`big`, `bear`). Still char-glue artefacts (`smaed`, `thhe`, `wbig`,
`thbear`).

### Q/A free-form (temperature 0.4)

> **Prompt**: `Q: What is the opposite of happy?`
>
> **Output**: ` shower t had tohe to plit was hor the athe parkre
> happy. The li`

Observations: Model ignores Q/A framing and continues as prose. The
token `happy` from the prompt leaks into the completion (`are
happy.`). No semantic answer — v1 corpus had schema-wrapped dict
but the input mode ('raw prose' was majority) trained the model to
respond to any text with more prose.

### Schema-conditioned arithmetic (temperature 0.2, top-k 5)

> **Prompt**:
> ```
> <schema>{"type":"object","properties":{"answer":{"type":"integer"}}}</schema>
> Q: What is 2 plus 3?
> A:
> ```
>
> **Output**: `and a maertingled the bier with e was a a to the`

Observations: Completely fails. No JSON, no `{`, no integer. Model
treats schema block as text to skip past. Schema conditioning is
not learned at this scale/stage.

### TinyStories names (temperature 0.7)

> **Prompt**: `Lily and Tom went to the`
>
> **Output**: ` a big nome. Spo he gardought dind to pleethins and
> for the spothe decie the olith a bi loved tack and cat the ous
> and his the er chose the frond said,rean andd, a bute fun th teee
> hae play w`

Observations: TinyStories-specific proper nouns (Lily, Tom) trigger
the most prose-like continuation. Genre markers (`play`, `fun`,
`loved`, `cat`) appear. Grammar absent.

---

## Checkpoint B — v2 (PPL 5.99, 1750 steps)

Training corpus: `corpus/phase1_v2.txt` — every line is Q/A format
(prose as `Q: Continue the text: ...\nA: ...`).

### Q/A continuation (temperature 0.6)

> **Prompt**: `Q: Continue the text: "The dog ran to the park and"\nA:`
>
> **Output**: `all the very moar toy tlidn't sly down ing to tthe
> playou lokent was an to themed other to flieto that the bir the
> too kent wh`

Observations: Outputs after `A:` as expected (doesn't echo the Q
back, unlike v1 on schema prompts). English fragments visible but
fewer complete words than v1 — earlier training stage.

### Dictionary schema (temperature 0.3)

> **Prompt**:
> ```
> <schema>{"type":"object","properties":{"answer":{"type":"string"}}}</schema>
> Q: Name the word: very large animal with trunk
> A:
> ```
>
> **Output**: `e the ary said, and said the bar the pare and sa`

Observations: Same failure as v1 — schema ignored, no JSON. v2 was
only at 1750 steps so it had less exposure than v1's 7750; not a
format-learning advantage yet.

---

## Comparison summary

| Capability | v1 (7750 steps) | v2 (1750 steps) |
|---|---|---|
| Character-level coherence | partial | weaker |
| Frequent English words | yes (said/the/was/big/cat/park/friends) | partial (the/to/was/said) |
| Proper-noun pattern | yes (capitalized names surface) | weaker |
| Q/A format recognition | poor — reverts to prose | slightly better |
| Schema following (`A: {...}`) | no | no |
| Named-entity completion | no | no |
| Multilingual | not tested meaningfully | not tested meaningfully |

Both checkpoints sit in what scaling-law literature calls the
**babble → proto-language transition**. Per-character entropy is
well below random (log₂(34500) = 15.07 bits → PPL 5.37 ≈ 2.43
bits/char ≈ 6x below random), so the model clearly compresses its
training distribution, but global grammar and semantics have not
emerged.

## What we cannot conclude yet

- Whether HIRPA specifically will scale past this plateau, or
  whether the NaN ceiling at 2k–8k steps is a hard architectural
  limit.
- Whether the schema-conditioned output failure is "not enough
  training" vs "chunk-parallel inner decoder cannot track schema
  constraints at all".
- Whether the multilingual side (Korean, Japanese, Cyrillic) learns
  at all given how little data each gets in the current mix.

## What we *can* conclude

- The fractal architecture (outer chunk recurrence + inner
  char autoregression) trains stably enough to drop cross-entropy
  from 10+ to ~1.6 nats/token — real learning is happening.
- Data mix affects results: v1's prose-majority raw text gave
  better prose continuation than v2's Q/A-unified corpus at
  comparable step counts (even if v2's PPL is not far off).
- Checkpointing + rollback + warm-start infrastructure is in
  place and works; the remaining blocker is the architectural
  instability, not the training harness.

## Next-step hooks (when we return)

- Add QK-normalization inside the attention read so Q·K/√d stays
  bounded when attention weights become peaky; this is the single
  most common Transformer-era fix that we have not yet tried.
- Re-run with `bf16` autocast vs `fp32` difference ablation;
  Modal A10G defaults may affect which tensor ops explode.
- Much longer training (50k–100k steps) is off the table until
  the NaN ceiling is addressed.
