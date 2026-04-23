# Phase 1 Sample Spectrum (PPL 4.29)

Snapshots of what the best Phase 1 Fractal HIRPA checkpoint produces.
Current best: `phase1_fractal_fix/scratch/final` — 10000 steps
completed with zero NaN rollbacks, eval PPL 4.29. Earlier checkpoints
(`phase1_fractal_openrouter/last_good` at 7750 PPL 5.37 and
`phase1_fractal_v2/last_good` at 1750 PPL 5.99) are retained for
regression checks.

All use architecture defaults:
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

---

## Checkpoint C — pow-clamp fix (PPL 4.29, 10000 steps)

Training corpus: `corpus/phase1_v2.txt` (same as Checkpoint B).
Architecture change vs A/B: `torch.clamp(1-raw_gate, min=1e-6)`
before the pow in `_compute_gate` — this is what made a clean 10K
run possible. See `diagnose_nan*` scripts for the diagnostic trail
that localized the bug.

### Prose continuation (temperature 0.7, top-k 30)

> **Prompt**: `Once upon a time there was a little girl named`
>
> **Output**: ` named Fvery to was a bill to thermin. Tand put id,
> Lentey playe because to eat  told tohe cat wher toy. The cather
> ball toyed t bird rahad put he were The bird`

Observations: named-entity attempt (`Fvery`, `Lentey` — invented
proper nouns matching TinyStories style), more recognizable words
than earlier checkpoints (`play`, `eat`, `told`, `said`, `cat`,
`ball`, `toy`, `bird`), subject-verb fragments (`The bird`,
`The cather`), prompt word bleeding (`named` repeated).

### Q/A continuation (temperature 0.6, top-k 30)

> **Prompt**: `Q: Continue the text: "The dog ran to"\nA:`
>
> **Output**: `: her mocat to the hore. The birmom was ld be boabig
> wasy and rag sat anble. The with a The very and saiher mom ade a
> fr She kne`

Observations: model stays in `A:` mode (no echoing the Q), which is
v2-format learning. Still produces babble at the word level.

### Schema-conditioned dictionary (temperature 0.3, top-k 10)

> **Prompt**:
> ```
> <schema>{"type":"object","properties":{"answer":{"type":"string"}}}</schema>
> Q: Name the word: small furry pet that meows
> A:
> ```
>
> **Output**: `he tersi there w more thhe word: be the and a sm`

Observations: schema ignored, no JSON in output. Structured-output
capability still not learned at this scale — aligned with our design
doc's note that schema-following needs either larger model or
explicit masked-loss training.

### Verdict on C vs A vs B

- Vocabulary richness has grown visibly — TinyStories' common nouns
  and verbs surface in a character sequence that is closer to
  English-shaped.
- Sentence structure is still rudimentary.
- Schema compliance remains absent.
- Proper-noun invention pattern is new (v1 did not do this).

Quantitatively, 5.37 → 5.99 → 4.29 is a 20% cross-entropy reduction
over the `fix` run vs the prior best. The practical gain is
meaningful per-token but has not crossed into sentence-level
fluency (that threshold is roughly PPL 2.5–3).

---

## Comparison summary

| Capability | v1 (7750, PPL 5.37) | v2 (1750, PPL 5.99) | fix (10000, PPL 4.29) |
|---|---|---|---|
| Character-level coherence | partial | weaker | **better** |
| Frequent English words | said/the/was/big/cat/park/friends | the/to/was/said | + play/eat/told/toy/ball/bird |
| Proper-noun pattern | capitalized names surface | weaker | **invents new names (Fvery, Lentey)** |
| Q/A format recognition | poor — reverts to prose | slightly better | **stays in `A:` mode** |
| Schema following (`A: {...}`) | no | no | no |
| Named-entity completion | no | no | no |
| Multilingual | not tested meaningfully | not tested meaningfully | not tested meaningfully |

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

- NaN ceiling **broken** (pow-clamp fix); long training is now viable.
- Tried and did not help: QK soft-cap (marginal), Gemma-2-style
  attention logit cap (marginal). Those were attacks on the wrong
  symptom; the real culprit was `pow(0, ~0) → ∞ grad` on saturated
  gates.
- Plateau at PPL 4.29 despite stable training — LR schedule
  exhausted + data mix already seen repeatedly. Next gains will
  likely come from (a) a second run from this checkpoint with a
  fresh cosine schedule (warm-start on own corpus, new LR budget),
  (b) bumping model size to d=1536, or (c) adding more data.
- Schema compliance: masked-loss training (schema tokens excluded
  from CE, forcing model to only predict `A: {json}` portion) — per
  `docs/phase2_design.md` §7, Phase 2 territory.
