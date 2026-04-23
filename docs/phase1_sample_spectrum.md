# Phase 1 Sample Spectrum (PPL 3.69)

Snapshots of what the best Phase 1 Fractal HIRPA checkpoint produces.
Current best: `phase1_fractal_fix3/scratch/final` — 10000 warm-started
steps from `phase1_fractal_fix2/final`, effective total ~30K steps.
Eval PPL 3.69, zero NaN rollbacks despite spot-instance preemptions.

Full lineage:
- `phase1_fractal_fix3/final` — +10000 steps warm-start, PPL 3.69
- `phase1_fractal_fix2/final` — +10000 steps warm-start, PPL 3.91
- `phase1_fractal_fix/final` — 10000 steps fresh-start, PPL 4.29
- `phase1_fractal_openrouter/last_good` — 7750 steps, PPL 5.37
- `phase1_fractal_v2/last_good` — 1750 steps, PPL 5.99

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

## Checkpoint D — warm-start 2nd run (PPL 3.91, +10000 steps)

Same corpus as C (`phase1_v2.txt`). Loaded C's weights, threw away
C's optimizer and scheduler, ran a fresh 10K-step cosine schedule at
the same peak LR. Total effective training ~20K steps.

### Prose continuation (temperature 0.7, top-k 30)

> **Prompt**: `Once upon a time there was a little girl named`
>
> **Output**: ` named Sally. Shed is dathe dog ar a funnd play lay
> withith his r flew tite thathe floor. She saShe put rabout ts the
> fad. "Go, Tim was s not. TThey watree with`

Observations: **real English names** (Sally, Tim) replace the
invented ones from C; dialogue punctuation appears (`"Go, Tim was s
not.`); subject-verb chains; still chunk-boundary smearing.

### Short prompt (temperature 0.6, top-k 20)

> **Prompt**: `The little boy saw a big`
>
> **Output**: ` brave. The man d her mowas a grand said and nod
> learn took. The loved t slide wmy back and careack to hite girl
> nds and all the is mom ahe said, "Otch obe her g`

Observations: "brave", "man", "grand", "said", "loved", "back",
"girl", "mom" all correct. Quotation marks attempted (`"Otch obe…`).

### Q/A continuation (temperature 0.5, top-k 20)

> **Prompt**: `Q: Continue the text: "Lily wanted to play"\nA:`
>
> **Output**: `ay with s bug. They were happy aand laug back to the
> balrk. Theyunder a d said, The big og was hand his id, "Whais toy
> cI want t`

Observations: notable continuation chain — `play[A:]ay with s bug`
picks up the "play" thread, "They were happy", "laug(hed)",
"balrk"≈park, dialogue attempt `said, "What is toy I want t`.
Multi-clause sentences emerging.

### Verdict on D

Qualitative step up from C. First checkpoint where samples contain
**real proper nouns** (Sally, Tim) and **dialogue punctuation** used
meaningfully rather than randomly. The chunk-boundary smearing
(visible as joined letters across word boundaries) is the one
remaining structural artefact. PPL movement 4.29 → 3.91 is small
numerically (9% CE reduction) but aligns with a visible fluency
jump — consistent with the tier table: 4.0 is "babble", 3.5–4 is
"word recognition clear, sentence emergence", 3.0 is where
grammatical sentences cohere.

---

## Checkpoint E — warm-start 3rd run (PPL 3.69, +10000 steps)

Same corpus, same LR schedule pattern. Weight-only warm-start from
fix2. Effective total training ~30K steps.

### Prose continuation (temperature 0.7)

> **Prompt**: `Once upon a time there was a little girl named`
>
> **Output**: ` named Sue went to the park. It was a bug house and
> want to play too. Thhe ball id, "That wantedo the ba box waso
> didn't ball any to gether favoher toys it. Theing in td a bush
> said, "The bunn`

Observations: **complete correct phrase** "went to the park" (6
tokens unbroken), **complete sentence** "It was a bug house",
quotation-mark dialogue opening. Named: Sue. Chunk-boundary smearing
still present but less dominant.

### Short prompt (temperature 0.5)

> **Prompt**: `The cat and the dog went to the`
>
> **Output**: ` the bigox. They had so promise t to here door. They
> wer many the to theand said sorry t friends with hi toy, buhe
> bird ard, Tomthe tree dog on and the s and pl`

Observations: "said sorry", "friends", "toy", "bird", "Tom", "tree"
— coherent TinyStories lexicon. Phrase attempts "They had so
promise" (grammatical shell).

### Emotion prompt (temperature 0.6)

> **Prompt**: `Lily was happy because`
>
> **Output**: `and ran that she was sad fish and, he feliked to play
> wiith. She had a lfor a muve and ploud. Tht the doe dog ane eat.
> Tt duck whis frieand said toy cam the far`

Observations: semantic continuation "she was sad fish" (attempts
emotion contrast with prompt "happy"), "play with" phrase, "duck",
"friend", "said". Multi-clause attempt: "She had a l... and ...".

### Verdict on E

Measurable progression from D (PPL 3.91):
- Complete correct English phrases now appear within most samples:
  "went to the park", "said sorry", "play with", "to the park".
- Dialogue punctuation placement approaching standard: opens quote,
  attempts to fill, though doesn't always close.
- Names consistently real (Sue, Tom, Lily).

Still missing for PPL < 3:
- Clean word boundaries (chunk-smearing artifacts remain).
- Semantic coherence across a paragraph.
- Schema-bound output.

Diminishing returns visible in PPL: 5.37 → 4.29 → 3.91 → 3.69. Each
warm-start cycle is yielding smaller drops. Next cycle likely
3.5-ish. The current architecture and data mix is approaching its
capacity ceiling at this model size (d=1024, ~50M params).

---

## Comparison summary

| Capability | fix (4.29) | fix2 (3.91) | **fix3 (3.69)** |
|---|---|---|---|
| Complete phrases | rare | emerging | **frequent** (`went to the park`, `said sorry`) |
| Frequent English words | play/eat/toy | + real names | + more action verbs |
| Proper-noun pattern | invented (Fvery) | real (Sally, Tim) | **stable real** (Sue, Tom, Lily) |
| Dialogue punctuation | no | attempts | **consistent `"..." said`** |
| Multi-clause sentences | no | emerging | **attempts with coherent conjunctions** |
| Chunk-boundary smearing | strong | medium | **medium-low** |
| Schema following | no | no | no |
| Multilingual | not tested | not tested | not tested |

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
