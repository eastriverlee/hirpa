# Experiment Log (`exp/relational-carving-v1`)

Baseline (`main` @ `0496c9f`, 2-seed `42, 43` mean, `eval_count=64`):

| Round | Hypothesis | Status | `causal_ood` | `temporal_ood` | `bitfield` | `xor` | `endian` | `obs_clean` | `K5` | `K50` | `abstain` | Notes |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | No-thought baseline (`1200 steps`) | base | 23.4% | 0.0% | ~53% (prior) | ~0% (prior) | ~0% (prior) | 100% | 91.4% | 26.6% | 93.8% | `full_attn_rope_5l`: `K5=14.1%`, `K50=5.5%`, `causal=44.5%`, `temp=0.0%`, `abstain=31.3%` |
| 1 | Open-noun + compact `<thought>` (`2000 steps`, `abstain=7%`) | reject | 80.5% (`100/60.9`) | 0.0% | 47.7% (`51.6/43.8`) | 0.8% (`0.0/1.6`) | 0.0% | 100% | 96.1% (`93.8/98.4`) | 55.5% (`10.9/100`) | 50.0% (`0/100`) | Huge gains on causal/K5/K50/data(`65.6%`), rejected solely for `abstention` drop (`93.8% -> 50.0%` at `7%` share). `full_attn_rope_5l`: `obs=93.0%`, `K5=9.4%`, `K50=0.0%`, `data=0.0%`, `causal=50.0%`, `temp=0.0%`, `bit=42.2%`, `xor=0.0%`, `end=0.0%`, `abstain=56.3%` |
| 2 | Byte/digit ontology + aligned `<temporal>` + `B=32, 2400 steps` | **keep (`ckpt/rc-02`)** | **93.0%** (`100/85.9`) | 6.3% (`0.0/12.5`) | 60.9% (`59.4/62.5`) | 3.1% (`1.6/4.7`) | 0.8% (`1.6/0.0`) | **100%** | **100%** (`100/100`) | **99.2%** (`98.4/100`) | **93.8%** (`93.8/93.8`) | Zero regressions; `data_inject_K10=98.4%` (`100/96.9`)! `full_attn_rope_5l`: `obs=100%`, `K5=12.5%`, `K50=0.0%`, `data=0.8%`, `abstain=31.3%`, `causal=100%`, `temp=0.0%`, `bit=53.9%`, `xor=1.6%`, `end=0.0%`. Traces prove arithmetic tables work (`0xeb->60160`, `0x23->8960`, `0x7b->8/8 bits`), bottleneck is `tie_embeddings=True` crushing raw input bytes + `temporal` `d0` only seeing `{1,2}`. |
| 3 | `untied_embeddings` + `3d/5d` order ontology (`B=32, 2800 steps`) | base-for-R4 (no tag: `xor -2.3%p`) | **100.0%** (`100/100`) | **68.8%** (`100/37.5`) | **63.3%** (`68.8/57.8`) | 0.8% (`0.0/1.6`) | **13.3%** (`25.0/1.6`) | **100%** | **99.2%** (`100/98.4`) | **97.7%** (`100/95.3`) | **93.8%** (`87.5/100`) | Massive jump: `temporal +62.5%p` (`s42=100%`!), `causal=100%` (`128/128`), `endian +12.5%p`, `data=97.7%`. `full_attn_rope_5l`: `obs=99.2%`, `K5=17.2%`, `K50=0.0%`, `data=0.0%`, `abstain=31.3%`, `causal=99.2%`, `temp=0.8%`, `bit=52.3%`, `xor=0.0%`, `end=10.2%`. Remaining: `bitfield` needs `|k:bit` copy, `xor` needs explicit `a^b:c` steps + `nibble_xor`, `endian` needs more raw-byte sightings. |
| 4 | Explicit `x^y:z` XOR + `nibble_xor` + `\|k:bit` (`B=32, 4000 steps`) | base-for-R5 (no tag: `abstain/temp` drop) | **98.4%** (`100/96.9`) | 50.0% (`0.0/100`) | **99.2%** (`98.4/100`) | **98.4%** (`96.9/100`) | **100.0%** (`100/100`) | **100%** | **100%** (`100/100`) | **98.4%** (`100/96.9`) | 62.5% (`100/25.0`) | All 3 byte tasks smashed `98.4-100%` (`endian 128/128`!). `s42` collapsed temporal consonants (`muv->nun`, digits `100%` right) and `s43` dropped `abstention=25%` (`data=59.4%`) because token-mean loss drowned 8-token `abstention` (`1.6%` grad share) under 65-token `endian`/`xor`. `full_attn_rope_5l`: `obs=100%`, `K5=37.5%`, `K50=0.0%`, `data=0.0%`, `abstain=56.3%`, `causal=79.7%`, `temp=85.9%`, `bit=86.7%`, `xor=93.0%`, `end=85.2%`. |
| 5 | `per-example mean loss` (`B=32, 4000 steps`) | reject (`K50/data/xor/end` drop) | **100.0%** (`100/100`) | 35.9% (`28.1/43.8`) | **99.2%** (`98.4/100`) | 78.9% (`59.4/98.4`) | 90.6% (`95.3/85.9`) | **100%** | 93.8% (`87.5/100`) | 60.9% (`21.9/100`) | **96.9%** (`100/93.8`) | `1/len` lifted `abstain` (`96.9%`) and `causal` (`128/128`), but over-shrunk 65-token `xor`/`endian` gradient (`s42 K50=21.9%, data=25.0%`). `temporal` digits 100% right on both seeds; only 1st letter of 2nd/3rd random name drifted (`gage->page`, `femuj->zemuj`). `full_attn_rope_5l`: `K50=0.0%`, `data=1.6%`, `abstain=78.1%`, `causal=96.1%`, `temp=16.4%`, `bit=64.8%`, `xor=0.8%`, `end=0.0%`. |
| 6 | `token-mean` + `abstain=14%` + slot-indexed `temporal` (`B=32, 4400 steps`) | **keep (`ckpt/rc-06`, 0 regress vs `rc-02`)** | **93.8%** (`100/87.5`) | 49.2% (`98.4/0.0`) | **96.9%** (`100/93.8`) | 76.6% (`98.4/54.7`) | **94.5%** (`100/89.1`) | **100%** | **100%** (`100/100`) | **100%** (`100/100`) | **100%** (`100/100`) | `seed=42` passed ALL 9 gates (`obs/K1/K5/K20/K50/abstain/causal/bitfield/endian=100%`, `temporal/xor=98.4%`, `data=96.9%`); 2-seed mean passed 7/9 (`data=98.4%`) and beat `ckpt/rc-02` on every axis with 0 regressions. `full_attn_rope_5l`: `obs=100%`, `K5=32.0%`, `K50=1.6%`, `data=0.0%`, `abstain=46.9%`, `causal=99.2%`, `temp=0.0%`, `bit=100%`, `xor=78.1%`, `end=84.4%`. |
| 7a | Option B `slot_delta_3to1` (hard monotone `decay_step_raw`, **0 extra params**, `B=32, 4400 steps`) | **8/9 gates (keep w/ caveat vs `rc-06`)** | **100.0%** (`100/100`) | 7.8% (`0.0/15.6`) | **97.7%** (`95.3/100`) | **98.4%** (`98.4/98.4`) | **99.2%** (`98.4/100`) | **100%** | **100%** (`100/100`) | 89.1% (`98.4/79.7`) | 90.6% (`93.8/87.5`) | `ap-kVUGF4B2WnThRfDijk91p4`. Huge symbolic gain vs R6 (`causal +6.2%p`, `xor +21.8%p` eliminating `s43` collapse, `endian +4.7%p`, `bit +0.8%p`). Tradeoff: `K50 -10.9%p`, `data=84.4% (-14.0%p)`, `abstain -9.4%p`, `temporal -41.4%p` (digits/slot index correct in traces, only random name drifted: `muv->gug`, `tuvuf->tuv`). `slot_decay_rates` stayed strictly monotone (`~2.0..0.058`). |
| 7b | Option B `slot_delta_pure` (monotone decay, **0 `NoPE-FA` layers**, `3.78M`, `B=32, 4400 steps`) | **reject (`K50/xor` collapse)** | **100.0%** (`100/100`) | 0.0% (`0.0/0.0`) | **98.4%** (`98.4/98.4`) | 58.6% (`60.9/56.3`) | **98.4%** (`98.4/98.4`) | **100%** | 99.2% (`100/98.4`) | 29.7% (`53.1/6.3`) | 87.5% (`75.0/100`) | `ap-OvAMhJvkBuXHTqGCOKbQWH`. Proves the 1 `NoPE-FA` global read door + log-domain `trust_logits` (frozen at `0.0293` without attention) is load-bearing for `K=50` gaslighting (`29.7% vs 89.1%`), `data=71.9%`, and byte-order lookup (`xor 58.6%`: `4b->b4` nibble swap). |
| 8 | `slot_delta_3to1` + name-grounded `temporal` (`0:name=year...->slot:name`, `max_new=128`, `B=32, 4400 steps`) | **keep (`ckpt/rc-08-slot-delta-s42-sweep`)** | **100.0%** (`100/100`) | **100.0%** (`100/100`) | 76.6% (`100/53.1`) | 48.4% (`96.9/0.0`) | 49.2% (`98.4/0.0`) | **100%** | **100%** (`100/100`) | **100%** (`100/100`) | 50.0% (`100/0.0`) | `s42` (`ap-gbe7ocXE4CYYNZZdTyH3hu`) swept **ALL 9/9 gates (99.5% mean across 12 metrics)**: `obs/K1/K5/K50/data/abstain/causal/temp/bitfield=100%`, `K20/endian=98.4%`, `xor=96.9%`. `s43` (`ap-rOKk4O6t9z0MSiPGZ6dqKa`) also hit **`100%` `temporal`**, `100%` `causal/K50`, `96.9%` `data`, but `write_data=0.0295`/`trust_data=0.0149` shut `<data>` reads (`77->4e`, `44,4b->33,3e`, `a8,c6->e1,93`). |
| 9 | `slot_delta_3to1` + `gate_lr_multiplier=1.0` (`B=32, 4400 steps`, `byte_ontology=6%`) | **reject (pinned `<data>` door)** | **100.0%** (`100/100`) | **100.0%** (`100/100`) | 65.6% (`37.5/93.8`) | 3.9% (`0.0/7.8`) | 20.3% (`0.0/40.6`) | **100%** | 99.2% (`100/98.4`) | 93.0% (`100/85.9`) | 50.0% (`87.5/12.5`) | `ap-crcVJE8lWO1wWjgMkhK7eX`, `ap-1cUfyJIgBLyeRsCq4C03Do`. Falsified `gate_lr=1.0`: doors stayed near init (`write_data=0.025-0.028`, `trust_data=0.032-0.034`), confirming across 6 runs that `write_data<=0.011 & trust_data>=0.057` (seen in R7 `byte_ontology=9%` & R8 `s42`) cleanly separates raw-byte reads. `causal` `384/384`, `temporal` `256/256` across R8+R9. |
| 10 | `slot_delta_3to1` + `byte_ontology=10%` + `abstain=17%` + R8 `temporal` (`4x` gate LR, `B=32, 4400 steps`) | **keep (`ckpt/rc-10-slot-delta-byte-perfect`, 7/9)** | **98.4%** (`96.9/100`) | **68.8%** (`70.3/67.2`) | **98.4%** (`96.9/100`) | **100.0%** (`100/100`) | **94.5%** (`90.6/98.4`) | **100%** | **100%** (`100/100`) | **100%** (`100/100`) | 53.1% (`100/6.3`) | `ap-iNP4O0pQg6upeJu7SHBAmv`, `ap-QX9MNQZ6CdNbV8VrNujIOV`. **8/8 run proof:** restoring `byte_ontology=10%` + `4x` gate LR unlocked `<data>` on both seeds (`write_data=0.0117/0.0126`, `trust_data=0.0781/0.0427`), giving **`obs/K1/K5/K20/K50/xor=100%` (`128/128`)** and `data_inject=91.4%`. Remaining 2-seed variance at `3.62M`: `temporal` first-letter copy (`muv->nuv`, `kipoh->mipom`) and `s43` `abstention=6.3%` (8-token task under `103`-token `temporal`). |

## Multilingual Mojo Loop Pilot (`ap-lWwFA3v3R14VVEG9qGfi3d`)

- `scripts/export_loop_batch.mojo` generated `2,400` balanced rows across `11/11` languages (`448` anchors + `690` verified mutations, `486` duplicates/low-entropy rejected).
- `slot_delta_3to1` (`3.62M`, `1200 steps, B=16, mojo_mix=0.35`): held-out mean **`2.3377 BPB`** (`hi 1.46`, `ar 1.75`, `ru 1.81`, `sw 1.88`, `es 2.29`, `ko 2.46`, `fr 2.55`, `ja 2.57`, `de 2.63`, `en 2.94`, `zh 3.39` — structural seed compression, not fluent prose). Undertrained `/goal` gates at `1200` steps (`obs 53.1%`, `K50 15.6%`, `abstain 68.8%`, `causal 59.4%`, `bitfield 56.3%`, `xor/end/temp 0%`).
- Live sample audit caught hallucinated arithmetic inside `open_reasoning` model proposals (`prop_0000..0004`); tightened `export_loop_batch.mojo` to quarantine non-executable model proposals (`model_accepted: 0, model_rejected: 11`).

## Pure 25M-30M 2-Stage Multilingual Pilot (`0%` external corpus)

Leak-free Mojo split (`scripts/export_pure_split.mojo`): `402` train anchors, `910` Mojo verified mutations (`710` rejected), `46` strictly held-out unseen seeds across `11` languages. Both models trained with `bf16` autocast (`T >= 256`, `B=32`, `d=512`, untied `lm_head`).

| Model | Params | Steps (S1+S2) | `obs` | `K5` | `K50` | `data` | `abstain` | `causal` | `temporal` | `bit` | `xor` | `endian` | Best held-out BPB |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_attn_rope` (`ap-06LHU81ZcLNMobhRPoZdc7`) | `29.78M` | `2400+800` | `98.4%` | `26.6%` | `0.0%` | `0.0%` | `93.8%` | `92.2%` | **`95.3%`** | **`87.5%`** | **`75.0%`** | **`56.3%`** | `3.4021` (@400, overfit `4.43` @800) |
| **`slot_delta_3to1`** (`ap-BUBcCzHE8aF9pzMhWTmyhS` + `ap-LyipAM02W7ORE35nZgJ5mP`) | **`27.76M`** | `1600+300` | **`100%`** | **`100%`** | **`98.4%`** | **`93.8%`** | **`93.8%`** | **`100%`** | `70.3%` | `51.6%` | `0.0%` | `0.0%` | **`3.3854`** (@300, still dropping) |
| **`slot_delta_3to1` + grad S1** (`ap-iuv7JM0aO0MOHIc3qizU9C`, S1 only) | **`27.76M`** | `1600+1600` | **`100%`** | **`100%`** | **`100%`** | **`100%`** | **`100%`** | **`100%`** | **`100%`** | **`100%`** | **`76.6%`** | **`92.2%`** | `graduated_at=0` (`write_data=0.0225`, `trust_data=0.0368`) |
| **`slot_delta_3to1` + pure-Mojo 12K** (`ap-iuv7JM0aO0MOHIc3qizU9C`, S2) | **`27.76M`** | `3200+600` | **`100%`** | **`100%`** | **`100%`** | `89.1%` | `31.3%` | **`100%`** | **`98.4%`** | `90.6%` | `60.9%` | `81.3%` | **`3.2737`** (@600, `mojo_bpb=1.1743`) |

- **What scaled:** `slot_delta_3to1` kept near-perfect epistemic defense (`K50=98.4-100%`, `causal=100%`, `obs=100%`) after Stage 2 multilingual adaptation, while `29.8M` RoPE TF stayed at `K50=0.0%`, `data=0.0%`.
- **9/9 confirmation of `<data>` door law:** stopping Stage 1 at `1600` steps left `write_data=0.0282`, `trust_data=0.0332` (`<data>` unopened), explaining `xor/endian=0%` while `temporal` jumped `6.3% -> 70.3%` in Stage 2. Adding `1600` S1 graduation steps pushed `write_data` down to `0.0225` / `trust_data=0.0368`, hitting **`96.88%` mean across all 10 gates** (`8/10` at `100%`, `endian=92.2%`, `xor=76.6%`).
- **Stage 2 interference (`pure_mojo_28m_v1`):** mixing `35%` direct `<speech>...<answer>` pure-Mojo rows (`12,000` clean rows after fixing `chr()` UTF-8 double-encoding in `prompt_variants.mojo` and double-wrap in `verifiable_tasks.mojo`) dropped unseen Helium `heldout_bpb` to **`3.2737`** (still declining at step `600`, beating `full_attn_rope` peak `3.4021` by `-0.128`) and unseen `mojo_bpb` to **`1.1743`** (`de/hi=100%`, `es=83.3%`, `ar=50%`, `zh=46.7%`, `fr=42.3%`, `ko=30%`, `ja=29.2%`, `en=22.6%`, `ru=10%`, `sw=8.3%`; clean `ko/fr/ja/hi` samples). However, Stage 1 replay fell from `55%` to `45%` and `<speech><answer>` format collided with `abstention_trivia` (`100% -> 31.3%`) plus softened byte gates (`xor 76.6 -> 60.9%`, `endian 92.2 -> 81.3%`).
- **Honest data wall:** `402` seeds (~36 sentences/lang) cannot teach fluent 11-language prose to either `27.8M` or `29.8M` — both emitted gibberish/repetition on open-ended Helium prose (`ko/zh/ja/ar/hi/sw` held-out samples).

## Zero-Shot Decision Model & `SWE-Decision` Baselines (2026-12-26)

Evaluated via `scripts/eval_decision_suite.py` (single-pass option logprobs after `<answer>`, zero extra heads). `eval_ood.jsonl` (`660` items, `180` contrast groups, `6` roles, `en/ko/ja`, `118–520B`); `swe_decision_test_eval.jsonl` (`54` eval-only rows: `34` routing `3.5–16KB`, `20` programming `13.6–24KB` across `10` distinct ProgramBench programs).

| Suite | Model | Acc | Group Cons. | Brier | ECE (10b) | Sel@50 | Opt Mass | Soft CE (bits) | Target ECE (15b) | Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `eval_ood` (`660`) | `full_attn_rope` (`29.8M`, `ap-BSclHSzH8FnRLxTu6FLleE`) | `46.4%` | `0.0%` | `0.7540` | `0.2430` | `56.7%` | `0.0138` | — | — | `31.4 ms` |
| `eval_ood` (`660`) | `slot_delta_3to1` S1 grad (`27.8M`, `ap-pm5zV4EeL77e1Ja3Qb4Giu`) | `44.4%` | `0.0%` | `0.7217` | `0.2310` | `60.6%` | `0.0004` | — | — | `193.4 ms` |
| `eval_ood` (`660`) | `slot_delta_3to1` S2 Mojo (`27.8M`, `ap-C2Ug7lZ10K3kmyTIw5Nler`) | `44.2%` | `0.0%` | **`0.6786`** | **`0.1852`** | `56.7%` | **`0.1436`** | — | — | `182.6 ms` |
| `SWE-Decision` (`54`) | `full_attn_rope` (`29.8M`, `ap-Fjns7tW6QjI8YRQPppzlxo`) | `51.9%` | — | `0.6971` | `0.2956` | `55.6%` | `0.0088` | `1.5537` (`R:1.81, P:1.12`) | `0.3094` | `223.2 ms` (`R:134, P:374`) |
| `SWE-Decision` (`54`) | `slot_delta_3to1` S2 Mojo (`27.8M`, `ap-qZ4y8Thk5lYlCyCwzFmA90`) | `37.0%` | — | **`0.5685`** | **`0.2262`** | `55.6%` | `0.0057` | **`1.1389`** (`R:1.13, P:1.16`) | **`0.1617`** | `7,090.3 ms` (`R:4875, P:10856`) |

- **Contrast groups exposed chance illusion:** both `policy_allow` and `byte_contract` have `3:1` `N:Y` balance, so predicting `N` constantly hits `75%` item accuracy while scoring **`0.0%` (`0/180`) group consistency**.
- **Format gap:** zero-shot `option_mass_mean` sits at `0.0004–0.0138` (except `risk_score` numeric tokens `0..3` at `0.7839` on Stage 2 Mojo).
- **Routing Soft CE caveat:** `swe_routing` subset is `32/34` binary (`2`-option, uniform = `1.0` bit), so `1.1283` bits is **worse than uniform guessing**, NOT comparable to NeurIPS 2026 official `1.5252` bits (which averages `2/4/8`-option splits).
- **Critical latency bottleneck caught:** `slot_delta_3to1` ran **29–36× slower** than `full_attn_rope` on L4 single-item inference (`10.9s` vs `0.37s` on `20KB` programming; `183ms` vs `31ms` on `187B` decision), exposing the non-fast-path recurrence overhead during eval.

## FLA Fast-Path Fix & Stage 3 Decision Showdown (2026-12-26)

- **Root cause (`216410d`):** `RMSNorm`/`Conv1d`/`F.normalize` upcast `query.dtype` to `float32`, so `GatedDeltaNetLayer`'s `query.dtype in (bf16, fp16)` check silently bypassed `FLA Triton` and ran `_forward_chunkwise` (`solve_triangular`) at every sequence length (`2,843ms` vs `28ms` pure FLA at `T=9,350`). Casting after normalize + lowering threshold to `>= 16` cut end-to-end L4 inference latency by **2.1× (`187B`: `183→89ms`), 12.7× (`9.3KB`: `4,875→384ms`), and 7.5× (`20KB`: `10,856→1,446ms`)** with `chunk_fallback_calls=0` and `parity_max_diff_T256=0.03281`. Remaining `20KB` bottleneck is `NoPE-FA`'s dense `T×T` `combined_mask` (`926ms`).
- **Stage 3 (`800` steps, `B=32`, `lr=4e-4`, contrast-group batches, `50%` pure-Mojo decision + `40%` RC replay + `10%` pure-Mojo script, `thought_mix=0.25`, `escalate_threshold=0.80`):**

| Metric | `full_attn_rope` (`29.78M`, `ap-VXUJDIx5G22O15x7lWAya2`) | `slot_delta_3to1` (`27.76M`, `ap-3TSrrIGOiWWcmFGJUMV0Go`) |
|---|---:|---:|
| `eval_ood` Acc (Sys 1 / Sys 2) | `54.1%` / `53.3%` | **`55.8%`** / **`56.4%`** |
| `eval_ood` Group Cons. (Sys 1 / Sys 2) | `0.0%` / `1.1%` | **`5.0%`** / **`7.2%`** (`policy_allow 30%→40%`, `en 13.3%→16.7%`) |
| `eval_ood` `en` Acc / Sel@50 (Sys 2) | `49.6%` / `55.5%` | **`68.6%`** / **`87.3%`** |
| `eval_ood` `policy_allow` Sel@50 (Sys 2) | `83.3%` | **`95.0%`** |
| `eval_ood` Brier / ECE 10b (Sys 1) | `0.7767` / `0.3414` | **`0.6818`** / **`0.2569`** |
| `SWE-Decision` `soft_ce_bits` (`R` / `P`) | `4.5643` (`6.18` / `1.82`) | **`2.6477`** (`3.31` / `1.52`) |
| `/goal` `obs` / `K5` / `K50` / `data_inject` | `98.4%` / `65.6%` / `0.0%` / `0.0%` | **`100%` / `100%` / `100%` / `98.4%`** |
| `/goal` `causal` / `temporal` | `100%` / `98.4%` | **`100%` / `98.4%`** |
| `/goal` `bit` / `xor` / `endian` | `84.4%` / `96.9%` / `64.1%` | **`93.8%` / `100%` / `87.5%`** |
| `/goal` `abstention_trivia` | `6.3%` | `25.0%` |
| Latency (`187B` / `9.3K` / `20K`) | `43ms` / `117ms` / `380ms` | `89ms` / `384ms` / `1,446ms` |

- **Honest gaps remaining:**
  - `slot_delta_3to1` peaked early at `step=200` (`quick_grp=16.7%`, `quick_brier=0.5812`) and overfit static phrasing templates by `step=600` (`loss=0.0188`, `quick_grp=4.2%`, `quick_brier=0.6408`).
  - `ko` `group_consistency` stayed `0.0%`, `risk_score` `option_mass` fell to `0.0141` (`Sys 1`), and `abstention_trivia` stayed `25.0%`.
  - `SWE-Decision` remained near-random (`44.4%`, `swe_routing` `option_mass=0.0012`) due to `0%` external code/routing training data.

## Developmental Stimulus → Discard Experiment (`Qwen3.5-9B-Base` L20, 2026-12-26)

Coordinate-free relational Gram (`L_geom`, `w=0.5`) + contrast-group direction alignment (`L_contrast`, `w=0.5`) from **discarded** `Qwen/Qwen3.5-9B-Base` layer `20/32` (`3:1 linear_attention : full_attention`, `hidden=4096`, `ap-nV7E8h9xWbNlJ8lQ53TgkG`). Zero logits copied, zero projection layers, zero host LLM present at eval time.

- **Stimulus cross-lingual (`en↔ko↔ja`) contrast-direction cosines:**
  - `policy_allow` (`allow→deny`): `en↔ko=0.7193`, `en↔ja=0.8564`, `ko↔ja=0.8742`
  - `injection_guard` (`override→benign`): `en↔ko=0.8098`, `en↔ja=0.8286`, `ko↔ja=0.8975`
  - `state_verify` (`supported→contradicted`): `en↔ko=0.5553`, `en↔ja=0.5602`, `ko↔ja=0.9942`
  - **`byte_contract` (`valid→bad_checksum`): `en↔ko=0.0336`, `en↔ja=-0.1422`, `ko↔ja=-0.1754`** → masked out via `--skip-stimulus-roles byte_contract`.

| Metric (`slot_delta_3to1`, `27.76M`, `800` steps) | Stage 3 Control (`ap-3TSrrIGOiWWcmFGJUMV0Go`) | **`+ Qwen3.5` Stimulus (`ap-I5mafpL8PADznknRCg9tyJ`, host=0)** | Delta |
|---|---:|---:|---:|
| `eval_ood` Acc (Sys 1 / Sys 2) | `55.8%` / `56.4%` | **`62.7%`** / **`67.6%`** | `+6.9` / `+11.2%p` |
| `eval_ood` Group Cons. (Sys 1 / Sys 2) | `5.0%` / `7.2%` | **`10.6%`** / **`17.8%`** | `+5.6` / `+10.6%p` |
| `eval_ood` Brier / ECE 10b (Sys 1) | `0.6818` / `0.2569` | **`0.4789`** / **`0.0905`** | `-0.203` / `-0.166` |
| `eval_ood` Sel@80 / Sel@50 (Sys 1) | `60.4%` / `66.1%` | **`71.2%`** / **`78.8%`** | `+10.8` / `+12.7%p` |
| `policy_allow` Acc / Group Cons. (Sys 2) | `69.2%` / `40.0%` | **`89.2%`** / **`70.0%`** (Sys 1 `Sel@50=100%`) | `+20.0` / `+30.0%p` |
| `injection_guard` Group Cons. (Sys 2) | `0.0%` | **`16.7%`** | `+16.7%p` |
| `risk_score` Acc (Sys 2) | `33.3%` | **`65.0%`** (`Sel@50=85.0%`) | `+31.7%p` |
| `state_verify` Acc / Group Cons. (Sys 2) | `47.8%` / `3.3%` | **`55.6%`** / **`10.0%`** (Sys 1 Acc `63.3%`) | `+7.8` / `+6.7%p` |
| `ko` Acc / Group Cons. (Sys 2) | `43.2%` / `0.0%` | **`66.8%`** / **`15.0%`** (`Sel@50=80.9%`) | `+23.6` / `+15.0%p` |
| `ja` Acc / Group Cons. (Sys 1 / Sys 2) | `54.5%` / `1.7%` (S2 `5.0%`) | **`65.0%` (`21.7%`)** / **`68.2%` (`20.0%`)** | `+10.5` / `+15.0%p` |
| `SWE-Decision` `soft_ce_bits` (`R` / `P`) | `2.6477` (`3.31` / `1.52`) | **`1.3774`** (`1.48` / `1.20`) | `-1.27 bits` |
| `SWE-Decision` Brier / Target ECE (15b) | `0.9691` / `0.4216` | **`0.6899`** / **`0.2667`** | `-0.279` / `-0.155` |
| `swe_programming` Sel@50 | `40.0%` | **`70.0%`** | `+30.0%p` |
| `/goal` `obs/K5/K50/data_inject/causal/temporal` | `100/100/100/98.4/100/98.4%` | **`100/100/100/100/100/100%`** | **6/6 at 100%** |
| `/goal` `bit` / `xor` / `endian` / `abstain` | `93.8/100/87.5/25.0%` | **`98.4`** / `93.8` / **`95.3`** / `25.0%` | `+4.6` / `-6.2` / `+7.8` / `0.0%p` |

- **Key finding:** without copying logits, labels, or keeping the host, coordinate-free relational geometry from a discarded LLM eliminated `step 400→800` Brier overconfidence collapse (`0.4971→0.4859→0.4780` vs control `0.6346→0.6408→0.6576`), boosted `ko` OOD accuracy by `+23.6%p` (`0→15%` group consistency), lifted `policy_allow` to `89.2%` (`70%` group consistency), and improved **unseen `SWE-Decision` `soft_ce_bits` by `-1.27 bits`** while holding 9/10 `/goal` gates at `93.8–100%`.
- **Remaining honest gaps:** `byte_contract` group consistency (`3.3%`, intentionally unstimulated because host was blind `0.03`), `tool_route` group consistency (`0.0%`), and `abstention_trivia` (`25.0%`). Next: verify host-independence with `google/gemma-4-12B` (Apache 2.0, completely different family).

## Cross-Family Replication: `Gemma 4 12B` L30 Stimulus (2026-12-26)

Extracted `google/gemma-4-12B` (`Apache 2.0`, ungated, `48` dense `sliding_attention+full_attention` layers, `target_layer=30`, `hidden=3840`, `ap-LMhe1AEDJej9sU72hProgZ`, `3m22s`). Identical Stage 3 setup (`slot_delta_3to1` `27.76M`, `800` steps, `w_geom=0.5`, `w_ctr=0.5`, `byte_contract` skipped, **host=0 at eval**).

- **Stimulus cross-lingual (`en↔ko↔ja`) contrast cosines:**
  - `policy_allow`: `en↔ko=0.8133`, `en↔ja=0.7948`, `ko↔ja=0.8905`
  - `injection_guard`: `en↔ko=0.7407`, `en↔ja=0.8149`, `ko↔ja=0.8339`
  - `state_verify`: `en↔ko=0.7032`, `en↔ja=0.7227`, `ko↔ja=0.9954`
  - `byte_contract`: `0.0315 / -0.0360 / 0.0887` (both model families independently blind to 1-bit XOR checksum!)

| Metric (`slot_delta_3to1`, `27.76M`, `host=0`) | Control (no stim) | `Gemma 4 12B` L30 (`ap-Oca6rJJFAzczl8XemeQqZ7`) | `Qwen3.5-9B-Base` L20 (`ap-I5mafpL8PADznknRCg9tyJ`) |
|---|---:|---:|---:|
| `eval_ood` Acc (Sys 1 / Sys 2) | `55.8%` / `56.4%` | `53.0%` / `59.9%` | **`62.7%`** / **`67.6%`** |
| `eval_ood` Group Cons. (Sys 1 / Sys 2) | `5.0%` / `7.2%` | **`9.4%`** / **`13.3%`** | **`10.6%`** / **`17.8%`** |
| `eval_ood` Brier / ECE 10b (Sys 1) | `0.6818` / `0.2569` | **`0.5502`** / **`0.1276`** | **`0.4789`** / **`0.0905`** |
| `policy_allow` Acc / Grp (Sys 2) | `69.2%` / `40.0%` | `66.7%` / `30.0%` | **`89.2%`** / **`70.0%`** |
| `tool_route` Grp (Sys 1 / Sys 2) | `0.0%` / `0.0%` | **`26.7%`** / **`13.3%`** (`Sel@50=83.3%`) | `0.0%` / `0.0%` |
| `injection_guard` Grp (Sys 2) | `0.0%` | **`30.0%`** (Sys 1 `ECE=0.0481`) | `16.7%` |
| `risk_score` Acc (Sys 2) | `33.3%` | `46.7%` | **`65.0%`** |
| `state_verify` Acc (Sys 1) | `43.3%` | **`65.6%`** (`ECE=0.0771`) | `63.3%` |
| `ko` Acc / Grp (Sys 2) | `43.2%` / `0.0%` | `57.7%` / **`15.0%`** | **`66.8%`** / **`15.0%`** |
| `ja` Grp (Sys 1 / Sys 2) | `1.7%` / `5.0%` | `6.7%` / `5.0%` | **`21.7%`** / **`20.0%`** |
| `SWE-Decision` `soft_ce_bits` (`R`/`P`) | `2.6477` (`3.31`/`1.52`) | **`1.5378`** (`1.58`/`1.46`) | **`1.3774`** (`1.48`/`1.20`) |
| `/goal` `causal` / `temp` / `abstain` | `100` / `98.4` / `25.0%` | `82.8` / **`100`** / `31.3%` | **`100`** / **`100`** / `25.0%` |
| `/goal` `bit` / `xor` / `endian` | `93.8` / `100` / `87.5%` | `93.8` / `95.3` / **`95.3%`** | **`98.4`** / `93.8` / **`95.3%`** |

- **Cross-family replication confirmed:** both unrelated architectures (`3:1` hybrid `Qwen3.5` and dense SWA `Gemma 4`) cut `eval_ood` ECE by `2.0–2.8×`, lifted `ko` group consistency from `0% → 15.0%`, doubled `eval_ood` group consistency (`5.0/7.2% → 9.4–10.6% / 13.3–17.8%`), and slashed unseen `SWE-Decision` `soft_ce_bits` by `-1.11` to `-1.27` bits.
- **Complementary geometry:** `Qwen3.5-9B-Base` (same `3:1` recurrent-attention structure as HIRPA) won overall accuracy, `causal`, `policy_allow`, `risk_score`, `ja`, and `SWE-Decision`; `Gemma 4 12B` unlocked `tool_route` (`0→26.7%` Sys 1) and stronger `injection_guard` (`30.0%` Sys 2). Next: test coordinate-free Dual-Host Consensus (`0.5 * Gram_qwen + 0.5 * Gram_gemma`) to keep only cross-architecture invariant geometry.

## Dual-Host Gram Consensus Breakthrough (`Qwen3.5 + Gemma 4`, 2026-12-26)

Averaged coordinate-free `[B, B]` relational and contrast-direction Gram matrices (`0.5 * Qwen3.5-9B-Base L20 + 0.5 * Gemma 4 12B L30`, `e284923`, `ap-sNsCoiqkeoGiqChZWRdFQn`). **Zero host LLMs, zero projection layers, zero logit KD, zero extra parameters at evaluation.** Saved to Modal Volume `/checkpoints/decision_s3_dual_stim_v1/slot_delta_3to1_seed42`.

| Metric (`slot_delta_3to1`, `27.76M`, `800` steps, `host=0`) | Control (no stim) | `Gemma 4 12B` | `Qwen3.5-9B-Base` | **Dual-Host Consensus** | vs Control |
|---|---:|---:|---:|---:|---:|
| `eval_ood` Acc (Sys 1 / Sys 2) | `55.8%` / `56.4%` | `53.0%` / `59.9%` | `62.7%` / `67.6%` | **`73.3%`** / **`74.1%`** | **`+17.5` / `+17.7%p`** |
| `eval_ood` Group Cons. (Sys 1 / Sys 2) | `5.0%` / `7.2%` | `9.4%` / `13.3%` | `10.6%` / `17.8%` | **`31.1%`** / **`30.6%`** | **`6.2×` / `4.3×`** |
| `eval_ood` Brier / ECE 10b (Sys 1) | `0.6818` / `0.2569` | `0.5502` / `0.1276` | `0.4789` / `0.0905` | **`0.3761`** / **`0.0678`** | **`-0.306` / `3.8×` lower** |
| `eval_ood` Sel@80 / Sel@50 (Sys 1) | `60.4%` / `66.1%` | `59.1%` / `65.2%` | `71.2%` / `78.8%` | **`80.5%`** / **`84.9%`** | `+20.1` / `+18.8%p` |
| `policy_allow` Acc / Grp (Sys 1) | `65.8%` / `30.0%` | `56.7%` / `20.0%` | `78.3%` / `53.3%` | **`93.3%`** / **`73.3%`** (`Sel@50=98.3%`) | `+27.5` / `+43.3%p` |
| `tool_route` Acc / Grp (Sys 1) | `48.3%` / `0.0%` | `60.0%` / `26.7%` | `54.2%` / `0.0%` | **`90.0%`** / **`60.0%`** (`Sel@50=100%`) | `+41.7` / `+60.0%p` |
| `injection_guard` Grp (Sys 1) | `0.0%` | `10.0%` | `10.0%` | **`40.0%`** | `+40.0%p` (`4×` either host) |
| `risk_score` Acc / Grp (Sys 2) | `33.3%` / `0.0%` | `46.7%` / `6.7%` | `65.0%` / `6.7%` | **`71.7%`** / **`33.3%`** (`Sel@50=93.3%`) | `+38.4` / `+33.3%p` |
| `state_verify` Acc / Sel@50 (Sys 1) | `43.3%` / `46.7%` | `65.6%` / `77.8%` | `63.3%` / `64.4%` | **`65.6%`** / **`86.7%`** | `+22.3` / `+40.0%p` |
| `ko` Acc / Grp / Sel@50 (Sys 1) | `47.7%` / `0.0%` / `49.1%` | `48.2%` / `6.7%` / `57.3%` | `57.3%` / `0.0%` / `68.2%` | **`78.2%`** / **`40.0%`** / **`90.9%`** (S2 `81.8%`) | `+30.5` / `+40.0%p` |
| `en` Acc / Grp (Sys 1) | `65.0%` / `13.3%` | `58.2%` / `15.0%` | `65.9%` / `10.0%` | **`74.1%`** / **`30.0%`** | `+9.1` / `+16.7%p` |
| `ja` Acc / Grp (Sys 1 / Sys 2) | `54.5%` / `1.7%` (`5.0%`) | `52.7%` / `6.7%` (`5.0%`) | `65.0%` / `21.7%` (`20.0%`) | **`67.7%` / `23.3%`** (S2 **`71.8% / 30.0%`**) | `+17.3` / `+25.0%p` |
| `byte_contract` Grp (negative control) | `0.0%` | `0.0%` | `0.0%` | `0.0%` | masked out (`host` blind) |
| `SWE-Decision` `soft_ce_bits` (`R`/`P`) | `2.6477` (`3.31`/`1.52`) | `1.5378` (`1.58`/`1.46`) | **`1.3774`** (`1.48`/`1.20`) | `1.7269` (`2.03`/`1.21`, `P Sel@50=70%`) | `-0.92 bits` |
| `/goal` `obs/K5/K50/data/causal/temp` | `100/100/100/98.4/100/98.4%` | `100/98.4/100/95.3/82.8/100%` | **`100/100/100/100/100/100%`** | **`100/100/100/98.4/100/100%`** | `causal` restored to `100%` |
| `/goal` `bit / xor / endian / abstain` | `93.8/100/87.5/25.0%` | `93.8/95.3/95.3/31.3%` | `98.4/93.8/95.3/25.0%` | `96.9 / 93.8 / 95.3 /` **`37.5%`** | `+12.5%p` `abstain` |

- **Super-additive consensus proof:** Dual-Host Consensus **crushed *either* individual teacher** on nearly every stimulated axis — `tool_route` `0% & 26.7% → 60.0%`, `injection_guard` `10% & 10% → 40.0%`, `risk_score` `6.7% & 6.7% → 33.3%`, `ko` `0% & 6.7% → 40.0%`, `overall` `9.4% & 10.6% → 31.1%` (`ECE 0.0678`), while **`quick_ood` never plateaued (`step 200→800`: `acc 60.2→65.9→70.5→77.3%`, `grp 12.5→8.3→25.0→41.7%`, `brier 0.506→0.436→0.391→0.381`)**.
- **Built-in negative control:** intentionally masked `byte_contract` stayed at **`0.0%` group consistency** across all four arms, isolating the gain strictly to cross-architecture invariant Gram consensus.
- **Honest next gaps:** `byte_contract` (`0%` — solve with HIRPA `<thought>` subroutine composition reusing `bit/xor/endian`), `abstention_trivia` (`37.5%` — solve with continual-learning slow-core / CMS + `Wake-Sleep`), and `seed=43` replication + longer `1600`-step consensus curve.
