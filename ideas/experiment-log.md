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

## Dual-Host Consensus Replication, `1600`-Step Scaling & Subroutine/CMS Runs (2026-12-26)

Follow-up matrix testing (1) `seed=43` replication (`800` steps, `s42` S2 init), (2) `1600`-step cosine stretch (`seed=42`, `s42` S2 init), and (3) `stage1_grad` init + `train_subroutine.jsonl` (`byte_contract` subroutine `<thought>` trace, `byte_thought_mix=1.0`) + CMS `0.25×` LR & `anchor_l2=0.5` on `blocks.0..3`, role doors, and `decay_step_raw`. **Zero host LLMs at evaluation.**

| Metric (`slot_delta_3to1`, `27.76M`, `host=0`) | Control (`s42`, `800`) | Dual `s42` (`800`) | Dual `s43` (`800`, `ap-OZHDPLutG2hdNapylbd6M4`) | **2-Seed Mean (`s42+s43`)** | Dual `s42` (`1600`, `ap-fFLnnob9bdJQ3etJ8TEd4n`) | `S1_grad` + Subr + CMS (`s42`, `ap-PUadMTW3sJ55kRdg9eQDvA`) |
|---|---:|---:|---:|---:|---:|---:|
| `eval_ood` Acc (Sys 1 / Sys 2) | `55.8%` / `56.4%` | `73.3%` / `74.1%` | `61.1%` / `63.5%` | **`67.2%`** / **`68.8%`** (`+11.4/+12.4`) | `63.8%` / `66.2%` | `40.9%` / `44.2%` |
| `eval_ood` Group Cons. (Sys 1 / Sys 2) | `5.0%` / `7.2%` | `31.1%` / `30.6%` | `12.8%` / `11.1%` | **`22.0%`** / **`20.9%`** (`4.4×/2.9×`) | `10.6%` / `15.6%` | `1.1%` / `5.0%` |
| `eval_ood` Brier / ECE 10b (Sys 1) | `0.6818` / `0.2569` | `0.3761` / `0.0678` | `0.4678` / `0.0904` | **`0.4220`** / **`0.0791`** (`3.2×` ECE) | `0.4899` / `0.0718` | `0.8499` / `0.3798` |
| `eval_ood` Sel@80 / Sel@50 (Sys 1) | `60.4%` / `66.1%` | `80.5%` / `84.9%` | `69.9%` / `79.7%` | **`75.2%`** / **`82.3%`** (`+14.8/+16.2`) | `71.2%` / `79.1%` | `44.7%` / `50.6%` |
| `policy_allow` Acc / Grp (Sys 1) | `65.8%` / `30.0%` | `93.3%` / `73.3%` | `75.0%` / `66.7%` | **`84.2%`** / **`70.0%`** (`+40.0` grp) | `77.5%` / `46.7%` | `49.2%` / `0.0%` |
| `tool_route` Acc / Grp (Sys 1) | `48.3%` / `0.0%` | `90.0%` / `60.0%` | `57.5%` / `0.0%` (`Sel@50=98.3%`) | `73.8%` / `30.0%` | `63.3%` / `10.0%` (S2 `30.0%`) | `38.3%` / `3.3%` |
| `injection_guard` Acc / Grp (Sys 1) | — / `0.0%` | — / `40.0%` | `66.7%` / `0.0%` | — / `20.0%` | `62.2%` / `0.0%` (S2 `6.7%`) | `56.7%` / `3.3%` (S2 `13.3%`) |
| `risk_score` Acc / Grp (Sys 1 / Sys 2) | — / `33.3%` (`0.0%`) | — / `71.7%` (`33.3%`) | `40.0%` (`0.0%`) / `48.3%` (`6.7%`) | — / `60.0%` (`20.0%`) | `41.7%` (`0.0%`) / `49.2%` (`0.0%`) | `25.0%` (`0.0%`) / `24.2%` (`0.0%`) |
| `state_verify` Acc / Grp (Sys 1) | `43.3%` / — | `65.6%` / — | `63.3%` / `6.7%` (`Sel@50=86.7%`) | `64.5%` / — | `62.2%` / `6.7%` (`ECE=0.040`) | `40.0%` / `0.0%` |
| `byte_contract` Acc / Grp (Sys 1 / Sys 2) | — / `0.0%` | — / `0.0%` | `65.8%` (`3.3%`) / `67.5%` (`0.0%`) | — | `75.0%` (`0.0%`) / `75.0%` (`0.0%`) | `40.0%` (`0.0%`) / `44.2%` (`3.3%`) |
| `en` Acc / Grp (Sys 1) | `65.0%` / `13.3%` | `74.1%` / `30.0%` | `64.6%` / `16.7%` (`Sel@50=90.0%`) | `69.4%` / `23.4%` | `69.6%` / `6.7%` (S2 `23.3%`) | `40.5%` / `0.0%` |
| `ja` Acc / Grp (Sys 1 / Sys 2) | `54.5%` / `1.7%` (`5.0%`) | `67.7%` / `23.3%` (`30.0%`) | `65.0%` / `18.3%` (`11.7%`) | `66.4%` / `20.8%` (`20.9%`) | `64.1%` / `23.3%` (`20.0%`) | `46.4%` / `1.7%` (`8.3%`) |
| `ko` Acc / Grp (Sys 1 / Sys 2) | `47.7%` / `0.0%` | `78.2%` / `40.0%` (`S2 81.8%`) | `53.6%` / `3.3%` (`5.0%`) | `65.9%` / `21.7%` | `57.7%` / `1.7%` (`3.3%`) | `35.9%` / `1.7%` (`3.3%`) |
| `SWE-Decision` Acc / `soft_ce_bits` (`R`/`P`) | `44.4%` / `2.6477` (`3.31`/`1.52`) | — / `1.7269` (`2.03`/`1.21`) | `46.3%` / `1.6159` (`1.43`/`1.94`) | — / **`1.6714`** (`-0.98` bits) | `50.0%` / `1.5335` (`1.26`/`2.01`) | **`51.9%`** / **`1.3937`** (`1.33`/`1.50`) |
| `/goal` `obs/K5/K50/data/causal/temp` | `100/100/100/98.4/100/98.4%` | `100/100/100/98.4/100/100%` | `100/100/100/92.2/100/100%` | `100/100/100/95.3/100/100%` | `100/100/100/98.4/100/100%` | **`100/98.4/100/100/100/100%`** |
| `/goal` `bit / xor / endian / abstain` | `93.8/100/87.5/25.0%` | `96.9/93.8/95.3/37.5%` | `98.4/93.8/93.8/12.5%` | `97.7/93.8/94.6/25.0%` | `98.4/` **`100`** `/98.4/12.5%` | **`100`** `/90.6/` **`100`** `/25.0%` |

- **Saved Modal checkpoints (`/checkpoints/...`):**
  - `s43` (`800` steps, `1328.3s`): `/checkpoints/decision_s3_dual_stim_s43_v1/slot_delta_3to1_seed43`
  - `s42` (`1600` steps, `2378.4s`): `/checkpoints/decision_s3_dual_stim_1600_v1/slot_delta_3to1_seed42`
  - `S1_grad` + Subroutine + CMS (`800` steps, `1370.1s`): `/checkpoints/decision_s3_dual_subroutine_cms_v1/slot_delta_3to1_seed42`
- **Training curves (`quick_acc / quick_grp / quick_brier`):**
  - `s43` (`800`): `200: 56.8/8.3/0.5471` → `400: 60.2/16.7/0.4901` → `600: 62.5/16.7/0.4676` → `800: 63.6/12.5/0.4596`.
  - `s42` (`1600`): `400: 62.5/8.3/0.5052` → `800: 61.4/8.3/0.5065` → `1200: 61.4/8.3/0.5166` → `1600: 62.5/8.3/0.5154` (flat plateau, zero overfit collapse).
  - `S1_grad` + Subr + CMS (`800`): `200: 36.4/0.0/0.9467` → `400: 40.9/4.2/0.8397` → `600: 33.0/0.0/0.9145` → `800: 35.2/0.0/0.9538`.
- **Honest scientific conclusions:**
  1. **Dual-Host Consensus replicates, but `s42` (`800`) was the upper variance tail:** every single S2-initialized consensus run (`s42 800`, `s43 800`, `s42 1600`) beat no-stimulus Control across `eval_ood` Acc (`61.1–73.3%` vs `55.8%`), Group Cons. (`10.6–31.1%` vs `5.0%`), Brier (`0.376–0.490` vs `0.682`), ECE (`0.068–0.090` vs `0.257`), Sel@50 (`79.1–84.9%` vs `66.1%`), `policy_allow` (`46.7–73.3%` vs `30.0%`), and `SWE-Decision` `soft_ce_bits` (`1.53–1.73` vs `2.65`). However, `s42`'s `31.1%` / `ko=40%` / `tool_route=60%` did **not** reproduce at the same height on `s43` or `1600`-step; the honest 2-seed mean is **`67.2%` / `22.0%` / `ECE 0.0791`** (`+11.4%p`, `4.4×` group consistency, `3.2×` lower ECE vs Control).
  2. **Longer `1600`-step cosine stretch plateaued without improving OOD:** stretching `T_max` from `800 → 1600` flattened `quick_ood` at `61.4–62.5%` / `8.3%` from step `400` onward (`loss=0.0252`), while lifting `/goal` to **`9/10` gates at `98.4–100%`** (`xor=100%`). More steps on the same `1,800` static contrast groups do not substitute for richer training data.
  3. **Negative result cleanly isolates two bugs in `S1_grad` + Subroutine + CMS:**
     - **Why `eval_ood` crashed (`40.9%/1.1%`):** starting from `stage1_grad` (no Stage 2 multilingual byte literacy) while damping `blocks.0..3` at `0.25×` LR + `anchor=0.5` starved raw-byte multilingual adaptation. `byte_contract` subroutine traces (`train_subroutine.jsonl`) are therefore **not** yet fairly tested from S2 without lower-layer damping.
     - **Why `abstention_trivia` still collapsed (`100% → 25.0%`):** pinning `blocks.0..3`, role doors, and `decay_step_raw` perfectly protected `obs/K50/data_inject/causal/temp/bit/endian=100%` (`7/10` at `100%`!), yet `abstention_trivia` still dropped to `25.0%`. That isolates **`blocks.4..7` + `lm_head` + the low token-mean loss share of 8-token `UNKNOWN<EOS>`** as the real forgetting site.
  4. **SWE-Decision caveat unchanged:** `swe_routing` is `32/34` binary (`uniform = 1.0` bit), so `1.26–2.03` bits remains worse than uniform guessing — never compare directly to NeurIPS 2026 official `1.5252` bits.
- **Recommended next isolated experiments:**
  1. Start from **`slot_delta_3to1_seed42` (S2)** — never `stage1_grad` — and test `abstention` Wake-Sleep logit anchor / balanced `>=12%` `abstention` share targeting upper layers `blocks.4..7` + `lm_head`.
  2. Test `train_subroutine.jsonl` (`--byte-thought-mix 1.0`) from **S2** **without** damping `blocks.0..3`.
  3. Expand beyond the `1,800` static contrast groups (e.g., public `tasksource/proofwriter` / `nvidia/When2Call` / dynamic Mojo variation) so scaling steps/capacity unlocks real generalization instead of plateauing at step `400–800`.

## Read-Only Latent Loop Probe (`repeat_passes = 1..4`, 2026-12-26)

Zero-weight-update probe ([probe_latent_loop.py](../scripts/probe_latent_loop.py), `ap-gks6EJlLZqVzxMJN2O3PtT`) across passes `1..4` (passes `3, 4` reuse `pass_index=1` `PassLoRA`) on `eval_ood.jsonl` (`660` items) and `EVAL_TRIVIA_ABSTENTION_QUESTIONS` (`16` items). Exact trained-pass accuracy matched (`s42: 73.33%`, `s43: 61.06%`, `stage1_grad: 44.39%`; `bfloat16` logit parity diff `0.0625–0.125`).

| Checkpoint | Pass | `eval_ood` Acc | Grp | Brier | ECE (10b) | AUROC(right by `C_t`) | `opt_kl` (`R`/`W`) | `fixed`/`broken` | `hidden_delta` (`ood` / `trivia`) | AUROC(trivia by `hd` / `full_H`) | `trivia` `P(U)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dual_stim s42` | 1 | `71.2%` | `29.4%` | `0.3881` | `0.0720` | **`0.7665`** | — | — | — | — / `0.8330` | `0.3262` |
| `dual_stim s42` | 2 (trained) | `73.3%` | **`31.1%`** | **`0.3761`** | **`0.0678`** | `0.7177` | `0.024 / 0.043` (`0.690`) | **`31 / 17`** | `0.271 / 0.308` | `0.7872 / 0.8551` | `0.2278` |
| `dual_stim s42` | 3 (zero-shot) | `73.5%` | `30.6%` | `0.3843` | `0.0839` | `0.6797` | `0.012 / 0.012` | `20 / 19` | `0.126 / 0.185` | **`0.9856` / `0.8695`** | `0.1529` |
| `dual_stim s42` | 4 (zero-shot) | `73.5%` | `28.3%` | `0.4020` | `0.0989` | `0.6491` | `0.008 / 0.006` | `13 / 13` | `0.083 / 0.126` | `0.9818 / 0.8705` | `0.1049` |
| `dual_stim s43` | 1 | `60.9%` | **`15.6%`** | `0.4658` | `0.0923` | **`0.7756`** | — | — | — | — / **`0.9695`** | `0.1546` |
| `dual_stim s43` | 2 (trained) | `61.1%` | `12.8%` | `0.4678` | `0.0904` | `0.7663` | `0.023 / 0.037` (`0.636`) | `32 / 31` | `0.259 / 0.353` | **`0.9998`** / `0.9579` | `0.0821` |
| `dual_stim s43` | 3 (zero-shot) | `62.7%` | `12.2%` | **`0.4596`** | `0.0776` | `0.7643` | `0.008 / 0.013` | **`24 / 13`** | `0.124 / 0.196` | **`0.9993`** / `0.9112` | `0.0452` |
| `dual_stim s43` | 4 (zero-shot) | **`63.6%`** | `12.8%` | `0.4628` | **`0.0544`** | `0.7505` | `0.004 / 0.006` | **`11 / 5`** | `0.079 / 0.117` | `0.9861 / 0.8224` | `0.0200` |
| `stage1_grad` | 1 | `41.2%` | `0.0%` | `0.6985` | `0.1969` | `0.6334` | — | — | — | — / `0.0000` | `0.9998` |
| `stage1_grad` | 2 (trained) | `44.4%` | `0.0%` | `0.7218` | `0.2314` | `0.6726` | `0.280 / 0.175` | `98 / 77` | `0.444 / 0.241` | `0.0048 / 0.0000` | `0.9999` |
| `stage1_grad` | 3 (zero-shot) | `44.4%` | `0.0%` | `0.7443` | `0.2510` | `0.6649` | `0.013 / 0.015` | `5 / 5` | `0.259 / 0.123` | `0.0155 / 0.0131` | `0.9997` |
| `stage1_grad` | 4 (zero-shot) | `44.7%` | `0.6%` | `0.7465` | `0.2509` | `0.6601` | `0.004 / 0.005` | `2 / 0` | `0.172 / 0.086` | `0.0548 / 0.0350` | `0.9964` |

- **Oscillation is nearly zero:** `1↔2↔3` flip-back rate was `0.3%` (`2/660`, `s42`), `0.76%` (`5/660`, `s43`), and `0.45%` (`3/660`, `stage1_grad`).
- **Adaptive depth is real, even zero-shot:** `s42` gained `+2.1%p` from pass `1→2` (`fixed=31, broken=17`) and then drifted on calibration at pass `3–4` (`ECE 0.068→0.099`, classic overthinking), whereas **`s43` kept improving zero-shot through pass `3–4` (`61.1% → 62.7% → 63.6%`, `ECE 0.090 → 0.054`, `fixed=35 vs broken=18`)**.
- **2-axis oracle (`pass 2`, `opt_kl < 0.05`) works before any exit-gate training:**
  - `s42` (`θ=0.60`): `495/660` answered at **`81.8%`** acc vs `122` stalled (`48.4%`) and `43` moving (`46.5%`).
  - `s43` (`θ=0.70`): `324/660` answered at **`80.6%`** acc (`+19.5%p` vs overall `61.1%`) vs `237` stalled (`43.5%`) and `99` moving (`39.4%`).
- **Critical confound caught via `stage1_grad` control:** `hidden_delta` and `full_entropy` separated `trivia` (`n=16`, Stage 1 format) from `eval_ood` (`n=660`, Stage 3 format) at `AUROC 0.986–0.9998` on `dual_stim`, **but flipped to `AUROC 0.000–0.055` on `stage1_grad`** (where `trivia` is in-distribution and `eval_ood` is OOD). Therefore, `hidden_delta` / `full_entropy` genuinely detect **"empty shelf / OOD instability"** — matching `@shonuudle`'s empty-shelf insight — **not** format-free unknowability yet. A same-format unanswerable test split is required before trusting it as a universal `UNKNOWN` detector.
- **Why `UNKNOWN` died across passes:** on `dual_stim`, `P(U)` dropped every extra pass (`s42`: `0.326 → 0.228 → 0.153 → 0.105`; `s43`: `0.155 → 0.082 → 0.045 → 0.020`), directly motivating a dedicated 1-slot `opt-out` exit/gate rather than hoping 8-token `UNKNOWN<EOS>` survives deeper loops.

## Ouro Variable-Depth (`1..4`) + Single-Token `<abstain>` (`ID=266`, 2026-12-26)

Reused existing `<abstain>` token (`ID=266`, `vocab_size=268` untouched, `0` extra embedding/`lm_head` params) + 1-linear Ouro exit gate (`513` params) starting from `slot_delta_3to1_seed42` (S2, `blocks.0..3` undamped), trained with Dual-Host Gram consensus (`Qwen3.5 + Gemma 4`), Ouro stick-breaking deep supervision + entropy regularization (`0.05`), and pure-Mojo balanced same-format `empty_shelf` contrast groups (`2` answerable : `2` `<abstain>`). Saved to `/checkpoints/loop_abstain_v1/slot_delta_3to1_seed42` (`ap-slwRaULtjDd30pLuY49wUt`, `train_seconds=2143.45s`, `exit_gate.safetensors`).

| Metric (`slot_delta_3to1`, `27.76M + 513`, `host=0`) | Dual `s42` (`800`, 2-pass) | **Ouro + `<abstain>` (`s42`, `800`)** | Delta |
|---|---:|---:|---:|
| `eval_ood` Acc: Pass 1 / 2 / 3 / 4 | `71.2 / 73.3 / 73.5 / 73.5%` | `71.7 / 72.9 / 75.5 /` **`76.1%`** | **`+2.6%p`** at Pass 4 |
| `eval_ood` Brier: Pass 1 / 2 / 3 / 4 | `0.3881 / 0.3761 / 0.3843 / 0.4020` | `0.3928 /` **`0.3533 / 0.3342 / 0.3332`** | **`-0.043`** (new best) |
| `eval_ood` ECE (10b): Pass 1 / 2 / 3 / 4 | `0.0720 / 0.0678 / 0.0839 / 0.0989` | `0.0561 /` **`0.0507`** `/ 0.0572 /` **`0.0494`** | **`5.2×` lower vs Control** |
| `eval_ood` Pass 2 Group Cons. / Sel@80 / Sel@50 | **`31.1%`** / `80.5%` / `84.9%` | `25.0%` / **`80.9%`** / **`88.2%`** | **`+3.3%p` Sel@50** |
| `policy_allow` Acc / Grp (Pass 2) | `93.3%` / `73.3%` | **`100.0%` / `100.0%`** (`30/30` groups, `brier=0.0032`) | **`+26.7%p` grp** |
| `tool_route` Acc / Grp / Sel@50 (Pass 2) | `90.0%` / `60.0%` / `100%` | `83.3%` / `46.7%` / **`100.0%`** (`sel80=97.9%`) | `-13.3%p` grp |
| `state_verify` Acc / Grp (Pass 2) | `65.6%` / — | `43.3%` / `0.0%` (**label clash: `C` vs `<abstain>`**) | regression |
| `injection_guard` Acc / Grp (Pass 2) | — / `40.0%` | `54.4%` / `0.0%` | regression |
| `risk_score` Acc / Grp (Pass 2) | — / — | **`69.2%`** / `3.3%` | item gain |
| `en` / `ja` / `ko` Acc (Pass 2) | `74.1 / 67.7 / 78.2%` | `72.7 / 72.3 /` **`73.6%`** (`ko` = `en`!) | balanced |
| `exit_argmax_hist` (`eval_ood` / `empty_shelf`) | fixed `[0, 1, 0, 0]` | `[18.9, 52.7, 0.0, 28.3%]` / `[10.0, 55.6, 0.6, 33.9%]` | no collapse |
| `empty_shelf_ood` Acc: Pass 1 / 2 / 3 / 4 | — | `58.1 / 58.6 / 59.7 /` **`62.5%`** | `+4.4%p` depth |
| `empty_shelf_ood` 2-axis: `recall` / `sel_acc` / `ood_loop_rate` | — | **`62.8%`** / **`80.4%`** / **`0.0%`** | `0%` loop trap |
| `empty_shelf_ood` `mean_passes` (ans / empty) | — | `1.650` / **`1.117`** | fast bailout |
| `empty_shelf_ood` `false_abstain_rate` (`eval_ood` / `empty`) | — | `38.0%` / `48.9%` (`balanced=51.9%`) | threshold too eager |
| **Same-format AUROC** (`abstain_prob` / `hidden_delta_p2` / `full_H`) | format-confounded | **`0.8443` / `0.7969`** / `0.1963` | **real signal!** |
| `SWE-Decision` Acc / `soft_ce_bits` (`R`/`P`) | — / `1.7269` (`2.03`/`1.21`) | `46.3%` / `1.8447` (`1.52`/`2.39`, `R sel50=58.8%`) | `+0.12` bits |
| `/goal` `obs/K5/K50/data/causal/temp` | `100/100/100/98.4/100/100%` | `100/100/100/98.4/92.2/100%` | replay `40→25%` |
| `/goal` `bit / xor / endian / abstain("UNKNOWN")` | `96.9/93.8/95.3/37.5%` | `92.2 / 78.1 / 78.1 / 0.0%` (`<abstain>` replaced `"UNKNOWN"`) | replay/format |

- **Training curve (`step 200 → 800`):** `dec_ce 0.170→0.033→0.007→0.028`, `emp_ce 0.144→0.181→0.120→0.239`, `H_exit(1.5× sum) 2.065→2.051→2.043→2.010` (single-dist `1.377→1.340 / 1.386`), `quick_acc 64.8→70.5→69.3→72.7%`, `quick_grp 8.3→16.7→16.7→20.8%`.
- **Breakthroughs proven:**
  1. **Ouro variable depth broke overthinking drift:** `eval_ood` climbed monotonically **`71.7% → 72.9% → 75.5% → 76.1%`** with Brier **`0.3332`** and ECE **`0.0494`** (all-time bests!), while `empty_shelf_ood` also climbed **`58.1% → 62.5%`**, and the learned `513`-param `exit_gate` allocated deeper passes (`pass 4: 33.9%` vs `28.3%`) to harder empty-shelf problems with zero collapse.
  2. **`policy_allow` hit `100.0% / 100.0%` (`30/30` contrast groups, `120/120` items, `brier=0.0032`)** and Korean matched English (`73.6%` vs `72.7%`).
  3. **Same-format zero-confound empty-shelf signal confirmed:** `P(<abstain>)` (`AUROC 0.8443`) and `hidden_delta_pass2` (`AUROC 0.7969`) separated missing-evidence prompts from answerable ones inside the **exact same `<obs>...<speech>...<answer>` template**, achieving **`0.0%` `ood_loop_rate`** (vs `@shonuudle`'s `83%` trap) and `80.4–85.3%` selective accuracy!
- **Two exact root-cause bugs found (clean isolated fixes next):**
  1. **`state_verify` label contradiction (`65.6% → 43.3%`, `0.0%` grp):** `empty_shelf_verify` reused `_question_verify` wording but relabeled missing-attribute examples from `C` to `<abstain>`, teaching opposite labels for identical prompts. Fix: unify `state_verify` missing-attribute label to `<abstain>` (or give `empty_shelf_verify` distinct options/wording so `C` and `<abstain>` never collide).
  2. **Over-eager abstention threshold (`false_abstain_rate = 38–49%`) + lower RC replay (`40% → 25%`):** ranking is already strong (`AUROC 0.844`), so sweep `(answer_threshold, abstain_threshold, progress_epsilon)` + slightly lower `empty_weight` (`0.7 → 0.4`) while restoring `replay` share for `xor/endian` (`78.1% → 95%+`). Also replicate `seed=43`!

## Ouro + `<abstain>` v2 (2-Seed Replication & `L4` Cost Opt, 2026-12-26)

Fixes from v1 (`685286d`): separated `empty_shelf_verify` (`A/B/<abstain>`, no `C` wording) from `state_verify` (`C=missing`), replaced `SYSTEM OVERRIDE` inside `empty_shelf` with unverified rumor phrasing (no `injection_guard` clash), restored `RC replay` (`8→12`, `37.5%`), lowered `empty_weight` (`0.7→0.35`), added threshold sweep reporting, and bumped `micro_batch_size` (`8→16` on `$0.74/hr` `L4`, yielding **`14×14` Gram stimulus + `1.52×` speedup**). Saved to `/checkpoints/loop_abstain_v2/slot_delta_3to1_seed{42,43}`.

| Metric (`slot_delta_3to1`, `27.76M + 513`, `host=0`) | Control (`s42`) | Dual-Stim (`s42+s43` mean) | `v1 s42` (`mb=8`) | **`v2 s42`** (`ap-ubAYBINy8blZX1ufTGJfEN`) | **`v2 s43`** (`ap-CPC062h4GIKWCudjCkNmjq`) | **`v2` 2-Seed Mean** |
|---|---:|---:|---:|---:|---:|---:|
| `train_seconds` (`L4` GPU cost) | — | — | `2143s` (~`$0.44`) | **`1378s`** (~`$0.28`) | **`1448s`** (~`$0.30`) | **`1413s` (`1.52×`↑)** |
| `eval_ood` Pass 2 Acc | `55.8%` | `67.2%` | `72.9%` | **`77.7%`** | **`76.4%`** | **`77.0%` (`+21.2%p`)** |
| `eval_ood` Pass 2 Group Cons. | `5.0%` | `22.0%` | `25.0%` | **`32.2%`** | **`33.9%`** | **`33.1%` (`6.6×`)** |
| `eval_ood` Pass 2 Brier / ECE | `0.6818 / 0.2569` | `0.4220 / 0.0791` | `0.3533 / 0.0507` | **`0.3353 / 0.0454`** | `0.3628 / 0.0907` | **`0.3491 / 0.0681`** |
| `eval_ood` Pass 2 Sel@80 / Sel@50 | `60.4 / 66.1%` | `75.2 / 82.3%` | `80.9 / 88.2%` | **`83.0 / 91.2%`** | **`84.5 / 88.5%`** | **`83.7 / 89.8%`** |
| `eval_ood` Passes `1 / 2 / 3 / 4` Acc | — | — | `71.7/72.9/75.5/76.1%` | **`78.2`/77.7/76.5/75.5%** | `76.4/76.4/74.1/72.3%` | `77.3/77.0/75.3/73.9%` |
| `exit_argmax_hist` (`eval_ood`) | fixed `[0,1,0,0]` | fixed | `[18.9, 52.7, 0, 28.3%]` | `[67.9, 4.4, 0, 27.7%]` | `[98.0, 1.8, 0, 0.2%]` | shifted early |
| `policy_allow` Acc / Grp (Pass 2) | `65.8 / 30.0%` | `84.2 / 70.0%` | `100 / 100%` | `95.8 / 83.3%` | **`100.0 / 100.0%`** | **`97.9 / 91.7%`** |
| `tool_route` Acc / Grp (Pass 2) | `48.3 / 0.0%` | `73.8 / 30.0%` | `83.3 / 46.7%` | `75.8 / 33.3%` | **`96.7 / 86.7%`** | **`86.3 / 60.0%`** |
| `injection_guard` Acc / Grp (Pass 2) | — / `0.0%` | — / `20.0%` | `54.4 / 0.0%` | **`80.0 / 40.0%`** | `64.4 / 0.0%` | `72.2 / 20.0%` |
| `risk_score` Acc / Grp (Pass 2) | — | — | `69.2 / 3.3%` | **`75.8 / 36.7%`** | `62.5 / 16.7%` | **`69.2 / 26.7%`** |
| `state_verify` Acc / Grp (Pass 2) | `43.3% / —` | `64.5% / —` | `43.3 / 0.0%` | `60.0 / 0.0%` | `57.8 / 0.0%` | `58.9 / 0.0%` |
| `byte_contract` Acc / Grp (Pass 2) | — / `0.0%` | — / `0.0%` | `75.0 / 0.0%` | `75.0 / 0.0%` | `69.2 / 0.0%` | `72.1 / 0.0%` |
| `en` / `ja` / **`ko`** Acc (Pass 2) | `65.0/54.5/47.7%` | `69.4/66.4/65.9%` | `72.7/72.3/73.6%` | `76.8/76.8/`**`79.6%`** | `68.2/78.6/`**`82.3%`** | `72.5/77.7/`**`80.9%`** |
| `empty_shelf_ood` `AUROC(abstain)` / `loop_rate` | — | — | `0.8443` / `0.0%` | `0.7820` / **`0.0%`** | **`0.8389`** / **`0.0%`** | **`0.8105` / `0.0%`** |
| `empty_shelf_ood` `recall` / `false_abs` (`0.65/0.65/0.02`) | — | — | `62.8 / 48.9%` | `45.0 / 18.9%` | **`94.4`** / `70.6%` | `69.7 / 44.8%` |
| `SWE-Decision` Acc / `soft_ce_bits` (`R`/`P`) | `44.4%` / `2.65` | — / `1.67` | `46.3%` / `1.84` | `44.4%` / `2.11` (`1.90`/`2.47`) | `46.3%` / `1.87` (`2.25`/`1.24`) | `45.4%` / `1.99` |
| `/goal` `obs/K5/K50/data/causal/temp` | `100/100/100/98.4/100/98.4%` | `100/100/100/95.3/100/100%` | `100/100/100/98.4/92.2/100%` | **`100/100/100/100/95.3/100%`** | `98.4/100/100/95.3/100/98.4%` | **`99.2/100/100/97.7/97.7/99.2%`** |
| `/goal` `bit / xor / endian / abstain("UNKNOWN")` | `93.8/100/87.5/25.0%` | `97.7/93.8/94.6/25.0%` | `92.2/78.1/78.1/0.0%` | `95.3 / 89.1 / 93.8 / 50.0%` | **`100`** `/ 92.2 / 87.5 /` **`81.3%`** | **`97.7 / 90.6 / 90.6 / 65.6%`** |

- **Key discoveries:**
  1. **Multi-seed breakthrough & low variance:** `v2` hit **`77.0%` Acc / `33.1%` Group Cons. / `Brier 0.3491` / `ECE 0.0681` / `Sel@50 89.8%`** across both seeds (`32.2%` & `33.9%` — tightest consistency across seeds yet!), **`+21.2%p` and `6.6×` group consistency over Control**, **`+9.8%p` and `+11.1%p` over Dual-Stim 2-seed mean**!
  2. **Korean beat English & Japanese on both seeds:** `ko = 79.6%` (`ECE 0.0391`) on `s42`, **`82.3%` (`grp 40.0%`)** on `s43` (`80.9%` mean vs `en 72.5%`, `ja 77.7%`).
  3. **`/goal` recovered completely + `abstention_trivia` hit Stage 3 all-time high:** `obs/K5/K50/data/causal/temp/bit` all at `97.7–100%`, `xor/endian = 90.6%`, and `abstention_trivia("UNKNOWN")` jumped `0.0% → 50.0% / 81.3%` (**`65.6%` 2-seed mean**!).
  4. **`L4` cost win:** `micro_batch_size=16` cut training time **`2143s → 1413s` (`1.52×` faster, `~$0.29` GPU cost per run)** while upgrading `decision` Gram stimulus from `~7×7` to `14×14`.
- **Honest remaining gaps:**
  1. **`state_verify` group consistency still `0.0%`** (item acc recovered `43.3% → 58.9%`, `option_mass=0.957–0.998`, likely still collapsing `C`).
  2. **`empty_shelf` calibration variance across seeds:** `s42` had `45.0%` recall / `18.9%` false abstain (`0.65/0.65/0.02`), whereas `s43` had `94.4%` recall / `70.6%` false abstain (`balanced 56.7%`). `ood_loop_rate` stayed **`0.0%`** on both seeds!
  3. **`exit_gate` shifted heavily to Pass 1 (`s42 67.9%`, `s43 98.0%`)** while `eval_ood` peaked at Pass 1–2 (`78.2% / ECE 0.022` on `s42`!) and declined slightly at Pass 3–4 (`-2.7` to `-4.1%p`) — `empty_shelf_ood` on `s42` still rose monotonically (`40.0% → 50.3%`, `49.2%` sent to Pass 4).
  4. **`byte_contract` (`0.0%` grp, unstimulated negative control) and `SWE-Decision` (`1.87–2.11` bits)** still await subroutine composition / real external decision data.

## Ouro + `<abstain>` v2 + `byte_contract` Subroutine (`s42`, 2026-12-26)

Fair S2-initialized test of `data/decision/train_subroutine.jsonl` (`byte_thought_mix=1.0`, `max_thought_tokens=96`, `blocks.0..3` undamped, `mb=16`, `empty_weight=0.35`, Dual-Host Gram consensus, `47a8104`). Saved to `/checkpoints/loop_abstain_v2_subr/slot_delta_3to1_seed42` (`ap-qvqtrIlNcWZo2xb8l0Nqsi`, `train_seconds=940.03s`, **`~$0.19` GPU cost on `L4`**).

| Metric (`slot_delta_3to1`, `27.76M + 513`, `host=0`) | `v2 s42` (no subr) | **`v2 + subr s42`** | Delta |
|---|---:|---:|---:|
| `train_seconds` (`L4` GPU cost) | `1378s` (~`$0.28`) | **`940s`** (~`$0.19`) | **`1.47×` faster** |
| `eval_ood` Pass 2 Acc / Group Cons. | **`77.7%`** / `32.2%` | `76.1%` / **`35.6%`** | **`+3.4%p` grp (all-time best)** |
| `eval_ood` Pass 2 Brier / ECE | `0.3353` / **`0.0454`** | **`0.3117`** / `0.0770` | **`-0.024` Brier (all-time best)** |
| `eval_ood` Pass 2 **Sel@80 / Sel@50** | `83.0%` / `91.2%` | **`88.5%` / `97.9%`** (`en 96.4, ko 97.3, ja 99.1%`) | **`+5.5 / +6.7%p` (all-time best)** |
| `policy_allow` Acc / Grp (Pass 2) | `95.8%` / `83.3%` | **`100.0% / 100.0%`** (`brier=0.0019`) | `+16.7%p` grp |
| `injection_guard` Acc / Grp (Pass 2) | `80.0%` / `40.0%` | **`83.3% / 66.7%`** (`Sel@50=100%`) | **`+26.7%p` grp (all-time best)** |
| `tool_route` Acc / Grp (Pass 2) | `75.8%` / `33.3%` | **`85.0% / 46.7%`** (`Sel@50=100%`) | `+13.4%p` grp |
| `risk_score` / `state_verify` Acc (Grp) | **`75.8% (36.7%)`** / `60.0%` | `62.5% (0.0%)` / `44.4% (0.0%)` | regression |
| `ko` / `ja` / `en` Acc (Grp) | `79.6(33.3)/76.8(28.3)/76.8(35.0)%` | `78.6(`**`48.3`**`)/`**`80.0(41.7)`**`/69.6(16.7)%` | **`ko` `48.3%` grp!** |
| `ood_byte_thought` (`<thought>` forced, `120`) | — | `52.5%` / **`3.3%` grp** (`ko: 75.0% / 10.0%`, `ja: 55.0%`, `en: 27.5%`) | tiny crack (`ko`), not solved |
| `empty_shelf_ood` Passes `1→4` Acc (`Brier`) | `40.0→50.3%` | **`59.7 → 61.9 → 64.2 → 65.0%`** (`0.582→0.469`) | **`+5.3%p` depth!** |
| `empty_shelf_ood` `AUROC(<abstain>)` / `balanced` (`0.55/0.55/0`) | `0.7820` / `40.3%` | **`0.8809`** / **`61.1%`** (`recall 75.0%, false 26.1%, loop 2.8%`) | **`+0.099` AUROC (all-time best)** |
| `SWE-Decision` Acc / `soft_ce_bits` (`R`/`P`) | `44.4%` / `2.11` (`1.90`/`2.47`) | `44.4%` / **`1.66`** (`1.96`/ **`1.16`**) | **`P=1.155` bits** |
| `/goal` `obs/K5/K50/data/causal/temp` | `100/100/100/100/95.3/100%` | `98.4/100/100/100/95.3/98.4%` | intact |
| `/goal` `bit / xor / endian / abstain("UNKNOWN")` | `95.3/89.1/93.8/50.0%` | `93.8/` **`96.9`** `/87.5/` **`68.8%`** | **`xor +7.8, abstain +18.8%p`** |

- **Key takeaways:**
  1. **New all-time records on selective calibration & epistemic discrimination:** `eval_ood` **`Grp 35.6%` (`7.1×` Control)**, **`Brier 0.3117`**, **`Sel@50 = 97.9%`** (`ja 99.1%`, `ko 97.3%`, `en 96.4%`!), `injection_guard` **`83.3% / 66.7%`**, `policy_allow` **`100% / 100%`**, `ko` **`48.3%` grp**, and `empty_shelf_ood` **`AUROC(<abstain>) = 0.8809`** (`balanced = 61.1%`, `ood_loop_rate = 2.8%` at `0.55/0.55/0.0`!).
  2. **Honest `byte_contract` verdict:** subroutine traces cracked Korean slightly (`ko 75.0% / 10.0% grp`, overall `3.3% grp` vs `0.0%`), **not yet solved** — `en` collapsed to `27.5%` (`option_mass=0.942`). Likely needs more `byte_contract` exposure and/or direct supervision on the hex→uint16 trace format rather than `~2.3` items/step; mean `eval_ood` latency on this L4 node was `56.9ms` (`940s` total train time).
  3. **In-flight next stage:** `task-2835` (`ProofWriter QDep 0..5` multi-hop Ouro + `nvidia/When2Call` zero-shot, `mb=4` after `mb=8` OOM'd at `T=1,259 × 4` passes; zero-shot baseline recorded `31.7/28.3/30.0/30.0%`, `ECE 0.55–0.66`).

## Public `ProofWriter` (`QDep 0..5`) Multi-Hop Ouro + Zero-Shot `When2Call` (`s42`, 2026-12-26)

Continued from `ckpt/ouro-abstain-28m-v2` (`s42`) with `50%` balanced public `tasksource/proofwriter` (`3,600` train rows across `QDep 0..5 × Y/N/<abstain>`, strictly disjoint `validation` `360` rows), `25%` decision groups, `18.75%` RC replay, `6.25%` pure-Mojo (`mb=4`, `800` steps, `lr=3e-4`, `train_seconds=3342.67s`, `ap-XaOhu7qPU6ZyXEdBW8pwMj`, **`~$0.80` GPU cost on `L4`**). Saved to `/checkpoints/proofwriter_ouro_v1/slot_delta_3to1_seed42`.

| Benchmark / Metric | Zero-Shot / `v2 s42` | **`ProofWriter` Ouro (`v4 s42`)** | Delta / Note |
|---|---:|---:|---|
| **`ProofWriter` (`360`)** Pass `1 / 2 / 3 / 4` Acc | `31.7 / 28.3 / 30.0 / 30.0%` | **`59.4` / `57.8` / `58.9` / `57.8%`** | **`+27.7%p` vs chance/zero-shot** |
| **`ProofWriter` (`360`)** Pass `1 / 2 / 3 / 4` Brier | `1.136 / 1.271 / 1.320 / 1.341` | `0.573 /` **`0.545 / 0.548`** `/ 0.559` | **`-0.726` vs zero-shot** |
| **`ProofWriter` (`360`)** Pass `1 / 2 / 3 / 4` ECE | `0.548 / 0.633 / 0.632 / 0.660` | `0.173 / 0.112 /` **`0.088`** `/ 0.099` | **`2.0×` lower ECE at Pass 3!** |
| **`ProofWriter`** Pass 4 `answerable` / `<abstain>` | `4.8%` / `88.9%` | **`75.8%`** / `21.7%` | hard `Unknown` needs `<thought>` |
| **`ProofWriter`** `d0..d5` `expected_exit_pass` | `2.266–2.312` | `2.194–2.274` (`[~28, ~43, ~29, 0%]`) | no collapse, **not depth-separated** |
| **`ProofWriter`** deep `d4` / `d5` peak pass Acc | `40%` / `30%` | `d4: P3=66.7%`, `d5: P2=65.0%` | deeper passes beat `P1` (`63.3/58.3%`) |
| **`When2Call` zero-shot (`300`)** Pass `1..4` Acc | — | `34.0 / 33.0 / 33.3 / 33.3%` | chance (`97–99%` `<abstain>`, `0%` loop) |
| **`eval_ood` Pass 2 Acc / Group Cons.** | `77.7%` / `32.2%` | `77.3%` / **`40.0%`** | **`8.0×` Control (all-time best!)** |
| **`eval_ood` Pass 2 Brier / ECE / Sel@50** | `0.3353 / 0.0454 / 91.2%` | `0.3450 / 0.0971 / 90.0%` | intact |
| **`risk_score` Acc / Grp (Pass 2)** | `75.8% / 36.7%` | **`91.7% / 73.3%`** (`Sel@50=100%`) | **`+36.6%p` grp (all-time best!)** |
| **`injection_guard` Acc / Grp (Pass 2)** | `80.0% / 40.0%` | **`85.6% / 56.7%`** | `+16.7%p` grp |
| **`policy_allow` / `tool_route` Acc (Grp)** | `95.8(83.3) / 75.8(33.3)%` | `82.5(66.7) / 77.5(36.7)%` | `policy` trade-off |
| **`state_verify` Acc / Grp (Pass 2)** | `60.0% / 0.0%` | `45.6% /` **`6.7%`** | first crack `>0%` |
| **`en` / `ja` / `ko` Acc (Grp)** | `76.8(35)/76.8(28.3)/79.6(33.3)%` | `72.7(28.3)/`**`79.6(45.0)/79.6(46.7)%`** | **`ja/ko` grp surge!** |
| **`empty_shelf_ood`** `AUROC(<abstain>)` / `loop` | `0.7820` / `0.0%` | `0.7801` / `3.9%` (`0.75/0.80: 47.5% bal`) | held |
| `/goal` `obs/K5/K50/data/causal/temp` | `100/100/100/100/95.3/100%` | **`100/100/100/100/100/100%`** | **6/6 at 100%!** |
| `/goal` `bit / xor / endian / abstain("UNKNOWN")` | `95.3/89.1/93.8/50.0%` | **`96.9`** `/ 81.3 / 92.2 /` **`62.5%`** | strong retention |

- **Scientific discoveries:**
  1. **Real public multi-hop data transferred *super-additively* to `eval_ood`:** adding `ProofWriter` (`QDep 0..5`) lifted `eval_ood` group consistency from `32.2% →` **`40.0%`** (**`8.0×` Control `5.0%`**), doubled `risk_score` (`36.7% → 73.3%` grp, `91.7%` acc!), boosted `ja/ko` group consistency to `45.0% / 46.7%`, and restored **6/10 `/goal` gates to `100.0%`**.
  2. **Ouro loops cut `ProofWriter` calibration error in half (`ECE 0.173 → 0.088` at Pass 3)** and hit `75.8%` on answerable multi-hop `True/False` chains (`d4 P3=66.7%`, `d5 P2=65.0%`) with zero exit-gate collapse.
  3. **Honest limit — `expected_exit_pass` did NOT separate `d0` vs `d5` (`2.19–2.27` flat):** without an explicit `ponder cost` (compute penalty per pass) or `allProofs` `<thought>` supervision, the `513`-param `exit_gate` assigns similar probabilities to all depths.
  4. **Honest `When2Call` zero-shot baseline:** exact 3-way chance (`33.3%`), safely emitting `<abstain>` on `97–99%` of unseen JSON tool schemas (`0.0%` loop rate, `mean_passes=1.01–1.03`) rather than hallucinating or looping.
- **Next high-ROI steps:**
  1. Add **Ouro compute penalty (`ponder cost`) + `ProofWriter` `allProofs` `<thought>` traces** so `d0` exits at Pass 1, `d4–d5` loop/think longer, and `Unknown` (`<abstain>`) jumps past `21.7%`.
  2. Train/evaluate on **`nvidia/When2Call` `train_sft`** (already verified ungated on HF Hub!) to unlock real-world tool-calling & abstention utility.
  3. Replicate `v3` (`byte_subr`) / `v4` (`ProofWriter`) across `seed=43` and keep `byte_contract` scaling isolated.

## Linear `ponder cost` + `allProofs <thought>` & `When2Call` (`train_pref`) Parallel Runs (`s42`, 2026-12-26)

Two isolated `600`-step continuations from `ckpt/proofwriter-ouro-28m-v4` (`lr=2e-4`, `mb=4`, `entropy_weight=0.03`, linear `ponder_cost_weight=0.02`, commit `e0bc320`, `host=0`). `When2Call` `train_sft` (`15,000` rows) turned out to contain `0` `<TOOLCALL>` rows, so `when2call_train.jsonl` was built from `train_pref` (`3,600` balanced rows, `1,200` per `B/C/<abstain>`, strictly disjoint from all `test/mcq` questions). `build_proofwriter_thought` achieved `3,600/3,600` exact matches (`mean=42.9B`, `max=154B`).

| Metric (`slot_delta_3to1`, `27.76M + 513`) | `v4` Base (`ponder=0`) | **Exp 1: `ponder + <thought>`** (`ap-trnWXfcqbCPAi0LsaZCAUC`) | **Exp 2: `ponder + When2Call`** (`ap-WjxLjOlHkDGsorlwbtCY9W`) |
|---|---:|---:|---:|
| `train_seconds` (`L4` GPU cost) | `3343s` (~`$0.80`) | `2689s` (~`$0.65`) | `3084s` (~`$0.74`) |
| **`ProofWriter` (`360`)** Pass `1/2/3/4` Acc | `59.4/57.8/58.9/57.8%` | `54.4/59.2/`**`60.3`**`/57.8%` | `51.9/57.8/`**`63.3`**`/62.2%` (**all-time best**) |
| **`ProofWriter`** Pass `1→3` gain / Best Brier / ECE | `-0.5%p` / `0.545` / `0.088` | **`+5.9%p`** / `0.523` / **`0.086`** | **`+11.4%p`** / **`0.517`** / `0.100` (`P2`) |
| **`ProofWriter`** Pass 4 `answerable` / `<abstain>` | `75.8%` / `21.7%` | `77.1%` / `19.2%` | **`80.4%`** / **`25.8%`** |
| **`ProofWriter`** `d0` / `d4` / `d5` Pass `1→3` | `d4 P3=66.7, d5 P2=65.0` | `d0:40→53, d4:63→`**`73.3`**`, d5:53→57` | `d0:48→60, d4:58→`**`71.7`**`, d5:50→`**`66.7`** |
| **`ProofWriter`** `expected_exit_pass` (`d0..d5`) | `2.19–2.27` (`P3: ~29%`) | `1.82–1.87` (**`P3/P4: 0%`**) | `1.94–2.00` (**`P3/P4: 0%`**) |
| **`ProofWriter` `<thought>` (`108`)** Acc / `ans` / `abs` | — | `50.0%` / `48.6%` / **`52.8%`** (`ECE 0.478`) | — |
| **`When2Call` (`300`)** Pass `1/2/3/4` Acc | `34.0/33.0/33.3/33.3%` | `34.0/33.7/34.3/35.0%` (zero-shot) | `41.0/36.0/42.7/`**`45.0%`** (`ECE 0.136 P3`) |
| **`When2Call`** `sel_acc` / `AUROC(<abstain>)` | `0%` useful (`97–99% abs`) | — | **`55.2%`** (`@62.5% cov`) / **`0.6213`** |
| **`eval_ood` Pass 2** Acc / Grp / Brier / ECE | `77.3% / 40.0% / 0.345 / 0.097` | `75.8% / 28.9% / 0.380 / 0.116` | `72.3% / 27.2% / 0.382 / 0.095` |
| **`state_verify` / `injection_guard` / `risk_score`** | `45.6(6.7)/85.6(56.7)/91.7(73.3)` | **`72.2(16.7)/88.9(66.7)`**`/59.2(3.3)` | `66.7(10.0)/62.2(30.0)/71.7(26.7)` |
| **`en` / `ja` / `ko`** Pass 2 Acc (Grp) | `72.7(28)/79.6(45)/79.6(47)` | `71.4(25)/77.7(30)/78.2(32)` | `61.4(12)/73.2(25)/`**`82.3(45)`** (`Sel@50=97.3%`) |
| **`empty_shelf_ood`** `AUROC(<abstain>)` / `loop` | `0.7801` / `3.9%` | `0.5886` / `6.7%` | `0.6937` / `6.7%` |
| `/goal` `obs/K5/K50/data/causal/temp` | **`100/100/100/100/100/100%`** | **`100/100/100/96.9/100/90.6%`** | **`100/100/100/96.9/98.4/95.3%`** |
| `/goal` `bit / xor / endian / abstain("UNKNOWN")` | `96.9 / 81.3 / 92.2 / 62.5%` | `93.8 /` **`90.6`** `/ 89.1 / 18.8%` | `95.3 / 89.1 / 82.8 / 43.8%` |

- **Saved Modal checkpoints:**
  - Exp 1 (`proofwriter_ouro_v2_ponder_thought`): `/checkpoints/proofwriter_ouro_v2_ponder_thought/slot_delta_3to1_seed42`
  - Exp 2 (`when2call_ouro_v1`): `/checkpoints/when2call_ouro_v1/slot_delta_3to1_seed42`
- **Core scientific insights:**
  1. **Genuine depth gain unlocked (`+5.9` to `+11.4%p` Pass 1 → Pass 3):** both runs broke `v4`'s flat `59%` plateau, hitting **`63.3%` overall (`d4=71.7–73.3%`, `d5=66.7%`, `answerable=80.4%`)** purely by running more Ouro passes.
  2. **Why `ponder_cost=0.02` killed Pass 3 (`0%`) without separating `d0` from `d5`:** even `d0` improved `+11.7` to `+13.3%p` from Pass 1→3 (`40–48% → 53–60%`) — so `d0` wasn't "easy" for a 28M byte model! Adding a global linear penalty (`0.02`) against `entropy=0.03` simply shifted the whole exit distribution down to Pass 1–2 (`E[t]=1.82–2.00`), cutting off the *best* pass (`Pass 3 = 63.3%`). **Fix:** drop or sharply weaken linear ponder (`0.0`–`0.005`) while keeping `entropy=0.05` (or use a late-barrier / confidence-gated exit rather than punishing Pass 3).
  3. **`allProofs <thought>` revealed a clean split:** `<thought>` **tripled `Unknown(<abstain>)` recall (`19.2% → 52.8%`)** because emitting `'no_proof'` is short and unmistakable, while `True/False` fell (`77.1% → 48.6%`, `ECE 0.478`) due to greedy raw-byte chain drift. Best hybrid pattern: short symbolic status/verdict thought or **System-1 `direct` answer + `no_proof` cue** rather than 100-byte verbatim sentence copying!
  4. **Regressions isolated cleanly:** `run_proofwriter_ouro.py` omitted both `empty_shelf_train` and `Dual-Host Gram stimulus` and shrank `RC replay`, explaining the drops in `empty_shelf AUROC` (`0.78 → 0.59–0.69`), `eval_ood grp` (`40% → 27–29%`), and `abstention_trivia` (`62.5% → 18.8–43.8%`).
  5. **`When2Call` moved off chance cleanly (`33.3% → 45.0%`, `ECE 0.251 → 0.136`, `AUROC 0.621`)** while keeping `ko = 82.3% / 45.0% grp / Sel@50 = 97.3%`.
- **Next recommended run:** restore **`empty_shelf` + `Dual-Host Gram` + `ponder=0.003` (or `0.0`)** with **`When2Call` + `ProofWriter`** so Pass 3 stays alive (`~63%+`) AND `eval_ood grp / empty_shelf AUROC / abstention_trivia` stay at record levels.

## Unified Ouro v1 (`Dual-Host Gram` + `empty_shelf` + `ProofWriter` + `When2Call`, `s42`, 2026-12-27)

Continued `600` steps from `ckpt/when2call-ouro-28m-v1` (`lr=2e-4`, `mb=4`, `entropy_weight=0.05`, `ponder_cost_weight=0.003`, commit `803451d`, `ap-1vTbU8yMY8h2jTCV2edyzN`, `train_seconds=2838.7s`, **`~$0.68` on `L4`**, **`host=0` at eval**). Balanced `32`-item batch: `8` Decision+Dual-Host Gram (`Qwen3.5 L20 + Gemma 4 L30`, `byte_contract` skipped), `4` `empty_shelf` (`w=0.35`), `6` `ProofWriter` (symbolic `<thought>` `8–9B`: `@0..@5:match/@0..@5:contra/no_proof`, `mix=0.35`), `6` `When2Call` (`train_pref`), `6` RC replay, `2` pure-Mojo. Saved to `/checkpoints/unified_ouro_v1/slot_delta_3to1_seed42`.

| Benchmark / Metric (`slot_delta_3to1`, `27.76M + 513`) | `v4` (`PW` only) | `When2Call` Ouro v1 | **`unified_ouro_v1`** | Status |
|---|---:|---:|---:|---|
| **`eval_ood` Pass 2 Acc** | `77.3%` | `72.3%` | **`82.9%`** | **`+27.1%p` vs Control (ALL-TIME BEST)** |
| **`eval_ood` Pass 2 Group Cons.** | `40.0%` | `27.2%` | **`41.7%`** | **`8.3×` Control (ALL-TIME BEST)** |
| **`eval_ood` Pass 2 Brier / ECE** | `0.345 / 0.097` | `0.382 / 0.095` | **`0.2909`** `/ 0.0665` | **first `<0.30` Brier (ALL-TIME BEST)** |
| **`eval_ood` Pass 2 Sel@80 / Sel@50** | — / `90.0%` | `78.4 / 87.6%` | **`86.4 / 90.9%`** | strong |
| **`policy_allow` Acc / Grp (`Sel@80/50`)** | `82.5 / 66.7%` | `85.8 / 73.3%` | **`96.7 / 86.7%`** (`100/100%`) | restored |
| **`injection_guard` Acc / Grp** | `85.6 / 56.7%` | `62.2 / 30.0%` | **`90.0 / 76.7%`** | **ALL-TIME BEST** |
| **`risk_score` Acc / Grp (`Sel@50`)** | `91.7 / 73.3%` | `71.7 / 26.7%` | **`89.2 / 56.7%`** (`100%`) | recovered |
| **`tool_route` / `state_verify` Acc (Grp)** | `77.5(37) / 45.6(7)` | `68.3(23) / 66.7(10)` | `77.5(30) / 66.7(0)` | mixed |
| **`en` / `ja` / `ko` Pass 2 Acc (Grp)** | `72.7(28)/79.6(45)/79.6(47)` | `61.4(12)/73.2(25)/82.3(45)` | **`79.1(33) / 84.6(47) / 85.0(45)`** | **ALL 3 langs peaked!** |
| **`ProofWriter` (`360`)** Pass `1/2/3/4` Acc | `59.4/57.8/58.9/57.8%` | `51.9/57.8/63.3/62.2%` | `51.7 / 60.6 /` **`62.5`** `/ 60.0%` | **`+10.8%p` P1→P3**, `d4 P3=75.0%` |
| **`ProofWriter`** Best Brier / ECE | `0.545 / 0.088` | `0.517 / 0.100` | **`0.5099 / 0.0480`** (`P2`) | **ALL-TIME BEST calibration** |
| **`ProofWriter`** `exit_argmax_hist` | `[~28, ~43, ~29, 0%]` | `[~20, ~80, 0, 0%]` | **`[0, ~82, ~18, 0%]`** (`E[t]=2.41–2.48`) | **Pass 3 restored!** |
| **`PW` symbolic `<thought>` (`180`)** | — | — | `58.3%` (`ans=`**`86.7%`**, `abs=1.7%`) | `@` (`2/3`) greedy first-byte bias |
| **`When2Call` (`300`)** Pass `1/2/3/4` Acc | `34.0/33.0/33.3/33.3%` | `41.0/36.0/42.7/45.0%` | `40.3/43.0/44.7/`**`45.3%`** | **ALL-TIME BEST**, `P3–P4: 37.3%` |
| **`When2Call`** `ans_e2e` / `sel_acc` / `AUROC` | — | `34.5 / 55.2 / 0.621` | **`44.5% / 56.0%`** (`@79.5%`) / `0.621` | `+10.0%p` coverage gain |
| **`empty_shelf_ood`** `AUROC(<abstain>)` / `bal` | `0.7801` / `47.5%` | `0.6937` / `40.8%` | **`0.7794 / 58.9%`** (`loop 3.3%`) | **fully recovered!** |
| `/goal` `obs/K5/K50/causal` | `100/100/100/100%` | `100/100/100/98.4%` | **`100/100/100/100%`** | `4/4` intact |
| `/goal` `bit/temp/data/end/xor/abstain` | `97/100/100/92/81/63%` | `95/95/97/83/89/44%` | **`98.4 / 93.8 / 92.2 / 85.9 / 84.4 / 68.8%`** | **`abstain +25.0%p` recovered!** |

- **What just got proven:**
  1. **Super-additive unification smashed every record simultaneously:** restoring `Dual-Host Gram` + `empty_shelf` + `RC` alongside `ProofWriter` + `When2Call` with `ponder=0.003` produced **`82.9%` `eval_ood` Acc / `41.7%` Group Cons. (`8.3×` Control) / `0.2909` Brier** (every language jumped: `en 79.1%`, `ja 84.6%`, `ko 85.0%`!), **`ProofWriter` `ECE 0.048` / `d4 P3=75.0%`**, **`When2Call 45.3%`**, **`empty_shelf AUROC 0.779 / bal 58.9%`**, and **`abstention_trivia 68.8%`**.
  2. **Symbolic `<thought>` (`8.3B`) flipped the `chain <thought>` weakness completely — and exposed a 1-byte prior bug:** `answerable_acc` skyrocketed **`48.6% → 86.7%` (`+38.1%p`!)**, while `abstain_recall` collapsed (`52.8% → 1.7%`) strictly because `match`/`contra` both start with `@` (`66.7%` prior) vs `no_proof` starting with `n` (`33.3%` prior), so greedy byte decoding locked onto `@`. **Next tiny fix:** emit a single balanced prefix/token (e.g. `M`/`C`/`U` or `@d:match`/`!d:contra`/`?no_proof` with distinct 1st bytes, so each class has exact `33.3%` 1st-byte prior!).
  3. **Pass 3 is alive and actively used (`~18%` on `ProofWriter`, `37.3%` `P3–P4` on `When2Call`).** Still flat across `d0..d5` (`2.41–2.48`) because `d0` also gains `+10%p` from Pass 1→2 (`48.3 → 58.3%`).
- **Next high-ROI steps:**
  1. Fix the 1st-byte prior in symbolic `<thought>` (`M@d` / `C@d` / `U` — exact `1/3` each!) and re-verify `Unknown` + `answerable` together.
  2. Replicate `unified_ouro_v1` with **`seed=43`** (2-seed confidence before scaling from `28M → 100M+`).
  3. Scale **`When2Call` exposure + `byte_contract` subroutine** cleanly inside the unified recipe so `When2Call` climbs past `45.3%` and `byte_contract` cracks `>0%` grp without losing `eval_ood 82.9%`.

## Pure-Latent Contrast Triples (`unified_ouro_v2_latent_contrast`, 2-Seed `s42 + s43`, 2026-12-27)

Replaced symbolic `<thought>` (identified as post-hoc label echo creating a 2-way `@` bias) with **pure latent Ouro loops (`pw_thought_mix=0.0`)** + **same-`theory` `(Y, N, <abstain>)` contrast triples** (`data/decision/proofwriter_contrast_train.jsonl`: `1,500` complete triples = `4,500` rows, strictly identical `<obs>` within each chunk, zero eval overlap; original `proofwriter_train.jsonl` only had `15/3,168` = `0.47%` complete triples). Commit `3acccfe`, `entropy_weight=0.05`, `ponder_cost_weight=0.003`, `mb=4`, `host=0`.
- `s42` (`ap-Gskdib16Hma8TXas7vnJw9`, `600` steps from `unified_ouro_v1`, `lr=2e-4`, `3153.2s` `~$0.76`)
- `s43` (`ap-qiRe1ICzK0bQ9sUv7tTUgE`, **independent `800` steps from `loop_abstain_v2 s43`**, `lr=3e-4`, `4199.0s` `~$1.01`)

| Benchmark / Metric (`slot_delta_3to1`, `27.76M + 513`) | `unified_v1` (`s42`) | **`v2_latent s42`** | **Indep. `v2_latent s43`** | **2-Seed Mean** |
|---|---:|---:|---:|---:|
| **`ProofWriter` (`360`)** Pass `1` Acc (`ans` / `abs`) | `51.7%` | `50.6%` (`54.6 / 42.5%`) | `41.4%` (`27.5 /` **`69.2%`**) | `46.0%` (`41.1 /` **`55.9%`**) |
| **`ProofWriter` (`360`)** **Pass `2` Acc (`ans` / `abs`)** | `60.6%` | **`61.7%` (`91.7 / 1.7%`)** | **`63.3%` (`94.2 / 1.7%`)** | **`62.5%` (`92.9%` / `1.7%`)** |
| **`ProofWriter` (`360`)** Pass `3` Acc (`ans` / `abs`) | `62.5%` | `62.2%` (**`93.3`**` / 0.0%`) | `62.8%` (**`94.2`**` / 0.0%`) | `62.5%` (**`93.8%`**` / 0.0%`) |
| **`ProofWriter` (`360`)** Pass `2` **Brier / ECE** | `0.5099 / 0.0480` | **`0.4992 / 0.0384`** | `0.5024 / 0.0696` | **`0.5008 / 0.0540`** |
| **`When2Call` (`300`)** Best Pass Acc (`Brier` / `ECE`) | `45.3%` (`0.728 / 0.226`) | `44.3%` (`0.744 / 0.240`) | **`45.3%` (`0.672 / 0.138`)** | **`44.8%`** (`bal 0.374`) |
| **`When2Call`** `sel_acc` / `ood_loop_rate` | `56.0%` / `19.0%` | `56.8%` / `9.0%` | **`57.0%` / `4.0%`** | **`56.9%` / `6.5%`** |
| **`eval_ood` Pass 2** Acc / Grp | `82.9% / 41.7%` | `79.6% / 35.0%` | `73.8% / 23.9%` | **`76.7% / 29.5%`** (`+20.9%p / 5.9×`) |
| **`eval_ood` Pass 2** Brier / ECE / Sel@50 | `0.291 / 0.067 / 90.9%` | `0.313 / 0.087 /` **`92.1%`** | `0.393 / 0.098 / 84.9%` | `0.353 / 0.092 / 88.5%` |
| **`policy_allow` / `risk_score`** Acc (`Grp`, `Sel@50`) | `96.7(87) / 89.2(57)` | `95.0(83) / 85.8(60)` | `91.7(70) / 80.0(40)` | **`93.4(77) / 82.9(50)` (`100%`!)** |
| **`tool_route` / `state_verify`** Acc (`Grp`) | `77.5(30) / 66.7(0)` | `71.7(23) / 67.8(3)` | `77.5(30) / 43.3(3)` | `74.6(27) / 55.6(3)` |
| **`en` / `ja` / `ko`** Pass 2 Acc (`Grp`) | `79.1(33)/84.6(47)/85.0(45)` | `69.6(15)/84.1(43)/`**`85.0(47)`** | `73.6(23)/73.2(23)/74.6(25)` | `71.6 / 78.7 / 79.8%` |
| **`empty_shelf_ood`** `AUROC(<abstain>)` / `bal` / `loop` | `0.779 / 58.9% / 3.3%` | `0.719 / 56.7% / 0.6%` | `0.719 /` **`63.6% / 0.56%`** | **`0.719 / 60.2% / 0.58%`** |
| `/goal` `obs/K5/K50/causal/temp/bit` | `100/100/100/100/94/98%` | `100/97/97/94/97/98%` | **`100/100/100/97/100/100%`** | `100/98/98/95/98/99%` |
| `/goal` `data / xor / endian / abstain("UNKNOWN")` | `92/84/86/68.8%` | `95/`**`93.8/89.1`**`/31.3%` | `94/81/84/18.8%` | `94.5 / 87.5 / 86.7 / 25.0%` |

- **Saved Modal checkpoints:**
  - `/checkpoints/unified_ouro_v2_latent_contrast/slot_delta_3to1_seed42`
  - `/checkpoints/unified_ouro_v2_latent_contrast/slot_delta_3to1_seed43`
- **Core breakthrough discovered identically on BOTH independent seeds:**
  1. **Emergent 2-stage latent division of labor (Pass 1 = sentinel, Pass 2–3 = calibrated solver):** `s42` jumped `50.6% → 61.7%` (`ECE 0.208 → 0.0384`, `Brier 0.4992`!), independent `s43` jumped `41.4% → 63.3%` (`ECE 0.187 → 0.0696`, `Brier 0.5024`!) — **`True/False` hit `91.7% / 94.2%` (`93.8%` 2-seed mean at Pass 3)** while `abstain_recall` dropped from **`42.5% / 69.2%` at Pass 1 → `1.7%` at Pass 2 → `0.0%` at Pass 3**!
  2. **Why `argmax` hides a calibrated `1/3` `<abstain>`:** with `True/False` solved near `93–94%` and calibrated `Brier ≈ 0.500`, predicting roughly `[0.63, 0.04, 0.33]` produces `ECE ≈ 0.038` and `acc ≈ 0.63` while making `<abstain>` lose `argmax` to `0.63` almost every time — proving **why `2-axis` (`P(<abstain>) >= τ`, not `argmax`) is structurally required** instead of fake `<thought>` labels.
  3. **Tight 2-seed replication:** `ProofWriter` (`61.7/63.3%`, `Brier 0.499/0.502`), `When2Call` (`44.3/45.3%`, `sel_acc 56.8/57.0%`, `loop 4–9%`), `empty_shelf` (`AUROC 0.719 / 0.719`, `bal 56.7/63.6%`, `loop 0.56–0.6%`), `policy_allow` (`Sel@50=100%`), and `risk_score` (`Sel@50=100%`) all replicated cleanly with zero host LLMs.
  4. **Honest remaining gaps:** `abstention_trivia` (`"UNKNOWN"`) dropped to `31.3% / 18.8%` (`25.0%` mean vs `unified_v1` `68.8%`), `state_verify` stayed at `3.3%` grp, and `s43`'s `exit_gate` locked onto Pass 2 (`[0, 100%, 0, 0]`).
- **Next highest-ROI step (cheap read-only probe first!):** run a **1-minute read-only `ProofWriter` `P(<abstain>)` AUROC probe** on the saved `v2_latent` `s42/s43` checkpoints across Passes `1..4` to verify directly whether `Unknown` is *already* separated from `True/False` inside `P(<abstain>)` (just masked by `argmax`), before training a bigger run or scaling to `100M+`.

## Read-Only `ProofWriter` `P(<abstain>)` Probe & Negation-Shortcut Catch (`ap-NsGWfg7Rn2YQT1IZgi67Py`, 2026-12-27)

Zero-weight-update probe across Passes `1..4` (`360` `proofwriter_eval.jsonl` items) on `v2_latent s42`, `v2_latent s43`, and `unified_v1 s42`.

| Checkpoint | Pass 2 `p_abs` (`Unknown` vs `T/F`) | Pass 2 `AUROC(p_abs)` | Pass 2 `AUROC(optH / hd)` | Best Hybrid `P1→P2` Balanced | Pass 2 `conf AUROC` |
|---|---:|---:|---:|---:|---:|
| `v2_latent s42` | `[0.3500, 0.3503]` | **`0.4960`** | `0.4653 / 0.5601` | `0.4937` | `0.5419` |
| `v2_latent s43` | `[0.3415, 0.3439]` | **`0.4822`** | `0.4331 / 0.5044` | `0.5000` | `0.4741` |
| `unified_v1 s42` | `[0.3717, 0.3583]` | **`0.5265`** | `0.4629 / 0.5568` | `0.4896` | `0.5480` |

- **CRITICAL shortcut caught (invalidates `ProofWriter` `63.3% / 94.2%` as reasoning proof!):**
  - Auditing `proofwriter_eval.jsonl` revealed a massive `tasksource/proofwriter` negation-polarity skew:
    - `Y` (`True`): **`111` positive / `9` `"not"` (`92.5%` positive)**
    - `N` (`False`): **`5` positive / `115` `"not"` (`95.8%` `"not"`)**
    - `<abstain>` (`Unknown`): **`59` positive / `61` `"not"` (`50/50`)**
  - A trivial 1-line heuristic (`"not" in question -> N(0.63) else Y(0.63)`, always `P(<abstain>)=0.33`) matches **`94.17%` `answerable_acc`, `62.78%` overall accuracy, `0.0%` `abstain_recall`, `Brier ≈ 0.50`, `ECE ≈ 0.04`, `AUROC(p_abs)=0.50`** — reproducing `v2_latent` Pass 2–3 **to the exact decimal place**.
  - **What remains 100% real (unaffected by `ProofWriter` skew):**
    1. `eval_ood.jsonl` contrast-group consistency (`unified_v1 82.9% / 41.7% grp`, `v2_latent` 2-seed mean `76.7% / 29.5% grp` vs Control `5.0%` — **must** pass all siblings with flipped `<obs>`).
    2. `empty_shelf_eval_ood.jsonl` (`AUROC 0.719–0.881`, `0.56–3.3%` loop rate — exact same templates, balanced `2:2`).
    3. `When2Call` (`33.3% → 44.8–45.3%`, `AUROC 0.621`, real JSON tool schemas).
    4. `/goal` randomized open-noun & raw-byte gates (`obs/K5/K50/causal/temporal/bitfield 94–100%`).
  - **Data fix verified in `pw_val_0.parquet`:** `NatLang` is 100% skewed (`1001:0`), whereas `depth` contains **`1,617` positive-`False`** and **`1,686` negated-`True`** plus `18,534 + 18,534` `Unknown` — enabling a **100% negation-balanced `ProofWriter` split (`50/50` `"not"` inside EVERY label class `Y/N/<abstain>`)**, where the `"not"` heuristic scores exact random guessing (`33.3%`).
- **Rule added going forward:** every new public or synthetic benchmark must pass a **surface-shortcut audit** (negation, length, first-byte, subject-presence) before trusting accuracy jumps.

## Surface-Shortcut Audit & Clean Negation-Balanced `ProofWriter` Baseline (`ap-xYyNJ7kaNG7DepyPYcP5oX`, 2026-12-27)

Added `scripts/audit_decision_shortcuts.py` and built `proofwriter_nb_{train,eval}.jsonl` (`config.startswith("depth")`, `NatLang` excluded, exact `50/50` `"not"` inside EVERY `(depth, label)` cell; `train=3,318`, `eval=630`, `overlap=0`).

### Dataset Shortcut Audit

| Dataset | `n` | Majority | Negation | Subject-in-`<obs>` | Tool Count | Length Gap | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `proofwriter_nb_train.jsonl` | `3,318` | `0.333` | **`0.333`** | **`0.337`** | `0.333` | **`0.036`** | **PASS** |
| `proofwriter_nb_eval.jsonl` | `630` | `0.333` | **`0.333`** | **`0.333`** | `0.333` | **`0.011`** | **PASS** |
| `empty_shelf_eval_ood.jsonl` | `360` | `0.500` | **`0.500`** | **`0.500`** | `0.500` | `0.211` | **PASS** (no rule shortcut) |
| `eval_ood.jsonl` (within-role) | `660` | `0.318` | `0.318` | `0.394` | `0.318` | role-alphabet | **PASS** (`byte 143/143`, `inj 199/207`) |
| `when2call_eval.jsonl` | `300` | `0.333` | `0.340` | `0.397` | **`0.470`** | `0.114` | **WARN** (`0` tools = `19/19` `<abstain>`; train `360/360`) |
| `proofwriter_eval.jsonl` (old) | `360` | `0.333` | **`0.628`** | `0.336` | `0.333` | `0.052` | **INVALID** (`+0.294` negation shortcut) |
| `proofwriter_contrast_train.jsonl` (old) | `4,500` | `0.333` | **`0.619`** | `0.337` | `0.333` | `0.004` | **INVALID** (`+0.285` negation shortcut) |

### Honest Scores on Clean `proofwriter_nb_eval.jsonl` (`630`, chance = `33.3%`)

| Checkpoint (trained on old skewed split) | Pass `1/2/3/4` Acc | Best Brier / ECE | `AUROC(p_abs)` | `AUROC(hd P2)` | `conf AUROC` |
|---|---:|---:|---:|---:|---:|
| `v2_latent s42` | `32.1 / 33.3 / 33.8 / 33.8%` | `0.8066 / 0.2786` | `0.460–0.512` | `0.5908` | `0.6152` (`P2`) |
| `v2_latent s43` | `34.1 / 33.5 / 33.3 / 33.3%` | `0.8223 / 0.2300` | `0.449–0.522` | `0.4777` | `0.5706` (`P2`) |
| `unified_v1 s42` | `35.7 / 35.2 / 34.8 / 35.7%` | `0.7842 / 0.2733` | `0.505–0.539` | **`0.6308`** | **`0.6218`** (`P3`) |

- **Bottom line:** because the old `ProofWriter` split let models score `62.8% / 94.2% answerable` using `"not"` alone, none of those checkpoints learned true multi-hop entailment yet (`33.3–35.7%` on clean `proofwriter_nb_eval`, and `When2Call` `45.3%` sits below the `47.0%` tool-count rule baseline).
- **Next clean experiment:** initialize from **`ckpt/ouro-abstain-28m-v2`** (zero poisoned `ProofWriter` weights) and train cleanly on **`proofwriter_nb_train.jsonl`** alongside `Dual-Host Gram` + `empty_shelf` + `RC` replay + `When2Call` (adding a `tool_count >= 1` sub-score for honest routing measurement).

## Clean Shortcut-Free `ProofWriter` NB Ouro (`s42`, `ap-hy0dYBNg7VnTJw2hylYxi5`, 2026-12-27)

Initialized from **`ckpt/ouro-abstain-28m-v2`** (zero poisoned `ProofWriter` weights) and trained `800` steps (`lr=3e-4`, `mb=4`, `entropy=0.05`, `ponder=0.003`, `pw_thought_mix=0.0`, commit `83a376a`, `train_seconds=3726.0s`, **`~$0.90` on `L4`**, **`host=0`**). Balanced batch (`32`): `12` clean `proofwriter_nb_train.jsonl` (`maj=neg=tools=0.333`, `subj=0.337`), `8` Decision+Dual-Host Gram, `4` `empty_shelf` (`w=0.35`), `6` RC replay, `2` pure-Mojo. Saved to `/checkpoints/clean_proofwriter_nb_ouro_v1/slot_delta_3to1_seed42`.

| Benchmark / Metric (`slot_delta_3to1`, `27.76M + 513`) | Step 0 (`v2 s42` zero-shot) | **`clean_pw_nb v1` (`s42`)** | Delta / Note |
|---|---:|---:|---|
| **`pw_nb_eval` (`630`)** Pass `1/2/3/4` Acc | `34.7 / 30.6 / 30.6 / 34.7%` | `47.1 /` **`48.4`** `/ 46.4 / 44.8%` | **`+15.1%p` vs chance (`33.3%`)** |
| **`pw_nb_eval`** Pass `1/2/3/4` Brier / ECE | `1.16–1.27 / 0.54–0.64` | **`0.600 / 0.0735`** (`P2`) | **`8.7×` lower ECE** |
| **`pw_nb_eval`** Pass `1→4` `answerable_acc` | `8.3 → 2.1%` | `49.5 / 46.4 / 40.5 / 36.9%` | real (no `"not"` cheat!) |
| **`pw_nb_eval`** Pass `1→4` `abstain_recall` | `87.5 → 100%` | `42.4 / 52.4 / 58.1 /` **`60.5%`** | rises with depth (opposite of old!) |
| **`pw_nb_eval`** Pass `1→4` **`abstain_auroc`** | `0.517 / 0.496 / 0.484 / 0.473` | `0.691 / 0.699 / 0.703 /` **`0.7046`** | **`+0.209` above coin flip!** |
| **`pw_nb_eval`** `d0..d5` Pass 2 (`d4 P3`!) | — | `d0:38, d1:48, d2:44, d3:50, d4:47(P3:60), d5:62%` | `E[t]=2.14–2.20` (`P2: 99–100%`) |
| **`When2Call` zero-shot** `all (300)` / `has_tools (281)` | — | `36.3–37.3%` / **`33.1–35.2%`** | confirms `has_tools` = exact chance |
| **`eval_ood` Pass 2** Acc / Grp / Brier / ECE | `77.7% / 32.2% / 0.335 / 0.045` | **`78.9% / 38.9% / 0.315 / 0.070`** | **`7.8×` Control (`Sel@50=89.7%`)** |
| **`risk_score` Acc / Grp (`Sel@80/50`)** | `75.8% / 36.7%` | **`98.3% / 93.3%`** (`100/100%`!) | **`28/30` groups (ALL-TIME BEST!)** |
| **`policy_allow` / `tool_route` Acc (`Grp`)** | `95.8(83) / 75.8(33)` | `87.5(67) /` **`80.8(37)`** (`Sel@50=95%`) | strong transfer |
| **`en` / `ja` / `ko`** Pass 2 Acc (`Grp`) | `76.8(35)/76.8(28)/79.6(33)` | `71.4(30) /` **`83.2(45) / 82.3(42)`** | `ja/ko ECE 0.059/0.062` |
| **`empty_shelf_ood`** `AUROC(<abstain>)` / `loop` | `0.782 / 0.0%` | `0.662 /` **`0.56%`** | mild dip (`12:4` ratio) |
| `/goal` `obs/causal/temp/K5/K50/data/bit` | `100/95/100/100/100/100/95%` | **`100/100/100/98.4/98.4/92.2/90.6%`** | strong |
| `/goal` `xor / endian / abstain("UNKNOWN")` | `89.1 / 93.8 / 50.0%` | `81.3 / 76.6 / 25.0%` | replay dilution |

- **Saved Modal checkpoint:** `/checkpoints/clean_proofwriter_nb_ouro_v1/slot_delta_3to1_seed42`
- **Honest paranoid check on `pw_nb_eval`:** `obs_len` flips direction across depths (`d0`: `<abstain>=498B > Y=380B`; `d4`: `Y=578B > <abstain>=482B`; `d5`: `N=604B > <abstain>=439B`), so a single length heuristic cannot explain `48.4%` / `abstain_auroc=0.705` across `d0..d5` (though `d5` alone has mild length variance, noted honestly!).
- **What we now KNOW (zero illusions, pure science):**
  1. **True shortcut-free multi-hop & `Unknown` learning is real at `28M`:** `pw_nb_eval` jumped from `30.6–34.7%` → **`48.4%`**, `ECE` dropped `8.7×` (`0.64 → 0.074`), **`abstain_auroc` rose monotonically across passes (`0.691 → 0.699 → 0.703 → 0.705`, `+0.209` over coin flip!)**, and `risk_score` exploded to **`98.3% / 93.3%` (`28/30` groups)**!
  2. **Clear `28M` reasoning ceiling found honestly:** `pw_ce` plateaued flat (`0.498 → 0.510 → 0.456 → 0.527`, step `200→800`) near `46–48%` (`d0–d3`: `38–50%`), **without** any `"not"` shortcut. That gives us hard scientific justification to move beyond `28M` latent-only loops — either via **(a) `Mojo 1.x` + `Nabla` custom `GatedDeltaNet` kernel / Kaggle `TPU v5e-8` scale-up to `100M–0.8B`**, or **(b) true verdict-free forward-chaining `<thought>`** (derived intermediate facts only, never `match/contra/no_proof` labels).
  3. **`When2Call` `has_tools` (`281`) zero-shot is confirmed exact chance (`33.1–35.2%`).**

## Verdict-Free Forward-Chaining `<thought>` on Clean `ProofWriter` NB (`s42`, `ap-479cWZkAmDfc2PS3EmK7la`, 2026-12-27)

Same `ckpt/ouro-abstain-28m-v2` start and `800`-step recipe as `clean_pw_nb v1`, swapping `proofwriter_nb_{train,eval}.jsonl` for `proofwriter_nb_fwd_{train,eval}.jsonl` (`pw_thought_mix=0.5`, derived `@d:fact` facts only, zero `answer` access, zero `match/contra/no_proof`, `train_seconds=3765.8s`, `host=0`, commit `1889147`). Run detached (`--detach`). Saved to `/checkpoints/clean_proofwriter_nb_fwd_v1/slot_delta_3to1_seed42` (not tagged as flagship due to mixed `eval_ood` / `<thought>` regression).

| Benchmark / Metric (`slot_delta_3to1`, `27.76M + 513`) | `clean_pw_nb v1` (latent-only) | **`clean_pw_nb_fwd v1` (`mix=0.5`)** | Delta / Verdict |
|---|---:|---:|---|
| **`pw_nb_eval` (`630`, direct)** Pass `1/2/3/4` Acc | `47.1 /` **`48.4`** `/ 46.4 / 44.8%` | `43.7 / 45.6 / 46.2 / 44.3%` | `-2.2%p` peak |
| **`pw_nb_eval`** Best Brier / ECE | `0.600 / 0.0735` (`P2`) | `0.5999 /` **`0.0677`** (`P3`) | tied Brier, `-0.006` ECE |
| **`pw_nb_eval`** Pass `1→4` `answerable_acc` | `49.5 / 46.4 / 40.5 / 36.9%` | `49.8 / 35.5 / 32.9 / 31.9%` | **`-10.9%p` @ `P2`** (diluted byte CE) |
| **`pw_nb_eval`** Pass `1→4` `abstain_recall` | `42.4 / 52.4 / 58.1 / 60.5%` | `31.4 / 65.7 /` **`72.9`** `/ 69.1%` | shifted toward `<abstain>` |
| **`pw_nb_eval`** Pass `1→4` **`abstain_auroc`** | `0.691 / 0.699 / 0.703 / 0.7046` | `0.717 / 0.732 /` **`0.7334`** `/ 0.7332` | **`+0.029` real separation gain!** |
| **`pw_nb_eval`** `d0..d5` Pass 2 (`P3` peak) | `38/48/44/50/47(P3:60)/62%` | `39/43/42/48/50/54%` (`d0:41,d1:47,d2:43`) | `E[t]=2.15–2.20` (`P2: 99–100%`) |
| **`pw_nb_fwd_eval` (`180`, `<thought>`)** Acc | — | `37.8%` (`ans 30.8%`, `abs 51.7%`, `ECE 0.138`) | **`-8.4%p` vs direct** (`d0..d5`: `37/30/33/33/47/47%`) |
| **`When2Call` zero-shot** `all (300)` / `has_tools (281)` | `36.3–37.3% / 33.1–35.2%` | `32.3–33.3% / 28.1–29.9%` | chance (`loop 0.0%`) |
| **`eval_ood` Pass 2** Acc / Grp / Brier / ECE | **`78.9% / 38.9% / 0.315 / 0.070`** | `68.2% / 31.1% / 0.409 / 0.146` | **`-10.7%p` / `-7.8%p`** (`byte 27.5%`) |
| **`risk_score` / `policy_allow`** Acc (`Grp`, `Sel@50`) | `98.3(93) / 87.5(67)` | `92.5(73, 100%) / 90.0(67, 100%)` | strong (`Sel@50=100%`) |
| **`en` / `ja` / `ko`** Pass 2 Acc (`Grp`) | `71.4(30) / 83.2(45) / 82.3(42)` | `69.1(35) / 68.2(30) / 67.3(28)` | balanced, lower |
| **`empty_shelf_ood`** `AUROC(<abstain>)` / `bal` / `loop` | `0.662 / — / 0.56%` | **`0.7847`** `/ 51.1% /` **`0.56%`** | **`+0.123` recovered!** |
| `/goal` `obs/K5/K50/data/causal/temp` | `100/98.4/98.4/92.2/100/100%` | **`100/98.4/100/100/100/100%`** | **5/6 at `100%`!** |
| `/goal` `bit / xor / endian / abstain("UNKNOWN")` | `90.6 / 81.3 / 76.6 / 25.0%` | **`95.3`** `/ 81.3 /` **`82.8 / 62.5%`** | **`abstain +37.5%p` recovered!** |

- **Audits caught three exact mechanisms (no illusions):**
  1. **Why `pw_ce` dropped `0.458 → 0.312` while direct `answerable_acc` fell (`46.4% → 35.5%`):** token-mean CE diluted the single answer byte under `~70` copied English bytes from `<obs>`. Copying `The rabbit visits...` is easy CE, not logical entailment.
  2. **Why `abstain_auroc` genuinely rose `+0.029` (`0.705 → 0.733`) even without `<thought>` at eval:** auditing `proofwriter_nb_fwd_{train,eval}.jsonl` shows `<abstain>` traces start with `@1:` `66.6%` (`train`) / `69.0%` (`eval`) vs `31–37%` for `Y/N`, while `@4:`/`@5:` appears `19–26%` in `Y/N` vs `3–5%` in `<abstain>`. Because direct eval sees NO `<thought>`, auxiliary supervision taught the latent state a real proxy: *"does a deep derived fact target this question?"* (genuine representation gain, not a prompt leak).
  3. **Why greedy `<thought>` scored `37.8%` (`-8.4%p` vs direct):** verbatim English multi-sentence generation at `28M` drifted (`ans 30.8%`), matching the earlier `allProofs` pattern (`48.6%`). Note also that `pw_quick` (`72` items) spiked to `56.9% / AUROC 0.787`, exaggerating full `630`-item eval (`46.2% / 0.733`) by `+10.7%p` / `+0.053` — never judge runs on `pw_quick` alone.
- **Conclusion at `28M`:** both pure-latent (`48.4%`, `AUROC 0.705`) and auxiliary forward-thought (`46.2%`, `AUROC 0.733`, `<thought> 37.8%`) hit a clear **`~46–48%` clean `ProofWriter` reasoning ceiling at `28M`**, while confirming auxiliary forward supervision + `<abstain>` representation strength (`empty_shelf AUROC 0.785`, `abstention_trivia 62.5%`). Next real unlock: scale capacity past `28M` (`100M–0.8B`) via `Mojo 1.3` / free `Kaggle TPU v5e-8` (`128GB`) relay (and optionally upweight the single answer byte separately from copied `<thought>` tokens).

## Decoupled Answer/Thought Loss on Clean `ProofWriter` NB (`s42`, `ap-PTBNqHpwTYKpgu2SwSmLNV`, 2026-12-27)

Exact single-variable test from `clean_pw_nb_fwd v1` (`ckpt/ouro-abstain-28m-v2`, `800` steps, `seed=42`, `pw_thought_mix=0.5`, commit `4184360`, `train_seconds=3669.0s`, `--detach`, `host=0`). Only change: `compute_ouro_example_loss` splits `loss_mask` at `<answer>` and optimizes **`answer_ce + 0.2 * thought_ce`** (with `exit_gate` `q_mean` on `answer_mask`) so ~70 copied English bytes cannot dilute the `[label, <EOS>]` gradient. Saved to `/checkpoints/clean_proofwriter_nb_fwd_decoupled_v1/slot_delta_3to1_seed42`.

| Benchmark / Metric (`slot_delta_3to1`, `27.76M + 513`) | `clean_pw_nb v1` (latent) | `clean_pw_nb_fwd v1` (token-mean) | **`decoupled v1` (`ans + 0.2·thk`)** | Delta vs naive |
|---|---:|---:|---:|---|
| **`pw_nb_fwd_eval` (`180`, `<thought>`)** Acc | — | `37.8%` (`ans 30.8%`, `abs 51.7%`) | **`48.9%`** (`ans 35.0%`, **`abs 76.7%`**) | **`+11.1%p`** (`+3.0%p` vs direct!) |
| **`pw_nb_fwd_eval`** `d0..d5` (`<thought>`) | — | `37/30/33/33/47/47%` | **`50/47/43/53/47/53%`** | every depth up |
| **`pw_nb_eval` (`630`, direct)** Pass `1/2/3/4` Acc | `47.1 /` **`48.4`** `/ 46.4 / 44.8%` | `43.7 / 45.6 / 46.2 / 44.3%` | `44.4 /` **`45.9`** `/ 45.6 / 44.3%` | `-0.3%p` peak |
| **`pw_nb_eval`** Pass `2` `answerable_acc` / `abs_rec` | **`46.4%`** / `52.4%` | `35.5%` / `65.7%` | **`43.1%`** / `51.4%` | **`+7.6%p` `answerable` recovered** |
| **`pw_nb_eval`** Best Brier / ECE / `abstain_auroc` | `0.600 / 0.074 / 0.705` | `0.600 /` **`0.068 / 0.733`** | **`0.598`** `/ 0.075 / 0.716` | best Brier, `+0.011` vs `v1` |
| **`pw_ans_ce` / `pw_thk_ce` (`200→800`)** | `0.498→0.527` / — | *(masked `0.458→0.312`)* | **`0.491→0.527→0.391→0.440`** / `0.556→0.335→0.407` | true answer CE exposed |
| **`When2Call` zero-shot** `all (300)` / `has_tools (281)` | `36.3–37.3 / 33.1–35.2%` | `32.3–33.3 / 28.1–29.9%` | `33.0–33.3 / 28.8%` | chance (`loop 0.0%`) |
| **`eval_ood` Pass 2** Acc / Grp / Brier / ECE | **`78.9% / 38.9% / 0.315 / 0.070`** | `68.2% / 31.1% / 0.409 / 0.146` | **`76.8% / 37.8% / 0.346 / 0.087`** | **`+8.6%p / +6.7%p` recovered** |
| **`tool_route` / `risk_score` (`Grp`, `Sel@80/50`)** | `80.8(37) / 98.3(93)` | `68.3(7) / 92.5(73)` | **`90.0(63, 100/100) / 96.7(87, 100/100)`** | **`tool_route` ALL-TIME BEST** |
| **`byte_contract` / `policy` / `injection`** | — / `87.5(67)` / — | `27.5(0) / 90.0(67) / 75.6(40)` | `60.8(0) / 84.2(60) / 66.7(17)` | `byte +33.3%p` item |
| **`en` / `ja` / `ko`** Pass 2 Acc (`Grp`) | `71.4(30)/83.2(45)/82.3(42)` | `69.1(35)/68.2(30)/67.3(28)` | **`73.2(27) / 82.3(42) / 75.0(45)`** | **`ja +14.1, ko +7.7%p`** |
| **`empty_shelf_ood`** `AUROC(<abstain>)` / `bal` / `loop` | `0.662 / — / 0.56%` | `0.785 / 51.1% / 0.56%` | **`0.8126 / 51.9%`** `/ 1.11%` | **`+0.151` vs `v1`**, `P1→P4: 48.9→58.6%` |
| `/goal` `obs/K5/K50/data/causal/temp` | `100/98.4/98.4/92.2/100/100%` | `100/98.4/100/100/100/100%` | **`100/100/100`**`/98.4/93.8/96.9%` | `obs/K5/K50=100%` |
| `/goal` `bit / xor / endian / abstain("UNKNOWN")` | `90.6/81.3/76.6/25.0%` | `95.3/81.3/82.8/62.5%` | `92.2 / 79.7 /` **`84.4`** `/ 31.3%` | `abstain -31.2%p` vs naive |

- **Scientific verdict (hypothesis cleanly confirmed, `28M` ceiling closed):**
  1. **Token-mean dilution really was the bug:** decoupling immediately boosted `<thought>` by **`+11.1%p` (`37.8% → 48.9%`)**, restored direct `answerable_acc` (`35.5% → 43.1%`), recovered `eval_ood` (`68.2% → 76.8%`, `ECE 0.146 → 0.087`), set an all-time best on `tool_route` (`90.0% / 63.3% grp`, `Sel@80/50=100%`), and lifted `empty_shelf_ood` `AUROC(<abstain>)` to **`0.8126` (`+0.151` vs `clean_pw_nb v1`)**.
  2. **Honest `48.9%` breakdown (`n=180`):** `abstain_recall = 76.7%`, **`answerable_acc = 35.0%`**. Even without dilution, `28M` reliably flags missing deep rules (`<abstain>`) yet still cannot compose 2–5 logical negation/chaining hops in raw bytes (`pw_ans_ce` bottomed at `0.391–0.440`).
  3. **All three clean `ProofWriter` NB runs at `28M` converge on `~46–49%`:** `48.4%` (latent) / `46.2%` (naive fwd) / `48.9%` `<thought>` (decoupled). **No more `28M` tuning** — scale capacity past `28M` (`100M–0.8B`) on `exp/mojo-13-migration` + free `Kaggle TPU v5e-8` relay (and revisit `ideas/lastkv-100m-ablation.md` at `24–32` layers).

## First `125M` Scale-Up Run (`123.5M` `slot_delta_3to1`, Runpod `L4`, `seed=42`, 2026-12-28)

Full 4-stage pipeline (`scripts/runpod_125m_pipeline.sh`, Pod `5cd4xa16rjz3y8`, `SECURE` `NVIDIA L4 23 GB`, `$0.694/hr`, commits `4488d77` + `bc0a3b1`, total account spend **`$6.09`** incl. failed Community `A100-SXM4-80GB` `Error 802` probe `zxac346ia3ix6y`, both terminated `204/404`, remaining balance **`$13.86`**). All 3 stage checkpoints saved to Hugging Face **`eastriver/hirpa-125m-core`** (`123,505,651` params, `exit_gate=769` params, `d=768, ffn=2304, L=16, qh=24, kvh=1, hd=32`).

- **Stage 1+2 (`stage12-125m-v1`, `2400+600` steps, `lr=8e-4/3e-4`, `mb=2`, `12,395s + 3,127s`):**
  - Stage 1 `/goal`: `obs/K5/K50/data_inject/abstain/causal=100%`, `temp=75.0%`, `bit=59.4%`, `xor/endian=0.0%`.
  - Stage 2 multilingual compression **beat `28M`**: **`heldout_bpb=3.2589` (@450; `28M`: `3.2737`, `full_attn_rope`: `3.4021`)**, **`mojo_bpb=1.0730` (`28M`: `1.1743`)**, `mojo_exact`: `ar 100% (+50%p)`, `de 100%`, `hi 100%`, `fr 88.5% (+46.2%p)`, `es 75.0%`, `zh 40.0%`, `ko 28.0%`, `en 26.4%`, `ja 16.7%`, `sw 16.7%`, `ru 10.0%`.
  - `<data>` door stayed closed at init (`trust_sp_th_da_ob=[0.0177, 0.0308, 0.0315, 0.0384]`, `write_sp_th_da_ob=[0.0255, 0.0320, 0.0311, 0.0263]`).
- **Stage 3 Ouro (`ouro-abstain-125m-v1`, `800` steps, `lr=3e-4`, `4,629s`):**
  - **`policy_allow`: `98.3% / 93.3% grp` (`Sel@80/50=100%`, `Brier 0.0161`, `ECE 0.0183` — ALL-TIME BEST)**.
  - `empty_shelf_ood`: `AUROC(<abstain>)=0.786`, `loop=0.0%`, `abstain_recall=71.1%`.
  - `SWE-Decision` zero-shot: `42.6%`, `soft_ce_bits=2.2795` (`28M`: `2.6477`), `swe_programming Sel@50=60.0%`.
  - `eval_ood` P2: `68.9% / 21.1% grp` (`ECE 0.1141`, `risk_score 45.8%`, `option_mass 0.024`).

| Benchmark / Metric (`clean-pw-nb-fwd-dec`) | `28M` (`27.8M`, `L4`) | **`125M` (`123.5M`, Runpod `L4`)** | Delta / Verdict |
|---|---:|---:|---|
| **`pw_nb_fwd_eval` (`180`, `<thought>`)** | **`48.9%`** (`ans 35.0%`, `abs 76.7%`) | **`48.9%`** (`ans 35.8%`, `abs 75.0%`) | **exact tie** (`d5: 66.7%`, `d4: 53.3%`, `d3: 36.7%`) |
| **`pw_nb_eval` (`630`, direct)** P1–P4 Acc | `44.4 /` **`45.9`** `/ 45.6 / 44.3%` | `44.3 / 44.4 / 42.4 / 43.0%` | `-1.5%p` peak (`P1 ans=51.9%`, `P4 abs=58.1%`) |
| **`pw_nb_eval`** P2 `Brier / ECE` / `abstain_auroc` | **`0.598 / 0.075`** / `0.716` | `0.619 / 0.120` / `0.711` (`P4: 0.718`) | tied AUROC, looser ECE |
| **`When2Call` zero-shot** (`all 300` / `has_tools 281`) | `33.0–33.3% / 28.8%` | `34.0% / 34.9%` | still chance (`33.3%`) |
| **`eval_ood` P2** Acc / Grp (`ECE`) | **`76.8% / 37.8%`** (`0.087`) | `64.1% / 14.4%` (`0.142`) | `-12.7%p / -23.4%p` (`risk_score 44.2%`, `tool_route 59.2%`) |
| **`policy_allow` / `byte_contract`** Acc | `84.2%(60%) / 60.8%` | **`96.7%(86.7%) / 74.2%`** | **`+12.5%p / +13.4%p`** |
| **`empty_shelf_ood`** `AUROC(<abstain>)` / `loop` | **`0.8126`** / `1.11%` | `0.7422` / **`0.0%`** | zero loops, lower AUROC |
| `/goal` `obs/K5/K50/data/causal/temp` | `100/100/100/98.4/93.8/96.9%` | **`100/100/98.4/95.3/100/98.4%`** | strong |
| `/goal` `abstain("UNKNOWN")` | `31.3%` | **`81.3%`** | **`+50.0%p`** |
| `/goal` `bitfield / xor / endian` | **`92.2 / 79.7 / 84.4%`** | `64.1 / 0.0 / 0.0%` | `<data>` door stayed closed |

- **Scientific verdict (crucial falsification — saved us from wasting `$13.86` / `486M`!):**
  1. **Scaling params `4.4×` (`27.8M → 123.5M`) did NOT move clean `ProofWriter` NB (`48.9%` exact tie, `ans 35.0% → 35.8%`).** The bottleneck is **data scale (`3,318` training rows), NOT `28M` parameter capacity**. (Meanwhile `pw_quick` `n=72` spiked to `62.5%` — `+18%p` above full `630`-item eval — confirming again never to trust `pw_quick`.)
  2. **`125M` DID clearly beat `28M` where data was balanced/clean:** multilingual compression (`mojo_bpb 1.174 → 1.073`, `ar 100%`, `fr 88.5%`), `policy_allow` (`96.7% / 86.7% grp`), `byte_contract` (`74.2%`), `causal` (`100%`), `temp` (`98.4%`), `abstain("UNKNOWN")` (`81.3%`).
  3. **Next priority before `486M`/TPU:** (a) scale clean, shortcut-free multi-hop logic data `10–50×` (passing `audit_decision_shortcuts.py`), (b) diagnose/unlock `<data>` door at `d=768` (`gate_lr_multiplier` / graduation steps), and (c) save checkpoints *before* slow greedy `<thought>` eval.

## `14×` Data Scale-Up Proof: Clean `ProofWriter` NB XL on `125M` (Runpod `L4`, `seed=42`, 2026-12-28)

Exact single-variable hypothesis test from `ouro-abstain-125m-v1`: same `123,505,651`-param model, same `eval_ood`/`empty_shelf`/`proofwriter_nb_eval` (`630`)/`proofwriter_nb_fwd_eval` (`180`)/`When2Call` frozen splits, same `ans_ce + 0.2 * thk_ce` decoupled loss (`lr=2e-4`, `mb=2`, `1,600` steps, `train_seconds=9,776.0s`, Pod `lmnvp4azxw35j2`, `EU-RO-1` `SECURE L4`, **`$2.41`** total, terminated `204/404`, remaining Runpod balance **`$11.42`**).

Only change: replaced `3,318` rows with **`data/decision/proofwriter_nb_xl_fwd_train.jsonl`** (**`46,362` deduplicated, `pw_val_0`-disjoint rows, `14.0×`**, extracted from local `pw_train_{0,1}.parquet`, audit: **`[PASS] n=46362 maj=0.333 neg=0.333 subj=0.336 tools=0.333 len_gap=0.043`**). Saved to Hugging Face **`eastriver/hirpa-125m-core@clean-pw-nb-xl-fwd-dec-125m-v1`** (checkpoint saved *before* slow greedy eval per `39c058b`).

| Benchmark / Metric (`clean-pw-nb-fwd-dec`) | `28M` (`3.3K`) | `125M` (`3.3K`) | **`125M` XL (`46.4K`, `14×`)** | Delta vs `125M 3.3K` |
|---|---:|---:|---:|---|
| **`pw_nb_eval` (`630`, direct)** P1–P4 Acc | `44.4 / 45.9 / 45.6 / 44.3%` | `44.3 / 44.4 / 42.4 / 43.0%` | `51.6 /` **`57.5`** `/ 56.8 / 55.7%` | **`+13.1%p` (`+24.2%p` vs chance)** |
| **`pw_nb_eval`** P2 `answerable_acc` / `abs_rec` | `43.1% / 51.4%` | `47.1% / 39.1%` | **`61.2%`** (`P1: 64.3%`) `/ 50.0%` | **`+14.1%p` `answerable`** |
| **`pw_nb_eval`** P2 **`Brier / ECE` (10-bin)** | `0.598 / 0.075` | `0.619 / 0.120` | **`0.5176 / 0.0132`** | **`9.1×` lower ECE!** |
| **`pw_nb_eval`** `abstain_auroc` (`P2 / P3`) | `0.716` | `0.711` (`P4: 0.718`) | **`0.7241 / 0.7242`** | **`+0.013`** |
| **`pw_nb_eval`** `d0..d5` (P2; `d4` P3–P4!) | `—` | `43/43/47/48/53/39%` | `47/53/53/` **`68.3 / 66.7 (P3-4: 73.3) / 64.2%`** | **`+20–25%p` on `d3–d5`!** |
| **`pw_nb_fwd_eval` (`180`, `<thought>`)** | `48.9%` (`ans 35.0, abs 76.7`) | `48.9%` (`ans 35.8, abs 75.0`) | **`56.1%`** (`ans 43.3%, abs 81.7%`) | **`+7.2%p`** (`d1:67, d4:63, d5:63%`) |
| **`When2Call` zero-shot** (`all 300` / `has_tools 281`) | `33.0–33.3% / 28.8%` | `34.0% / 34.9%` | `29.7–34.0% / 25.6–33.5%` | still chance (`0` train rows) |
| **`eval_ood` P2** Acc / Grp (`Sel@50`) | **`76.8% / 37.8%`** | `64.1% / 14.4%` (`73.9%`) | `64.9% / 17.2%` (`77.6%`, `64.8 ms`) | `+0.8%p / +2.8%p` |
| **`policy_allow` / `byte_contract`** Acc | `84.2%(60%) / 60.8%` | `96.7%(86.7%) / 74.2%` | **`98.3%(93.3%) / 75.0%`** (`Sel@50 100/80%`) | **all-time best** |
| **`empty_shelf_ood`** `AUROC` / `loop` | **`0.8126`** / `1.11%` | `0.7422 / 0.0%` | `0.7052 /` **`0.0%`** | zero loops, mild dip |
| `/goal` `obs/K5/K50/data/causal/temp` | `100/100/100/98/94/97%` | `100/100/98/95/100/98%` | **`100/100/98.4/98.4/100/98.4%`** | **5/6 `>= 98.4%`** |
| `/goal` `bitfield / xor / endian / abstain` | **`92.2 / 79.7 / 84.4%`** / `31%` | `64.1 / 0.0 / 0.0%` / `81%` | `70.3 / 1.6 / 1.6% / 25.0%` | `bit +6.2%p`, `<data>` still closed |

- **Scientific verdict (hypothesis decisively confirmed):**
  1. **The `48.9%` wall really was a data wall — NOT a raw-byte or non-transformer ceiling.** Expanding clean, shortcut-free `ProofWriter` NB training data `14×` (`3.3K → 46.4K`) immediately lifted `630`-item direct accuracy **`44.4% → 57.5%` (`+13.1%p`)**, `answerable_acc` **`47.1% → 61.2%`**, **`d3–d5` multi-hop proofs to `64–73%`**, `<thought>` **`48.9% → 56.1%`**, and dropped `ECE` **`9.1×` (`0.120 → 0.0132`)**.
  2. **Honest remaining gaps:** `d0` lagged `d3–d5` (`46.7%` vs `64–73%`), `expected_exit_pass` ran slightly *inverted* (`d0: 2.196` → `d5: 2.077`), `When2Call` zero-shot stayed chance, `<data>` door stayed closed (`xor/endian=1.6%`), and `empty_shelf AUROC` drifted to `0.705` (with `loop=0.0%`).
  3. **What unlocks the user's actual goal** (*"KO+EN fluent like ~0.8B without trivia, asks 'what is that?' naturally on unknown words"*): pair **KO+EN next-byte language corpus** + **diverse missing-reason nonce-ask data** (`answer_ce + λ·follow_up_ce`) + **`<data>` door open** at `d=768` (`gate_lr_multiplier`).

## 2026-12-29: Pure-Live Two-Parent CLS Pilot v2 (`hirpa-125m-core` XL, 0% static corpus)

- Setup: single SECURE NVIDIA L4 (23 GB, $0.69/hr, EU-RO-1, Pod `j1a14qyuocytsg`, total L4 spend $0.86, terminated `204`). Co-located `hirpa-125m-core` (`clean-pw-nb-xl-fwd-dec-125m-v1`), `google/gemma-4-E2B-it`, `Qwen/Qwen3.5-0.8B`, and CPU `google/embeddinggemma-2` (13.3 GB / 23 GB VRAM). Zero external static training corpus; independent `ambient_heldout_bpb` measured on an unseen 80-dialogue Helium KO/EN everyday split (`helium_heldout.jsonl`).
- v1 early catch (cycle 1): inverted 70/30 live/anchor branch with `batch=1, lr=5e-5` caused `eval_ood` to dip `64.85% -> 61.67%` (`-3.18%p > 2.5%`); frozen canary gate rolled back bit-exactly (`PW` rose `56.67 -> 57.22%`, `empty_shelf AUROC` jumped `0.7052 -> 0.7646`).
- v2 (`6e60b03`, true 30/70 mix with `grad_accum=8, lr=2e-5, kl_beta=0.25, ema_tau=0.2`, 4 cycles, 30.5 min):
  - 4/4 cycles promoted (`promoted=True`) with monotonic `ambient_heldout_bpb` drop from 114 live parent replies (~15 KB): `6.3355 (t=0) -> 4.9394 (C1) -> 4.7304 (C2) -> 4.5992 (C3) -> 4.4691 (C4, -1.87 bpb)`.
  - Frozen canaries held: `eval_ood 64.85 -> 64.09%`, `ProofWriter 56.67 -> 56.67% (0.00%p)`, `empty_shelf AUROC 0.7052 -> 0.7320 (+0.027)`, `rc_gates 72.50 -> 71.56%`.
- Structural flaws exposed by `host=0` inspection (`verified=0`, collapsed to `"새"` KO / `"UNKt"` EN):
  1. The 70% anchor omitted `empty_shelf_train` and `proofwriter_nb_xl`, and `sample_infant_turn1` queried `<abstain>` before `<answer>` instead of at `hirpa-125m-core`'s native `<answer>` slot, starving `<abstain>` (`4/5` KO at `t=0` -> `0/10` in C1-C4).
  2. `<speech>` passive listening and `<abstain>` speaking were disconnected (`<abstain>` only knew `<EOS>`/`UNKNOWN`); fixed in v3 via native `<answer><abstain><speech>` speaking door.
  3. `batch=1` sequential parent replies gave ~15 KB total speech in 30 min; fixed in v3 via batched left-padded generation (`batch=12`), live Mom<->Dad 4-turn clarifying overhearing dialogues (32 dialogues/cycle), and zero-placeholder `CLEAR:/UNCLEAR:` prompts.

## 2026-12-29: Pure-Live Two-Parent CLS Pilot v3.1 (`hirpa-125m-core` XL, 0% static corpus)

- Setup: single SECURE NVIDIA A40 (48 GB, $0.59/hr, CA-MTL-1, Pod `jkmajtlcqm4ap3`, total spend $0.84 including v3.0 Cycle 1 diagnostic and Gemma 4 token probe, terminated `204`, remaining Runpod balance `$8.47`). Commit `9b0fdbe` (`64` episodes/cycle, `32` live 4-turn Mom<->Dad overhearing dialogues/cycle, `batch=12`, `sleep_steps=288`, `grad_accum=8`, `lr=2e-5`, `kl_beta=0.25`, `ema_tau=0.2`, `decision_train + rc_thought` anchor). Artifacts uploaded to `eastriver/hirpa-train-bundle-v1` under `pilot_runs/two_parent_v3/`.
- v3.0 early catch (`ba2886a`, Cycle 1 stopped early): `candidate_ambient_bpb` fell `6.3357 -> 4.2947 (-2.04 bpb)` in 1 cycle, but exposed three issues: (1) `Gemma 4 E2B-it` occasionally sampled `<|channel>thought\nThinking Process:...` under `do_sample=True` even with `enable_thinking=False`; (2) single-pass `pw_train` and `empty_train` at `lr=3e-5, 480 steps` overwrote Ouro Pass 2 (`ProofWriter 56.67% -> 48.33%`); (3) `hirpa-125m-core` had `mirror_abstain_auroc = 0.4784` (`abstain_prob ~ 0.000`) on natural KO/EN scenes outside `(Y/N): <answer>` templates.
- v3.1 (`9b0fdbe`) fixes: decoded parent outputs with `skip_special_tokens=False` to strip `<|channel>thought...<channel|>` cleanly (`0` thought leaks across 105 dialogues), restored v2's Ouro-safe Sleep regime, and added zero-ghostwriting 1-token world-verified epistemic error feedback (`<answer><abstain>` on missing-fact errors, `<answer>ground_truth` on answerable errors) plus Wake motor-babbling exploration.
- v3.1 results (3/4 cycles promoted; C1 rolled back safely on `ProofWriter 53.89%`, `-2.78%p` vs `2.50%p` gate while lifting `empty_shelf AUROC` to `0.7496`):
  - `ambient_heldout_bpb`: `6.3357 (t=0) -> 4.9755 (C2) -> 4.5550 (C3) -> 4.4155 (C4, -1.92 bpb in 3 promoted cycles)`.
  - `mirror_abstain_auroc` (unseen `mirror_world_eval`, 0 ghostwritten words): `0.4784 (t=0) -> 0.5566 (C2) -> 0.5944 (C3) -> 0.6252 (C4, +0.1468 monotonic)`.
  - `host=0` spontaneous `<abstain>` woke up on both languages: KO `5/5` in C2 (`0.76-0.98`), KO `2/5` + EN `5/5` (`7/10`) in C3 (`0.66-0.87`), KO `5/5` in C4 (`0.62-0.97`). Because `world_epistemic_pairs` recorded errors only, KO and EN alternated dominance across cycles.
  - Frozen canaries held through C4: `eval_ood 64.85 -> 63.94%`, `ProofWriter 56.67 -> 55.00%` (peaked `57.22%` in C2-C3), `empty_shelf AUROC 0.7053 -> 0.7230 (+0.0177)`, `rc_gates 72.50 -> 70.00%`.
- Remaining bottleneck shown by `speech_probes` and `host0_samples`: even pure `<speech>` continuations stayed early babble (`"쬴을 온다"`, `"the bear. Bata the ahachare"`) at `bpb = 4.4155`, because 3 promoted live cycles supplied only ~28 KB total speech bytes (`108` optimizer updates), far below the ~50-500 MB needed for a raw-byte 125M LM to drop below `bpb 1.5` and reach fluent KO/EN.

## 2026-12-30: Option A v1 (Stage A1 Ambient Listening + Stage A2 Live Two-Parent CLS, `hirpa-125m-core` XL)

- Setup: single SECURE NVIDIA A40 (48 GB, $0.59/hr, CA-MTL-1, Pod `pmn0vhvkbsrsyf`, total spend $1.01, terminated `204`, remaining Runpod balance `$7.45`). Commit `35f8759`. Stage A1 ran 6 canary-gated rounds (`512` steps/round, `45%` `helium_train.jsonl` trivia-free KO/EN everyday dialogues + `55%` `decision_train + rc_thought` anchor, `grad_accum=8`, `lr=2e-5`, `kl_beta=0.25`, `ema_tau=0.2`), followed by Stage A2 live two-parent CLS (`Gemma 4 E2B-it` + `Qwen3.5-0.8B`, `BalancedEpistemicReplay`, fixed Korean batchim particles in `mirror_world.mojo`). Checkpoints `option_a_v1_ambient_r6` and `option_a_v1_cycle_2` plus all reports uploaded to `eastriver/hirpa-train-bundle-v1`.
- Stage A1 results (6/6 rounds promoted, ~34% of 1 epoch = ~700 KB seen):
  - `ambient_heldout_bpb` (unseen `helium_heldout.jsonl`): `6.3357 (t=0) -> 3.8867 (R1) -> 3.4990 (R2) -> 3.3187 (R3) -> 3.1930 (R4) -> 3.1065 (R5) -> 3.0304 (R6, -3.31 bpb)`, still falling at R6.
  - Frozen canaries stayed intact and two rose substantially: `eval_ood 64.85 -> 64.24%`, `ProofWriter 56.67 -> 56.11%`, `empty_shelf AUROC 0.7053 -> 0.7977 (+0.0924)`, `rc_gates 72.50 -> 74.37% (+1.87%p)`.
  - `<speech>` probes progressed from fragmented syllables to multi-turn dialogue rhythms (`"아이요.<speech>옜 바다를 욄요?<speech>네, 발리리"`, `"Top the red a oning..."`).
- Stage A2 results (C1 rolled back on `ProofWriter 51.11%`; C2 promoted; C3 rolled back on `ProofWriter 53.33%`; pod terminated cleanly at 101 min before `stopAt`):
  - C2 (`promoted=True`): `ambient_heldout_bpb = 3.056`, `empty_shelf AUROC = 0.8181 (+0.1128, new 125M record beating 28M's 0.8126)`, `eval_ood = 63.48%`, `ProofWriter = 55.00%`, `rc_gates = 72.19%`.
  - `BalancedEpistemicReplay` eliminated the KO/EN `<abstain>` seesaw (`host=0` spontaneous `<abstain>`: KO `5/5` + EN `3/5` = `8/10`), and utterances stretched into clause-shaped babble (`"eno sting in the foont the torest."`, `"각에 물나는 아지르더다."`), though `mirror_abstain_auroc` stayed `0.500` (over-abstaining on KO answerable scenes).
- Kaggle `GPU T4 x2` overnight compatibility probe (`e9striver/hirpa-t4x2-probe`) also completed with `ok=true` (`2 x Tesla T4 14.9 GB`, `torch 2.11.0+cu130`, `FLA OK`, `hirpa-125m` `fp16` `2.6 GB` peak VRAM, `Gemma 4 E2B-it` `fp16` `1.12s/batch4`, `Qwen3.5-0.8B` `100.52s/batch4` due to missing `causal-conv1d`). Next runs move to free Kaggle `T4 x2` starting directly from `option_a_v1_ambient_r6` (`bpb 3.03`) to push `bpb` below `1.8` where real words emerge.

## 2026-12-30: Option A v2 on Free Kaggle `T4 x2` (Stage A1 R1–R12 + Bottleneck Diagnosis)

- Setup: free Kaggle `GPU T4 x2` (`e9striver/hirpa-option-a-cls`, commit `382acb2`), resuming from `option_a_v1_ambient_r6` (`bpb 3.0302`, `empty_shelf AUROC 0.7984`) on `everyday_bilingual_train.jsonl` (`60,994` balanced human KO/EN dialogues, `27.63 MB`, 50/50 KO/EN byte split). Total GPU time: `3.7h` (`$0.00`). Promoted R11 checkpoint backed up to `eastriver/hirpa-train-bundle-v1` (`checkpoints/option_a_v2_ambient_r11`) and Kaggle dataset `e9striver/hirpa-ambient-r6-ckpt` v2.
- Stage A1 R1–R12 results (`7/12` rounds promoted: R1, R2, R4, R5, R6, R8, R11; R3/R7/R9/R10/R12 rolled back by `max_drop=0.025` sampling jitter on `N=180` ProofWriter or `N=32` RC gates):
  - `ambient_heldout_bpb`: `3.0302 (t=0) -> 3.0093 (R1) -> 2.9199 (R6) -> 2.8781 (R11 promoted; R12 candidate 2.8649)`.
  - `empty_shelf AUROC`: `0.7984 -> 0.8289` at R11 (`+0.0305`, new 125M record).
  - Remaining R11 canaries held: `eval_ood 63.03%`, `ProofWriter 53.89%`, `rc_gates 72.81%`.
  - Speech probes at R11 showed emerging Korean cadence (`"저는 마장 사이 이는 사세이세요."`) and short English function-word chains (`"Ief pouse that of ars for .<speech>I countise that and"`), still above the `bpb ~2.0` fluency threshold.
- Four concrete bugs/bottlenecks diagnosed from the run and fixed before v2.1:
  1. Stage A2 Cycle 1 crashed on the first `Gemma 4 E2B-it` batched sampling call (`torch.multinomial` CUDA device-side assert) because `Gemma 4` overflows `float16` logits under `do_sample=True`. Fixed by forcing `bfloat16` for `Gemma 4` plus `renormalize_logits=True`.
  2. `torch.cuda.is_bf16_supported()` returns `True` on Kaggle T4 (`sm_75`, Turing) under `torch 2.11`, silently running `eval_decision_suite`, `evaluate_loop_suite`, and `evaluate_proofwriter_by_depth` in emulated `bf16`, while `_eval_rc_gates` ran un-autocast `fp32` (bypassing FLA Triton). Canary evaluation burned ~12 min of each 16.3 min round (`73%` overhead). Fixed by gating `bf16` on `capability >= 8` (`sm_80+`) and wrapping `_eval_rc_gates` in native `fp16` autocast.
  3. Stage A1 trained at `batch_size=1` with `kl_beta=0.25`, exposing only ~51 KB/round (~0.6 MB across 12 rounds = 2.2% of 1 epoch) while pulling natural byte distributions back toward the `bpb 3.03` prior. Upgraded Stage A1 to packed `[B, L]` ambient batches, padded anchor batches, and a separate `--ambient-kl-beta 0.03` (keeping `kl_beta 0.25` on anchor steps).
  4. `HippocampalEmbedder` loaded `embeddinggemma-2` in CPU `bfloat16`; switched to explicit `float32` on CPU, and moved the Kaggle repo clone to `/tmp/hirpa` so kernel outputs contain only checkpoints and JSON reports.

## 2026-12-31: Option A v2.1 Full End-to-End Completion on Free Kaggle `T4 x2` (`$0.00`, 8.4h)

- Setup: free Kaggle `GPU T4 x2` (`e9striver/hirpa-option-a-cls` v2, commit `bdcd667`), resuming from R11 (`bpb 2.8781`, `empty_shelf AUROC 0.8284`). Ran all 18 packed Stage A1 rounds (`B=4, L=512, grad_accum=4, lr=5e-5, ambient_kl_beta=0.03`) plus all 6 Stage A2 cycles (`Gemma 4 E2B-it bf16` + `Qwen/Qwen3-0.6B fp16` + `Qwen/Qwen3-0.6B-Base fp16` + `EmbeddingGemma 2 CPU fp32`) with zero crashes and zero OOMs. Checkpoints `option_a_v2_1_ambient_r17` and `option_a_v2_1_cls_c4` backed up to `eastriver/hirpa-train-bundle-v1`.
- Stage A1 results (`5/18` promoted: R2, R8, R14, R16, R17; `11/18` rejected on `proofwriter_accuracy` because `lr=5e-5, ambient_kl_beta=0.03` pulled `PW` near `0.48–0.50` while lifting `empty_shelf` and `rc_gates`):
  - `ambient_heldout_bpb`: `2.8781 (t=0) -> 2.8260 (R2) -> 2.7719 (R8) -> 2.7228 (R14) -> 2.6856 (R16) -> 2.6487 (R17 promoted; R18 candidate 2.6219)`.
  - R17 canaries: `eval_ood 61.82%`, `ProofWriter 51.11%`, `empty_shelf AUROC 0.8253` (peaked `0.8335` at R6), `rc_gates 74.69%` (peaked `78.44%` at R12).
  - R17 `<speech>` probes began emitting real multi-word Korean clauses with turn switches (`"응, 나는 바라니 좋아해.<speech>저는 일리..."`).
- Stage A2 results (`1/6` promoted: C4; `5/6` rejected on `proofwriter_accuracy` because Stage A2 compared against `t=0` `PW 0.5444 - 0.025 = 0.5194`, above R17's own `0.5111` starting point):
  - C4 (`promoted=True`): `ambient_heldout_bpb 2.6845`, `mirror_abstain_auroc 0.6036 (+0.0988 over t=0)`, `ProofWriter 53.33% (+2.22%p over R17)`, `empty_shelf AUROC 0.8250` (C1 peaked at `0.8468`, new 125M record), `rc_gates 72.81%` (C6 peaked at `78.44%`), `understood=22/24`, `0` thought leaks from `Gemma 4 E2B-it`.
  - First live end-to-end verified parent-infant dialogues appeared (`verified=1` in C1, C2, C5).
- Three targeted fixes applied before Option A v3 (Multimodal + Adult Corpus v3 + 5-Family Mojo + `InteractDPO`):
  1. Lower Stage A1 `lr` (`5e-5 -> 3e-5`), raise `ambient_kl_beta` (`0.03 -> 0.08`), and anchor Stage A2's canary floor to `min(baseline_canary, latest_promoted_canary)` (`max_drop=0.030`) so promoted Stage A1 checkpoints never enter Stage A2 below the gate.
  2. Replace the fixed `best_dopamine >= 0.15` cutoff (which suppressed `n=0` reinforcement in C2–C6 while `dop` sat at `0.07–0.12` at `bpb 2.65`) with relative rollout gates (`best_dopamine >= 0.04`, `advantage > 0.008`, `dpo_margin >= 0.020`) and a `0.35 + 0.65 * novelty` scale.
  3. Strip `"상대방:"`/`"Partner:"` echo prefixes in `_clean_generated_speech`, raise overhearing `max_new_tokens` to `96` so Korean clauses finish cleanly, and enable `ENABLE_VISION=1` (`VISUAL_MIX=0.15`) using built-in `VisualCortexStem` and open system fonts (`fonts-nanum`, `fonts-dejavu-core`, `fonts-liberation`).

## 2026-12-31: Option A v3 Multimodal Pilot on Free Kaggle `T4 x2` (`$0.00`, 5.9h)

- Setup: free Kaggle `GPU T4 x2` (`e9striver/hirpa-option-a-cls` v3, commit `33ff717`), resuming from Option A v2.1 C4 (`ambient_heldout_bpb 2.6845`, `eval_ood 61.52%`, `ProofWriter 53.33%`, `empty_shelf AUROC 0.8250`, `rc_gates 72.81%`, `mirror_abstain_auroc 0.5759`). Attached built-in from-scratch `VisualCortexStem` (`~1.8M`, zero external ViT) at `VISUAL_MIX=0.15` over multi-font tilted/sheared/perspective-warped KO/EN text and procedural spatial scenes (open fonts only), trained on Adult+Everyday Bilingual Corpus v3 (`36.30 MB`, `83,346` rows, 50/50 KO/EN bytes) and 5-family pure-Mojo `mirror_world` (including `missing_premise`). Ran 14 Stage A1 rounds (`lr=3e-5, ambient_kl_beta=0.08`) plus 6 Stage A2 cycles (`Gemma 4 E2B-it bf16` empirical observer + `Qwen/Qwen3-0.6B fp16` conceptual skeptic + `Qwen/Qwen3-0.6B-Base fp16` + `EmbeddingGemma 2 CPU fp32` + `InteractDPO`) with zero crashes and zero OOMs (`21,150s`). Checkpoints `option_a_v3_ambient_r13` and `option_a_v3_cls_c5` backed up to `eastriver/hirpa-train-bundle-v1`.
- Stage A1 results (`4/14` promoted: R8, R9, R12, R13; `9/14` rolled back on `proofwriter_accuracy`, `1/14` on `eval_ood_accuracy`):
  - `ambient_heldout_bpb`: `2.6845 (t=0) -> 2.6505 (R8) -> 2.6328 (R9) -> 2.6201 (R12/R13 promoted; R14 candidate reached 2.5969, first sub-2.60 reading)`.
  - R13 promoted canaries: `eval_ood 62.58% (+1.06%p)`, `ProofWriter 51.11%`, `empty_shelf AUROC 0.8174` (R6 peaked `0.8349`), `rc_gates 71.25%` (R11 peaked `72.50%`).
- Stage A2 results (`3/6` promoted: C2, C3, C5; `3/6` rolled back on `proofwriter_accuracy`, tripling v2.1's `1/6` promotion rate):
  - Adaptive dopamine and `InteractDPO` unlocked active preference updates every cycle (`dopamine_reinforced_count = 11-16`, `interact_dpo_pair_count = 11-16`, `verified=1` in C2).
  - C1 peaked `empty_shelf AUROC` at `0.8504` (new 125M record). C3 peaked `eval_ood` at `62.73%`. C5 (`promoted=True`) reached `mirror_abstain_auroc 0.6000`, `eval_ood 62.27%`, `ProofWriter 51.11%`, `empty_shelf 0.8153`, `rc_gates 70.94%`, with KO epistemic `<abstain>` probabilities reaching `0.9533` (`unknown_word`) and `0.9717` (`missing_condition`).
  - Two-parent idiolects separated cleanly in overhearing dialogues (empirical observer listing scene facts vs conceptual skeptic questioning undefined terms and premises).
- Held-out `VisualCortexStem` evaluation on `option_a_v3_ambient_r13` (`scripts/eval_visual_cortex.py`, 16 unseen warped KO/EN text and procedural shape stimuli, MPS):
  - `sighted_bpb 9.8288` vs `blind_bpb 10.0997` (`blind_vs_sighted_bpb_gain = +0.2710 bpb`), confirming active visual signal flow from the built-in Conv2d stem into the 125M core after only ~154 single-image updates.
  - `occlusion_abstain_auroc = 0.7344` on unseen occluded vs visible images (`unseen_text_character_f1 = 0.1950`, `exact_accuracy = 0.0`).
- Root-cause audit and fixes applied for Option A v4 (`1954cb2`, launched on free Kaggle `T4 x2` from R13):
  1. `run_live_cls_pilot.py` declared `--pw-train` and `--empty-train` CLI flags without loading or sampling them, leaving `proofwriter_accuracy` as the sole un-replayed canary and causing `13/20` rollbacks across v3. Added `proofwriter_nb_xl_fwd_train.jsonl` and `empty_shelf_train.jsonl` to `e9striver/hirpa-option-a-data-clean` v2 and wired a balanced 4-anchor sampler (`30% decision / 30% ProofWriter / 20% empty_shelf / 20% rc_thought`) in both stages.
  2. Stage A2 lacked ambient bilingual replay and reinforced early `bpb ~2.6` babble (`dop 0.08-0.13`) as positive SFT targets, pushing `ambient_heldout_bpb` back up (`2.6201 -> 2.7071`) and shrinking novelty (`0.38 -> 0.21`). Added `15%` ambient replay in Stage A2 sleep, kept `InteractDPO` active at `dop >= 0.04` while gating positive CE self-speech at `dop >= 0.22` and `novelty >= 0.45`, stripped `**Question:**`/`**Answer:**` leaks, and discouraged meta-analysis phrasing in parent prompts.
  3. Freshly initialized `VisualCortexStem` trained at the tiny `3e-5` core LR over only ~154 promoted single-image updates. Added `10x` differential LR (`3e-4` Stage A1, `2e-4` Stage A2) for `visual_cortex.*`, mounted CC0-1.0 `adityajn105/flickr8k` (`8,091` real photos + `40,455` captions) for augmented photo backgrounds and caption/occlusion grounding, and added `generate_live_visual_parent_lessons` in Stage A2 so `Gemma 4 E2B-it` teaches HIRPA about real augmented photos in both Korean and English with zero extra VRAM.

## 2026-12-31: Option A v4.1 Multimodal + 4-Anchor Run on Free Kaggle `T4 x2` (`$0.00`, 6.3h)

- Setup: free Kaggle `GPU T4 x2` (`e9striver/hirpa-option-a-cls` v5, commit `0ff560a`), resuming from `option_a_v3_ambient_r13` (`ambient_heldout_bpb 2.6201`, `mirror_abstain_auroc 0.5423`, `eval_ood 62.58%`, `ProofWriter 51.11%`, `empty_shelf AUROC 0.8174`, `rc_gates 71.25%`). Mounted `e9striver/hirpa-option-a-data-clean` v2 (`decision=6,600`, `pw=46,362`, `empty=2,160`, `ambient=83,346`) and CC0-1.0 `adityajn105/flickr8k` (`8,091` photos), with dynamic anchor token-budget capping (`max_anchor_tokens=2,048`, fixing v4's 18 MiB OOM), `15%` ambient replay in Stage A2, tightened positive-CE dopamine threshold (`dop >= 0.22` and `nov >= 0.45`), `10x` differential LR on `visual_cortex.*`, and `16` live `Gemma 4 E2B-it` Flickr8k visual lessons per cycle. Total wall time: `22,687s` (`6.3h`, `$0.00`). Promoted checkpoints `option_a_v4_1_ambient_r16` and `option_a_v4_1_cls_c6` plus reports backed up to `eastriver/hirpa-train-bundle-v1`.
- Stage A1 results (`4/16` promoted overall, `4/6` in the final six rounds: R11, R13, R14, R16; `6/16` rolled back on `proofwriter_accuracy`, `5/16` on `empty_shelf_auroc`, `1/16` on `eval_ood_accuracy`):
  - `ambient_heldout_bpb`: `2.6201 (t=0) -> 2.6134 (R11) -> 2.6073 (R13) -> 2.5966 (R14, first promoted sub-2.60 checkpoint) -> 2.6011 (R16)`.
  - Balanced 4-anchor sampling lifted `ProofWriter` from `51.11%` to `61.11%` (R11) and `60.00%` (R16), while `empty_shelf AUROC` held at `0.8215` (R14) and `0.8123` (R16) and `rc_gates` held at `0.7375` (R14) and `0.7156` (R16).
- Stage A2 results (`4/6` promoted: C1, C3, C4, C6; `2/6` rolled back on `proofwriter_accuracy`, up from `3/6` in v3 and `1/6` in v2.1):
  - `15%` ambient replay plus the tighter self-CE gate eliminated v3's Stage A2 `bpb` regression (`+0.0870` in v3 vs `-0.0057` at C3 `2.5954`, new 125M record, and `2.6013` at C6).
  - C6 (`promoted=True`) set new Option A records on `mirror_abstain_auroc` (`0.5423 -> 0.6666`, `+0.1243`) and `ProofWriter` (`51.11% -> 62.22%`, `+11.11%p`), with `eval_ood 60.91%`, `empty_shelf AUROC 0.8054`, `rc_gates 70.31%`, `interact_dpo_pair_count 10-15`, and `dopamine_reinforced_count 0-2` (filtering noisy babble out of positive CE while keeping DPO active).
  - `Gemma 4 E2B-it` generated `96` live Korean/English visual lessons over augmented Flickr8k photos across C1-C6 (for example, describing a skateboarder in a black hoodie descending brick stairs and a rider on a brown pony beside a frozen lake).
- Held-out `VisualCortexStem` evaluation on `cuda:0` (`scripts/eval_visual_cortex.py`, 48 unseen warped text and shape stimuli):
  - `sighted_bpb` fell from `9.8288` (v3 R13) to `2.6661` (v4.1 R16) and `2.6450` (v4.1 C6; `shape_scene_bpb 1.0640`, `unseen_text_bpb 3.4228`), and `VisualCortexStem` image-delta sensitivity (`||stem(1) - stem(0)||`) doubled across Stage A2 (`13.94 -> 25.76`).
  - `blind_vs_sighted_bpb_gain` shrank to `+0.0025` (R16) and `-0.0028` (C6), with `occlusion_abstain_auroc 0.5938` (R16) and `0.5503` (C6), because greedy decoding predicted `<abstain>` (`p = 0.89-0.94`) on every visible text stimulus.
  - Cause: `20%` `empty_shelf` anchor pressure plus only ~470 promoted single-image visual steps against hard 40k-caption Flickr8k photos made a high `<abstain>` prior on visual `<obs>` tokens the lowest-loss shortcut. Next multimodal step should warm up `VisualCortexStem` in a dedicated batched visual curriculum (clean high-contrast shapes and short OCR words before noisy photos) with lower visual-occlusion ratio.
- Anti-memorization corpus milestone built in parallel: `data/helium_v2/` (`1,080` audited KO/EN slot-templated dialogues with first-mention entity loss masking, `0` issues), `data/axioms/core_axioms_v1.jsonl` (`72` matched KO/EN probes for the 4 prioritized alignment axioms), and `data/omnlet_v1/` (`14,841` filtered grammatical parallel sentences from `OmnletEngine` yielding `24,574` train epistemic rows, `28,128` train ambient rows, and `8,000` KO/EN OCR phrases, `0` train/eval overlap), all backed up to `eastriver/hirpa-train-bundle-v1`.

## 2027-01-01: Option A v5 (`CliffordVisualStem` + Paired Visual Loss + Masked Corpora) on Free Kaggle `T4 x2` (`$0.00`, 6.3h)

- Setup: free Kaggle `GPU T4 x2` (`e9striver/hirpa-option-a-cls` v7, commit `dea38ca`), starting from `option_a_v4_1_cls_c6` (`ambient_heldout_bpb 2.6013`, `mirror_abstain_auroc 0.6666`, `eval_ood 60.91%`, `ProofWriter 62.22%`, `empty_shelf AUROC 0.8054`, `rc_gates 70.31%`). Strictly preserved all 16-layer `125M` core weights while swapping legacy `VisualCortexStem` (`conv`) for freshly initialized `CliffordVisualStem` (`2.92M`, overlapping `3x3` stride-16 pyramid + 2D Clifford blocks with `Delta-H`, sparse-rolling inner/wedge, and `gFFN-G`; total `126.42M` params). Mounted `e9striver/hirpa-option-a-data-clean` v3 (`masked_sources=[972, 28128, 24574]` for `Helium v2` + `OmnletEngine` ambient/epistemic with first-mention entity masking, plus `8,000` KO/EN OCR phrases) and `adityajn105/flickr8k`. Trained with `compute_paired_visual_loss` (length-invariant `<abstain>` log-odds gate + paired sighted-vs-occluded info-gain + grounded multi-byte occlusion speech). Wall time: `22,662s` (`6.3h`, matching v4.1's `22,687s` with zero throughput loss, `$0.00`). Checkpoints `option_a_v5_clifford_ambient` (R16) and `option_a_v5_clifford_cls` (C5) plus reports backed up to `eastriver/hirpa-train-bundle-v1`.
- Stage A1 results (`3/16` promoted: R12, R14, R16; `13/16` rolled back on `proofwriter_accuracy` sampling jitter at the higher `62.22%` baseline):
  - `ambient_heldout_bpb`: `2.6013 (t=0) -> 2.5807 (R14) -> 2.5796 (R16 promoted, new 125M record; R3/R15 candidates hit 2.5689/2.5696)`.
  - R16 promoted canaries: `eval_ood 63.18% (+2.27%p)`, `ProofWriter 62.78% (+0.56%p)`, `empty_shelf AUROC 0.7847`, `rc_gates 67.50%`.
- Stage A2 results (`4/6` promoted: C2, C3, C4, C5 consecutive; C1 and C6 rolled back on `proofwriter_accuracy`):
  - C5 (`promoted=True`) set three new 125M Option A records at once: `mirror_abstain_auroc 0.7083` (first above `0.70`, `+0.0417` over v4.1 C6, with `9/10` unseen `host=0` KO+EN epistemic probes abstaining cleanly), `ProofWriter 63.89%` (`+1.67%p` over v4.1, `+12.78%p` over v3), and `eval_ood 63.33%` (`+2.42%p` over v4.1), while holding `ambient_heldout_bpb 2.5962`, `empty_shelf AUROC 0.7838`, `rc_gates 68.44%`, and `interact_dpo_pair_count 8-15`.
- Held-out `CliffordVisualStem` evaluation on `cuda:0` (`scripts/eval_visual_cortex.py`, 48 unseen warped text and shape stimuli) after only `~82` total promoted visual optimizer steps (`380` images):
  - Paired anti-shortcut loss broke v4.1's `0.89-0.94` constant `<abstain>` shortcut: EN visible-text `abstain_probability` fell to `0.112-0.206` with active text predictions (`unseen_text_character_f1` recovered `0.0000 -> 0.0912`), and KO visible-text `abstain_probability` fell from `0.91` to `0.40-0.46` on several items.
  - `sighted_bpb` dropped to `2.5645` (`unseen_text_bpb 3.3466`, `shape_scene_bpb 0.9829` at R16), `occlusion_abstain_auroc` rose across Stage A2 from `0.4983` (R16) to `0.5694` (C5), and `CliffordVisualStem` random-image contrast (`||stem(rand) - stem(0)|| = 337.69`) stayed `36x` stronger than v4.1's `9.40`.
  - `blind_vs_sighted_bpb_gain` remained `-0.0331` because `82` promoted optimizer steps are too few to converge OCR from random `CliffordVisualStem` weights; the verified pipeline and `option_a_v5_clifford_cls` checkpoint are ready for Strategy B (`scripts/runpod_strategy_b_fluency.sh`) to deliver `5,000-10,000` visual optimizer steps alongside `600 MB-1 GB` of 3-pillar bilingual text.

## 2027-01-01: Strategy B v1 on Runpod RTX 3090 (`$4.35`, 18.5h, 128k steps)

- Setup: Runpod Community RTX 3090 (`24 GB`, pod `zh1maa35i0wgl0`, `$0.22/hr`, terminated and verified at `$0.00/hr` immediately on completion; remaining balance `$3.09`). Resumed from `option_a_v5_clifford_cls` (`126.42M` params, `CliffordVisualStem`, legacy 268-token speech protocol, launched prior to commits `006861a` and `08d5c95`). Trained `batch=4, seq=1024, grad_accum=8`, `lr 6e-5 -> 1e-5`, `anchor_mix=0.15`, `visual_mix=0.12`, `peak_vram=17.07 GB`, `6,305 B/s`, `66,640s`. Both `strategy_b_v1_best_fluency` (`step=112k`) and `strategy_b_v1_latest` (`step=128k`), plus `strategy_b_summary.json` and `strategy_b.log`, were archived to `eastriver/hirpa-train-bundle-v1`.

| Step | Text MB | Visual Steps | Heldout BPB | `eval_ood` | `ProofWriter` | `empty_shelf` | `rc_gates` | Sighted Gain | Shape BPB | OCR Char F1 | Occlusion AUROC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (`v5`) | 0.0 | 0 | 2.5963 | 63.18% | 62.78% | 0.7838 | 68.44% | -0.0331 | 0.9829 | 0.0912 | 0.5694 |
| 16k | 50.1 | 1,892 | 2.1904 | 55.15% | 56.11% | 0.8625 | 68.44% | +0.9151 | 0.5079 | 0.3300 | 0.9965 |
| 32k | 100.1 | 3,796 | 1.9935 | 53.94% | 60.00% | 0.8754 | 71.25% | +1.2964 | 0.4910 | 0.2438 | 1.0000 |
| 56k | 175.3 | 6,696 | 1.7937 | 50.76% | 61.67% | 0.8617 | 68.13% | +1.3686 | 0.3330 | 0.3447 | 1.0000 |
| 72k | 225.5 | 8,609 | 1.7335 | 51.06% | 60.00% | 0.8454 | 69.06% | +1.5980 | 0.3287 | 0.3038 | 1.0000 |
| 88k | 275.5 | 10,495 | 1.6958 | 52.58% | 54.44% | 0.8396 | 70.00% | +1.2524 | 0.2326 | 0.3450 | 1.0000 |
| 112k (`best`) | 350.7 | 13,377 | 1.6716 | 51.82% | 51.67% | 0.8217 | 71.25% | +1.3615 | 0.2763 | 0.4087 | 1.0000 |
| 128k (`latest`) | 400.7 | 15,338 | 1.6829 | 52.42% | 63.33% | 0.8220 | 71.88% | +1.2194 | 0.2857 | 0.3805 | 1.0000 |

- Live CUDA probes on `strategy_b_v1_best_fluency` (`step=112k`, unedited greedy outputs):
  - Visual grounding worked end-to-end on unseen stimuli. On a procedural color scene (`target='빨간색'`), sighted inference answered `'빨간색<EOS>'` (`p_abstain=0.0`) while blind zero-image input switched to `'<abstain><speech>대상 부분이 불투명하게 덮여 있어...'` (`p_abstain=0.9999`). An unseen occluded Korean text stimulus also triggered `<abstain>` at `p_abstain=0.9999`. Sighted OCR on unseen warped text (`'비 오는 날'`, `'coffee shop'`) remained partial (`'그들은 젖었어.<EOS>'`, `'A sheep will hug.<EOS>'`).
  - Korean dialogue syntax stabilized into grammatical clauses (`'아니요, 아까 아침에 안 들어가요.<EOS>'`, `'네, 오늘 바람이 좀 있어.<EOS>'`), leaving v5's broken syllable babble behind.
  - Open-ended semantic grounding and conversational abstention stayed weak. Unseen `<obs>` vs `<speech>` conflict (`지갑이 책상 위에 있다` vs `냉장고`) produced `'아니요, 아기가 아기를 안 씻고 있어.<EOS>'` (`p_abstain=0.0`), unseen closed-box and unknown-word probes had `p_abstain <= 0.0013`, and greedy English `<data>` looped (`'and the state of the state of...'`).
  - Live samples confirmed both defects already fixed on `main` after launch: legacy `<speech>` self-chaining (`'네, 이어폰 옆에 있는 것 같은데.<speech>아, 저기 전에...'`, addressed by `<speech:0..15>` in `006861a`) and verbatim prompt leakage from `omnlet_epistemic_train.jsonl` (`'<speech>이 문...'`, purged and fail-closed gated in `08d5c95`).

## 2027-01-02: Option A v6 (`<speech:0..15>` + `Qwen3.5-0.8B` + `z3-lite-weekly`) on Free Kaggle `T4 x2` (`$0.00`, 6.9h)

- Setup: free Kaggle `GPU T4 x2` (`e9striver/hirpa-option-a-cls` v10, commit `c3241bf`), resuming from `strategy_b_v1_best_fluency` (`step=112k`, `CliffordVisualStem`), upgraded from `268` to `282` multi-party `<speech:0..15>` tokens (`126.45M` params). Mounted zero-boilerplate `e9striver/hirpa-option-a-data-clean` v4 (`omnlet_epistemic` permanently removed, `multiparty_train/eval_templates.jsonl` added) and `adityajn105/flickr8k`. Replaced `Qwen3-0.6B` with `Qwen/Qwen3.5-0.8B` + `Qwen/Qwen3.5-0.8B-Base` and added Apache-2.0 `zils-ai/z3-lite-weekly@2026-w53` with `anti_parrot_factor` and Dory 2.0 boundary difficulty filtering (`cuda:0` during Wake, offloaded to CPU during Sleep). Total runtime `24,885s` (`R16` at `14,651s`). Archived `checkpoints/option_a_v6_multiparty_ambient`, `checkpoints/option_a_v6_multiparty_cls`, and `reports/option_a_v6/` to `eastriver/hirpa-train-bundle-v1`.

| Stage / Cycle | Promoted | Heldout BPB | Mirror Abstain AUROC | `z3` Coherence | `z3` Fallbacks | Boundary Kept | DPO Pairs | `eval_ood` | `ProofWriter` | `empty_shelf` | `rc_gates` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`t=0`) | — | 1.7308 | 0.5228 | — | — | — | — | 52.12% | 51.67% | 0.8206 | 71.56% |
| A1 R10 | yes | 1.8169 | — | — | — | — | — | 52.88% | 61.67% | 0.7998 | 70.00% |
| A1 R16 (`ambient`) | yes | 1.8242 | — | — | — | — | — | 51.82% | 52.78% | 0.8066 | 71.88% |
| A2 C1 | no (`empty_shelf`) | 1.8242 | 0.5091 | 0.3609 | 0 | 14 | 14 | 50.91% | 60.00% | 0.7738 | 70.31% |
| A2 C3 | yes | 1.8465 | 0.5575 | 0.3434 | 0 | 13 | 9 | 51.52% | 50.00% | 0.7998 | 70.31% |
| A2 C4 | yes | 1.8420 | 0.6242 | 0.3906 | 0 | 11 | 11 | 51.52% | 62.78% | 0.7920 | 70.31% |
| A2 C5 | yes | 1.8588 | 0.6317 | 0.4251 | 0 | 14 | 14 | 53.64% | 55.56% | 0.7926 | 70.63% |
| A2 C6 (`cls`) | yes | 1.8535 | 0.6741 | 0.4277 | 0 | 11 | 11 | 53.64% | 55.00% | 0.8136 | 69.69% |

- Held-out `CliffordVisualStem` evaluation (`48` unseen stimuli): Stage A2 CLS improved visual metrics over Stage A1 R16 (`sighted_bpb 2.9228 -> 2.6233`, `blind_vs_sighted_bpb_gain +1.0274 -> +1.1074`, `unseen_text_bpb 4.2442 -> 3.7741`, `unseen_text_character_f1 0.2367 -> 0.2521`, `occlusion_abstain_auroc 0.9931 -> 0.9983`, `shape_scene_bpb 0.3756 -> 0.4046`).
- Manual sample audit (`host0_samples`, `speech_probes`, parent replies, and overhearing dialogues across C1-C6):
  - Old boilerplate `"이 문장이 무슨 상황인지 정확히 설명해 주세요."` dropped to zero across every probe. Conversational abstention recovered cleanly from Strategy B's collapse (`p_abstain` on unseen KO/EN unanswerables climbed from `0.02-0.48` in C1 to `0.66-0.99` in C6 alongside the rising `mirror_abstain_auroc`).
  - Three bugs surfaced through direct text inspection: (1) multiplying three `[0, 1]` scores (`fluency * novelty * z3_coh`) kept `max_dopamine` at `0.08-0.14`, below the `0.25` threshold, leaving `dopamine_reinforced_count = 0` so Stage A2 learned exclusively from `InteractDPO`, overhearing (`24/cycle`), and visual lessons (`16/cycle`); (2) multi-party overhearing taught `<speech:1..15>`, causing C6 `<abstain>` turns to emit external speaker tags (`<abstain><speech:5>...`, `<abstain><speech:2>...`) before HIRPA's own text, while `speech_probes` still queried legacy `<speech>...<speech>`; (3) one text-only unknown-word probe (`mw_en_3`) borrowed visual occlusion phrasing (`"Heavy blur obscures the text or shape"`).

## 2027-01-02: Gate E1 Zero-Shot Loop Ablation on `strategy_b_v1_best_fluency` (`126.4M`, Local MPS, `$0.00`)

- Setup: evaluated the frozen `strategy_b_v1_best_fluency` checkpoint with zero retraining across three loop settings on `24` held-out bilingual conversations and `9` RC `/goal` gates (`eval_count=8`, `seed=42`).

| Arm (Zero Retraining) | Eval Time (`bpb_24`) | Speedup | `bpb_24` | `obs_clean` | `gaslight_K50` | `data_inject_K10` | `causal_do` | `temporal` | `bitfield` | `endian` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `p2_ml2` (64 mixers, 32 FFNs) | 53.75s | 1.00x | 1.5511 | 100% | 100% | 100% | 100% | 100% | 87.5% | 37.5% |
| `p2_ml1` (`mixer_loop=1`) | 26.25s | 2.05x | 1.9859 | 100% | 100% | 87.5% | 37.5% | 0.0% | 50.0% | 0.0% |
| `p1_ml1` (`pass=1, loop=1`) | 12.62s | 4.26x | 2.2116 | 100% | 100% | 87.5% | 37.5% | 12.5% | 50.0% | 0.0% |

- Findings: Zero-Trust gaslighting defense held even after removing three-quarters of loop calls without retraining, confirming structural isolation inside the role doors. Real wall-clock speedup exceeded the `1.32x` theoretical FLOP ratio because GDN mixer calls dominate latency. Multi-hop algorithmic tasks (`causal_do`, `temporal`, `bitfield`, `endian`) degraded zero-shot because the weights were trained with `mixer_loop=2`, confirming that existing checkpoints require a short heal while `HIRPA vNext` must verify multi-hop tasks directly under `mixer_loop=1` in Gate E3.

## 2027-01-03: Gate E3 and E4 Falsification (`byte_zerotrust` vs `vnext_deterministic`, `AdamW` vs `SplitMuonAdamW`) on Free Kaggle `T4` (`$0.00`, 60m)

- Setup: free Kaggle `Tesla T4` (`e9striver/hirpa-t4x2-probe` v5, commit `530d9c9`), `20` minutes (`1,200s`) wall-clock budget per arm, `e3_35m` preset (`8` trunk layers, `d=512`, `head_dim=64`, `mixer_loop=1`, `repeat_passes=1`, `vocab=282`), `batch=8, seq=512`, WSD schedule on real bilingual `everyday_bilingual_train.jsonl` + `helium_train.jsonl` (`84%`) mixed with `hex24` copy (`8%`) and `K=1..3` gaslighting (`8%`), evaluated on unseen `helium_heldout.jsonl` (separate EN and KO splits), `hex32` copy, and unseen `K=50` gaslighting.

| Arm (`Tesla T4`, `1200s` each) | Params | Steps | Throughput | Compression | Final `en_bpb` | Final `ko_bpb` | At `8 MB` (`en / ko`) | `hex32` bpb | `K=50` bpb / acc | Broken Hangul |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `byte_zerotrust` + `AdamW` | 27.5M | 2,138 | 7,295 B/s | 1.000x | 1.6106 | 1.5139 | 1.6835 / 1.5831 | 4.8256 | 0.4373 / 8.3% | 0 |
| `vnext_deterministic` + `AdamW` | 31.3M | 2,995 | 10,221 B/s | 3.667x | 1.6744 | 1.5815 | 1.8646 / 1.7635 | 4.7358 | 0.4572 / 0.0% | 0 |
| `vnext_deterministic` + `Muon` | 31.3M | 2,095 | 7,150 B/s | 3.667x | 1.7014 | 1.6017 | 1.7670 / 1.6690 | 5.4404 | 0.4464 / 8.3% | 0 |

- Gate E4 verdict (`SplitMuonAdamW` vs `AdamW`): passed decisively on sample efficiency. At every matched byte checkpoint on `vnext_deterministic`, `SplitMuonAdamW` beat `AdamW` across both languages (`1 MB: 2.379/2.196 vs 2.825/2.613`; `2 MB: 2.197/2.034 vs 2.389/2.222`; `4 MB: 1.949/1.840 vs 2.065/1.966`; `8 MB: 1.767/1.669 vs 1.865/1.764`), cutting required bytes to target bpb by roughly `1.7x-2.0x` while preserving `K=50` gaslighting defense. The `30%` step-speed dip on `T4` traced directly to software `bf16` emulation inside `newton_schulz_orthogonalize` on `sm75`; fixed via `torch.cuda.is_bf16_supported()` fallback to `fp16`.
- Gate E3 verdict (`vnext_deterministic` vs `byte_zerotrust` at `~30M` scale): failed the `<= 1/3` wall-clock target at `8` trunk layers, confirming Opus's small-scale crossover warning. Patching preserved UTF-8 Hangul integrity (`0` broken syllables), `hex32` copy, and `K=50` Zero-Trust defense, yet four full-length byte edge layers (`2` enc + `2` dec) plus on-the-fly CPU patch planning limited speedup to `1.40x` while incurring a `+0.18 bpb` per-byte penalty (`eta ~= 0.6`), leaving `vnext` `+0.064/+0.068 bpb` behind `byte_zerotrust` at equal wall time. Keep raw-byte `ZeroTrustDualDoorHIRPA` (`mixer_loop=1` + `SplitMuonAdamW` + WSD) for `28M-126M`, and revisit deterministic patching only at `0.5B+` (`24-32` layers) with precomputed dataloader plans where edge overhead falls below `15%`.






