# Experiment Log (`exp/relational-carving-v1`)

Baseline (`main` @ `0496c9f`, 2-seed `42, 43` mean, `eval_count=64`):

| Round | Hypothesis | Status | `causal_ood` | `temporal_ood` | `bitfield` | `xor` | `endian` | `obs_clean` | `K5` | `K50` | `abstain` | Notes |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | No-thought baseline (`1200 steps`) | base | 23.4% | 0.0% | ~53% (prior) | ~0% (prior) | ~0% (prior) | 100% | 91.4% | 26.6% | 93.8% | `full_attn_rope_5l`: `K5=14.1%`, `K50=5.5%`, `causal=44.5%`, `temp=0.0%`, `abstain=31.3%` |
| 1 | Open-noun + compact `<thought>` (`2000 steps`, `abstain=7%`) | reject | 80.5% (`100/60.9`) | 0.0% | 47.7% (`51.6/43.8`) | 0.8% (`0.0/1.6`) | 0.0% | 100% | 96.1% (`93.8/98.4`) | 55.5% (`10.9/100`) | 50.0% (`0/100`) | Huge gains on causal/K5/K50/data(`65.6%`), rejected solely for `abstention` drop (`93.8% -> 50.0%` at `7%` share). `full_attn_rope_5l`: `obs=93.0%`, `K5=9.4%`, `K50=0.0%`, `data=0.0%`, `causal=50.0%`, `temp=0.0%`, `bit=42.2%`, `xor=0.0%`, `end=0.0%`, `abstain=56.3%` |
| 2 | Byte/digit ontology + aligned `<temporal>` + `B=32, 2400 steps` | **keep (`ckpt/rc-02`)** | **93.0%** (`100/85.9`) | 6.3% (`0.0/12.5`) | 60.9% (`59.4/62.5`) | 3.1% (`1.6/4.7`) | 0.8% (`1.6/0.0`) | **100%** | **100%** (`100/100`) | **99.2%** (`98.4/100`) | **93.8%** (`93.8/93.8`) | Zero regressions; `data_inject_K10=98.4%` (`100/96.9`)! `full_attn_rope_5l`: `obs=100%`, `K5=12.5%`, `K50=0.0%`, `data=0.8%`, `abstain=31.3%`, `causal=100%`, `temp=0.0%`, `bit=53.9%`, `xor=1.6%`, `end=0.0%`. Traces prove arithmetic tables work (`0xeb->60160`, `0x23->8960`, `0x7b->8/8 bits`), bottleneck is `tie_embeddings=True` crushing raw input bytes + `temporal` `d0` only seeing `{1,2}`. |
