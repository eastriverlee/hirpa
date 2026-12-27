# 100M+ Scale-Up Options & Kaggle TPU v5e-8 Relay Design

All parameter counts and `bf16` KV footprints below were measured directly from `ZeroTrustDualDoorHIRPA` (`vocab_size=268`, `monotone_slot_decay=True`, `full_attention_interval=4`, `repeat_passes=2`, `mixer_loop_count=2`, `tie_embeddings=False`).

## 1. Exact Scale-Up Presets & `LastKV` Memory Impact

| Candidate | `d` | `ffn` | `L` (`NoPE-FA` doors) | `qh / kvh / hd` | Exact Params | `KV @ 128K` (`bf16`) | `LastKV @ 128K` | Reduction |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `28M_base` (current) | `512` | `1536` | `8` (`2`) | `16 / 1 / 32` | `28.02M` | `32.0 MB` | `16.0 MB` | `2×` |
| `125M_bal_16l` | `768` | `2304` | `16` (`4`) | `12 / 2 / 64` | **`124.66M`** | `256.0 MB` | `64.0 MB` | **`4×`** |
| `165M_wide_12l` | `1024` | `3072` | `12` (`3`) | `16 / 2 / 64` | `165.37M` | `192.0 MB` | `64.0 MB` | `3×` |
| `173M_deep_24l` | `768` | `2048` | `24` (`6`) | `12 / 2 / 64` | **`172.63M`** | `384.0 MB` | `64.0 MB` | **`6×`** |
| `237M_deep_24l` | `896` | `2432` | `24` (`6`) | `14 / 2 / 64` | `236.90M` | `384.0 MB` | `64.0 MB` | `6×` |
| `486M_target_24l` | `1280` | `3584` | `24` (`6`) | `10 / 2 / 128` | **`486.20M`** | `768.0 MB` | `128.0 MB` | **`6×`** |
| `648M_target_32l` | `1280` | `3584` | `32` (`8`) | `10 / 2 / 128` | **`648.03M`** | `1024.0 MB` | `128.0 MB` | **`8×`** |

### Tradeoffs for Co-Design Decision

- **`125M_bal_16l` (`d=768, L=16`):** fastest cheap validation of whether clean `ProofWriter` NB (`46–49%` ceiling at `28M`) breaks upward with `4.4×` more parameters. `bf16` weights `~0.25 GB`; `fp32` AdamW state fits trivially on a single `16 GB` TPU v5e chip with `dp=8`.
- **`173M_deep_24l` (`d=768, L=24`):** `48` effective layer passes (`96` mixer steps) and `6` `NoPE-FA` doors — the smallest tier where the [LastKV A/B comparison](../ideas/lastkv-100m-ablation.md) becomes meaningful (`384 MB → 64 MB`, `6×` KV savings).
- **`486M_target_24l` / `648M_target_32l`:** hits the `0.5–0.8B` target directly, best served by sharded `FSDP` / `GSPMD` across all `8 × 16 GB = 128 GB` HBM on `TPU v5e-8`. Should wait until `125M` or `173M` confirms real shortcut-free reasoning gains and the relay loop runs end-to-end.

## 2. Free Kaggle `TPU v5e-8` Relay Plan

- **Account:** `e9striver` (global `monkeys` key `KAGGLE_API_TOKEN`, verified via `AUTH_METHOD=ACCESS_TOKEN`). Current blocker: Kaggle new-account cooldown (`"Your account is too new to run notebooks"`). Re-probe with `scratch/kaggle_tpu_probe` after cooldown expires.
- **Session limits:** `~20 h/wk`, `9 h/session`, `8 × 16 GB = 128 GB` HBM (`bf16` native via `JAX`/`PJRT`/`StableHLO`).
- **Relay contract (`scripts/kaggle_tpu_relay/`):**
  - Save immutable checkpoint shards + `relay_manifest.json` (`run_id`, `preset`, `step`, `seed`, `sha256`, `last_metrics`) before the `8 h` safety cutoff.
  - Each relaunched session verifies `sha256`, reads `step`, and resumes training from `step + 1` until `target_steps`.
  - Keep `eval_ood`, `empty_shelf_eval_ood`, `proofwriter_nb_eval`, `when2call_eval`, and `/goal` frozen across all runs; never mix skewed `ProofWriter` splits back in.

## 3. Ready Infrastructure (`exp/mojo-13-migration`)

- Branch `exp/mojo-13-migration` (head `c6443a5`) migrated all `Mojo` code to `Mojo 1.3.0 / MAX 26.8.0` (`TileTensor`, RAII `FloatStorage`, `linalg.matmul`), added verified WY chunkwise `GatedDeltaNet`, and updated `pixi.lock` cleanly for `osx-arm64` + `linux-64`.
- Verified: `45/45` Mojo tests compile cleanly (`43/43` runnable pass; `2` require `/tmp/hirpa_*_fixture/`).
- Optional local GPU execution still requires `xcodebuild -downloadComponent MetalToolchain` once approved by the user.
