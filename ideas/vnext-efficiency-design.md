# HIRPA vNext: Training Efficiency Design

Co-design synthesis between Antigravity and Claude Code Opus (`claude-opus-5-6` / `5-5`), grounded directly in `zero_trust.py`, `layers.py`, `sn_hirpa.py`, `run_strategy_b_fluency.py`, and `scripts/kaggle_tpu_relay/jax_hirpa.py`.

## 1. Root-Cause Diagnosis

On one RTX 3090, Strategy B v1 (`126.4M` raw-byte `ZeroTrustDualDoorHIRPA`, `repeat_passes=2`, `mixer_loop_count=2`, `head_dim=32`, `L=1024`) ran at `6,305 bytes/s` (`~18%` MFU, `~2.0 GFLOP/byte`), while Rootstock-1B (`0.9B` BPE Transformer) ran at `~19 KB/s` (`~37%` MFU, `~1.35 GFLOP/byte`).

Three multiplicative gaps explain that `10.7x` per-parameter FLOP/byte asymmetry:

| Source | Root Cause in Codebase | Honest Multiplier |
| --- | --- | --- |
| Byte-to-trunk ratio | `BytePatchEncoder` computes unused `boundary_weight` (`frontend.py:425-426`); every raw byte traverses all 16 layers | `2.5x-3.5x` net after edge encoder/decoder |
| Legacy double looping | `mixer_loop_count=2` stacked on `repeat_passes=2` runs 64 mixers and 32 FFNs per token (`zero_trust.py:266`) | `1.32x` (`mixer_loop=1`) to `2.3x` (with pass curriculum) |
| Kernel and hardware utilization | `head_dim=32` underfills tensor cores and TPU `128x128` MXU; `float T x T` mask and 24x `repeat_interleave` block Flash SDPA (`layers.py:769-791`); no `torch.compile`; per-step `.item()` sync; `jax_hirpa.py` promotes `bf16` weights to `fp32` and serializes `solve_triangular` inside `lax.scan` | `1.5x-2.6x` on 3090; `12x-25x` per hour on free Kaggle `TPU v5e-8` |
| Optimizer and schedule | AdamW + cosine without split 2D matrix orthogonalization | `1.15x-1.67x` teacher-free (`Muon` on 2D matrices + `8-bit AdamW` on 1D/gates + WSD + `EMA 0.999`) |

## 2. Rejected Shortcuts

1. BPE teacher next-byte knowledge distillation: breaks HIRPA's Botchen idiolect philosophy, risks distilling teacher sycophancy into weights, and requires `~24 GB` of top-8 soft labels per `1 GB` of text.
2. Edge-decoder multi-byte prediction (MBP/MTP): a patched trunk already receives gradients from all `P` bytes inside patch `p`, leaving extra lookahead heads near `1.0x` on bpb below `1B`.
3. Model-internal dynamic surprisal boundaries (`sn_hirpa.py`): induces patcher drift during training, splits 3-byte Hangul syllables mid-codepoint (`0x80-0xBF`), and forces an irreconcilable static-padding waste vs XLA/compile incompatibility trade-off.

## 3. Clean Separation of Concerns (`HIRPA vNext`)

Three signals each govern a single orthogonal axis:

1. Boundary equals deterministic causal grammar (zero drift, precomputed on CPU):
   `cut_t = cp_end(t) and (role(x_t) or spacelike(x_t) or is_digit(x_t) or next_is_digit(t) or len_p >= 6)`
   - Continuation bytes (`0x80..0xBF`) never open a split, keeping Hangul syllables (`3B`) and 4-byte emoji intact.
   - Role tokens (`>= 256`) close any open patch and occupy their own single-token patch so `kind(p)` stays pure.
   - ASCII digits (`0-9`) isolate as 1-byte patches so arithmetic carries and IDs receive full trunk depth.
   - Maximum patch length caps at `9B` for unspaced binary or high-entropy spans.
2. Depth and sleep replay priority equal predictive-coding surprisal `s_t` from the lightweight edge encoder's next-byte head (never touching boundaries or trust gates).
3. Trust equals unshared per-kind role parameters (`write_gate_logits`, `NoPE-FA` key-level `alpha * log_sigmoid(trust_logits)`, initialized at `-3.5`). The edge encoder resets `alpha_t = 0` and masks conv inputs across role and `<EOS>` boundaries so untrusted `<data>` or `<speech:1..15>` bytes cannot leak through local state.

```text
raw UTF-8 bytes (0..255 + <speech:0..15>)
  -> Edge Encoder (2x GDN, d_e ~= d/2, role/EOS alpha=0 reset) -> PC head -> s_t (exit gate + sleep)
       | deterministic patch map pi (~4.2-4.8 B/patch)      CliffordVisualStem tokens (kind=8)
       v                                                    v
     --------------------- unified patch sequence ---------------------
       v
  Trunk: 3:1 GDN:NoPE-FA, head_dim=128, mixer_loop=1
         Ouro pass curriculum: bulk {1:0.85, 2:0.15} -> reasoning {1..4}
         Zero-Trust: per-kind write_gate + key-level log-trust bias
       v
  Edge Decoder (2x GDN): h_i = e_i + U * trunk(p-1) -> 282-way raw-byte logits
```

`LivingHIRPA` O(1) streaming stays intact: the edge encoder is local, trunk GDN keeps fixed-size matrix states, and the 656-entry 3-lane KV cache spans 656 patches (`~3 KB` text) at unchanged memory cost.

## 4. Efficiency Ledger (Teacher-Free, Baseline = 3090 `6,305 B/s`)

| Track | Scope | 3090 Hourly | TPU v5e-8 Hourly | Weekly (3090 168h + TPU 20h) |
| --- | --- | ---: | ---: | ---: |
| Track 1 | Existing `126M` weights: `torch.compile`, FlexAttention `score_mod`, memmap, `mixer_loop=1` heal, 6 JAX TPU bug fixes | `2.0x-2.6x` (`12-16 KB/s`) | `12x-25x` (`79-158 KB/s`) | `3.0x-4.5x` |
| Track 2 (`vNext`) | Deterministic Patched Trunk + `head_dim=128` + Pass curriculum + `Muon/WSD/EMA` + `TPU v5e-8` | `5.9x / 15x / 33x` | `79x / 305x / 723x` | `15x / 51x / 119x` |

Chinchilla-optimal `0.5B` milestone (`40 GB` raw bytes): drops from `~259` days on one 3090 down to `13.7` days (`19x`, conservative), `3.9` days (`65x`, median), or `1.75` days (`150x`, optimistic) combining 3090 and free TPU v5e-8.

## 5. Falsification Gate Sequence (E0-E5)

| Gate | Experiment | Pass Criterion |
| --- | --- | --- |
| E0 | `torch.profiler` 1-step Strategy B breakdown | Confirm MFU `~18%` and kernel hotspots |
| E1 | Existing `126M` checkpoint switched to `mixer_loop=1` + `20-40 MB` heal | Held-out `delta bpb <= 0.02` and `K=50` fortress unchanged |
| E2 | Track 1 PyTorch system stack (`FlexAttention score_mod`, `compile`, memmap) | `max |delta logit| < 1e-3` and `>= 1.3x` throughput |
| E3 | Iso-FLOP `30-40M` 3-arm test (`byte ZeroTrust` vs `deterministic vNext` vs `fixed-threshold surprisal`) | Deterministic `vNext` hits byte baseline bpb in `<= 1/3` wall time while matching `K=50` fortress, 64-char hex copy, and Hangul integrity |
| E4 | `Muon (2D)` + `AdamW (1D/gates)` vs `AdamW` on `vNext` arm | `>= 1.15x` fewer bytes to target bpb |
| E5 | Fixed `jax_hirpa.py` on 1 free Kaggle `TPU v5e-8` session (`head_dim=32` vs `128`) | `>= 15%` MFU at `head_dim=128` with zero Zero-Trust regressions |

## 6. Future Multimodal Input-Output Extension (Post-0.5B)

Because `vNext` already feeds text patches and `CliffordVisualStem` patches into one trunk sequence, native image output extends the same causal core without a separate external VAE or DiT backbone:

1. Abstraction Fusion skip (`arXiv:2611.31237`): fuse shallow spatial detail from `CliffordVisualStem.down_stage2..4` with deep `CliffordBlock2D` semantic features so one patch space supports both perception and pixel reconstruction.
2. Causal next-patch flow head (VGT / MAR pattern): emit continuous next visual patches autoregressively from trunk states through a small MLP flow-matching head and a symmetric 4-stage `CliffordVisualDecoder`, keeping `GatedDeltaNet` unidirectional and O(1) streaming intact.
3. Zero-Trust channel isolation: incoming observed images remain tagged `<obs>` (`kind=8`), whereas self-generated images belong to HIRPA's output channel (`kind=7`), preventing self-imagined pixels from overwriting grounded observations.

