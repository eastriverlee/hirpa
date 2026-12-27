# Portable Mojo 1.3.0 & Free Kaggle Relay Blueprint

Verified on `osx-arm64` on 2026-12-27 using an isolated scratch pixi environment (`modular==26.8.0`, `Mojo 1.3.0 (421b1046)`) without disturbing the repository's `Mojo 0.26.2.0` lockfile.

## 1. Verified `Mojo 1.3.0` / `MAX 26.8.0` Findings

- **Package available on `conda.modular.com/max`:** `modular==26.8.0` (`mojo==1.3.0`, `max-serve==26.8.0`, `max-benchmark==26.8.0`).
- **Python interop ready:** `max.graph`, `max.driver` (incl. `Accelerator`, `DLPackArray`, `DeviceQueue`, `DeviceSpec`), and `max.experimental.torch` (requires `torch` in the same env).
- **Local Apple Silicon Metal compile check:** `max.gpu` compiled through to the Metal backend on the first try; executing on this Mac requires registering Apple's `MetalToolchain` (`Build Version: 27C47`, currently `Status: uninstalled`):
  ```bash
  xcodebuild -downloadComponent MetalToolchain
  ```
- **`GatedDeltaNet` WY chunkwise parity verified (`Mojo 1.3.0`, `T=50, D=16, ChunkSize=32`):**
  - `max_out_diff  = 1.7881393e-07`
  - `max_state_diff = 8.195639e-08`
  - Zero Triton, CUDA, or MLX dependencies.

## 2. Exact Breaking Changes (`Mojo 0.26.2` → `Mojo 1.3.0`)

Observed directly when compiling `src/tensor.mojo`, `tests/test_gated_deltanet.mojo`, and `probe_gpu.mojo` against `Mojo 1.3.0`:

| Old (`0.26.2`) | New (`1.3.0` / `MAX 26.8`) |
|---|---|
| `fn foo(...)` | `def foo(...)` (`fn` removed) |
| `from layout import LayoutTensor` | `from layout import TileTensor, row_major` |
| `from std.gpu ...` | `from max.gpu ...` (`max.gpu.host.DeviceContext`) |
| `ctx.enqueue_function[k, k](...)` | `ctx.enqueue_function[k](...)` |
| `ctx.name()` | `ctx.device().get_name()` |
| Parameter named `out` | Rename (e.g. `output`) — collides with `out` convention |
| Bare `UnsafePointer` in `src/tensor.mojo` | Import from new `std.memory` / `UnsafePointer` location |

Keep the repo pinned on `0.26.2` until a dedicated migration branch updates `src/tensor.mojo` and all `.mojo` suites together.

## 3. Single-Source Portability Plan

- **All GPUs (`NVIDIA CUDA` / `AMD ROCm` / `Apple Metal` / free `Kaggle T4 ×2`):**
  - Compile the Mojo `GatedDeltaNet` chunkwise kernel (forward + backward) once and plug it into `max.experimental.torch` (`CustomOpLibrary`) or `Nabla` (`nabla.call_custom_kernel`), removing Triton/MLX/CUDA lock-in.
- **Free `Kaggle TPU v5e-8` (`128GB`, `~20h/wk`, `9h/session`):**
  - `TPU` executes `StableHLO` via `libtpu`/`PJRT` (Mojo's internal MLIR `kgen` dialect is not exposed for direct `StableHLO` emission yet).
  - Practical path: thin `JAX` or `PyTorch/XLA` relay runner (or optional Mojo `comptime` `StableHLO` `.mlir` emitter once scale-up begins).
- **Kaggle `T4 ×2` (`~30GB`, `~30h/wk`, `12h/session`):**
  - Runs `fp16` / chunkwise fallback (no native `bf16` on `T4`). Good for overnight `28M` seed replications at `$0`.

## 4. User Setup Required for Free Kaggle Relay

1. Create/sign in at `kaggle.com`.
2. Complete **Phone verification** + **Identity verification (Persona)** under `Settings` (unlocks `TPU v5e-8` and `T4 ×2`).
3. Download API token (`Settings → API → Create New Token`) to `~/.kaggle/kaggle.json` (`chmod 600 ~/.kaggle/kaggle.json`).

Once ready, wire `kernel-metadata.json`, CLI push script, checkpoint dataset/HF sync, and alternating GitHub Actions relay jobs.
