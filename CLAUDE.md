# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project: HIRPA

**HIerarchical Recursive Plastic Architecture** — a 0.5–0.8B non-transformer LM trained from scratch, char-level across 7 languages, with a brain-inspired memory array instead of attention. Full design in `architecture.md` (English primary) / `architecture.ko.md` (Korean). Design discussion archives live in `ideas/`.

Implementation currently sits at **Milestone 1** — memory array primitive, no brain features yet. Subsequent milestones layer PC → Hebbian → Neuromodulation → Sleep, then encoder/decoder, then the 4-phase training pipeline (Autoencoder → MLE → GAN → Self-play). See `architecture.md` §9.2. Milestones are deliverable-driven; there are no time estimates and the doc deliberately avoids week/month wording.

## Behavioral rules (load-bearing, read first)

**Architecture decisions are co-designed, not delivered.** This project is a learning exercise; the thinking is the point. Do **not** unilaterally pick, default to, or implement a concrete architectural choice (e.g. "let's use Mamba-2", creating `src/model/custom_arch.mojo` unprompted). When the user asks about architectures, explain mechanics and tradeoffs; let them drive the choice. Neutral infrastructure (data pipeline, test harness, build config) is fine to write without the gate.

**Mojo from day one, not later.** Core numerical code lives in Mojo/MAX starting at M1. Do not fall back to pure PyTorch "for now, we'll port later" — the user rejected that framing explicitly. If a specific Mojo feature is immature (autograd, a missing op), drop to Python interop only for that part, keeping the rest in Mojo.

**No task tracking.** This project is under `/Users/lee/Developer/personal/` and is explicitly off the Google Sheet work tracker. During `/commit` and similar flows, skip the task-tracking step silently — don't even ask.

**Evaluation benchmarks must be current and credible.** For <1B pretrain (no instruction tuning), use HellaSwag, ARC, PIQA, WinoGrande, SciQ, OpenBookQA, LAMBADA via EleutherAI `lm-evaluation-harness` or HuggingFace `lighteval`. Skip benches that are near-random at this scale (MMLU, GSM8K, BBH, MATH, GPQA) unless we've scaled up. Verify benchmark freshness against official sources — don't trust stale training knowledge.

## Stack

- Mojo toolchain and MAX come from the `modular` conda package (channel `https://conda.modular.com/max`).
- Environments are managed with **pixi** (not bare pip / venv).
- Python is a secondary runtime; currently no Python source exists in `src/`.

## Commands

Everything runs through `pixi`. Don't invoke `mojo` directly — it won't find MAX kernels without the pixi env.

```bash
# Run Mojo tests (all 4 tests in test_memory_array.mojo)
pixi run mojo run -I . tests/test_memory_array.mojo

# Run a single Mojo file
pixi run mojo run -I . path/to/file.mojo

# Env sanity
pixi run mojo --version
```

The `-I .` puts the repo root on the Mojo include path so `from src.model.memory_array import ...` resolves. Mojo requires `__init__.mojo` marker files for every package directory — **don't delete them**, imports break silently at the LSP level and loudly at the CLI (verified experimentally).

### IDE

`.vscode/settings.json` pins `mojo.lsp.includeDirs` to the workspace root so the LSP matches the CLI's `-I .`. After pulling or renaming packages, run `Mojo: Restart the Mojo LSP Server` from the command palette if "unable to locate module 'src'" appears.

## Architecture of `src/model/memory_array.mojo`

This file is the M1 deliverable and sets the pattern for the rest of the project. When writing M2+ kernels, match its shape.

**LayoutTensor-first.** `LayoutTensor` is the primary abstraction for all kernels. Raw `UnsafePointer` storage is **only** held inside `MemoryArrayState` / `MemoryArrayScratch`; every other function takes `LayoutTensor` values. Do not pass pointers around in new code.

**Two long-lived structs:**
- `MemoryArrayState` — learned parameters (W_in, W_out, w_gate, gate_bias, W_q, W_k, W_v, read_bias). Constructed once per model.
- `MemoryArrayScratch` — per-forward buffers sized to `(batch, N, d)`. Allocated once, reused across forward calls with matching batch.

Both follow the same pattern: flat `FloatStorage` heap allocations, with accessor methods that wrap them in `LayoutTensor` views (`_as_1d` / `_as_2d` / `_as_3d`). `__del__(deinit self)` frees storage. Accessor methods construct fresh views per call — that's cheap, so no need to aggressively cache views in hot loops.

**Math routes through MAX-native kernels.** Matmul is `linalg.matmul` (wrapped as `_matmul`). Activations (silu, sigmoid, softplus, softmax) are hand-written over `LayoutTensor` with `std.math`. No PyTorch, no PythonObject — keep the math layer pure Mojo.

**`forward()` orchestration** follows `architecture.md` §2.3–2.4:
1. `_cumulative_softplus` reparameterizes `gate_bias_raw` and `read_bias_raw` into monotone cumulative biases (hard-enforced slot-index monotonicity, not a regularizer).
2. `_build_mlp_input` concatenates previous-slot and current-slot state into `[B, N, 2d]`.
3. `_run_slot_mlps` iterates per-slot — each slot owns its own `W_in`/`W_out`/`w_gate` (fractal primitive at slot granularity).
4. `_compute_gate` + `_apply_gated_update` produce `new_slots` with length-compounded gate `g = 1 - (1 - g_raw)^(T_t / T_ref)`.
5. Q/K/V projection + `_softmax_rows` + weighted sum produce `u_0`.

**Brain features are intentionally absent in M1.** When adding PC / Hebbian / Neuromodulation / Sleep (M2), place them in a separate `src/model/brain_features.mojo` and have `forward()` call into it optionally. Keep M1's code path runnable with features off (ablation-ready, per architecture principle #2).

## Tests

`tests/test_memory_array.mojo` uses `std.testing.TestSuite`. Each test allocates `FloatStorage` directly (no tensor library), calls `forward()`, then frees. Tests cover: forward runs and produces finite outputs, `T_t=0` leaves slots unchanged, longer turns produce more drift, alternate `d`/`N`/`T_ref` configs work.

To add a test: write `def test_<name>() raises:` and register it in `main()` with `suite.test[test_<name>]()`.

## Core principles

In order, from the user's global rules:

1. **Readability is the highest priority** — code should be self-explanatory.
2. **Functional style** — prefer pure functions; avoid side effects and mutations.
3. **Efficiency** — no redundant operations, no work that gets thrown away.
4. **Simplicity** — minimum code that solves the actual problem (not a hypothetical future one).

## Code style

This project follows the user's global style rules (`~/.claude/CLAUDE.md`). The load-bearing bits for Mojo:

- **No abbreviations.** `response` not `res`; `cumulative` not `cum`; `dimension` only when not clashing with the math-convention `d`. Compound op names like `cumsum` are fine because they're recognized names.
- **Math convention wins for hyperparameters.** `d`, `N`, `B`, `T_ref` mirror `architecture.md`. Don't invent `dimension` / `slot_count` / `batch_size` when the doc already fixed the letter.
- **Initialism casing in camelCase** (when writing Python later): leading initialisms lowercase (`idToken`, `urlParams`), trailing UPPERCASE (`userID`, `callbackURL`).
- **No comments by default.** Rely on descriptive names. Only add a comment when it explains a non-obvious *why* (a hidden constraint, a workaround for a bug). Never explain *what* the code does — the identifiers do that.
- **Functions do one thing, ~10–20 lines.** Same level of abstraction within a function. Use guard clauses / early returns, not nested conditionals.
- **Functional preference, readability wins.** Pure functions by default; imperative loops are fine when they're clearer than a chain of transforms.
- **Leading `_` on free functions = module-internal.** Don't import them from tests.

Refactor corrections that have already happened in this repo:
- `alias` → `comptime` for type/value aliases (deprecation).
- `gate_bias_cum` → `gate_bias_cumulative` (abbreviation, and `cum` has unfortunate English reading).
- `_softmax_2d_inplace` → `_softmax_rows` (was not actually in-place and the dimension suffix was redundant).
- `_vector_dot_rows` → `_matvec` (it was a matrix-vector product, the name obscured that).
- `scratch.__init__(batch, slot_count, dimension)` → `(batch, N, d)` (consistency with `State`).

## Error handling

The user's global rule: **only raise for real errors** — external API failures, resource exhaustion, genuine invariant violations. Not for expected-absence cases.

- Don't wrap every call in try/catch — unexpected errors should bubble up so bugs surface. In Mojo that means: don't mark a `fn` as `raises` just to absorb errors; only propagate `raises` when a called kernel (e.g. `matmul`) can actually raise.
- Don't raise for "not found" or other normal control flow. Return `Optional[T]`, a sentinel, or an empty collection. Reserve raises for real failure conditions.
- Be specific in error messages when you do raise. `"Stripe API returned 402: insufficient funds"`, not `"Something went wrong"`.
- Validate at boundaries (user input, external APIs, file format); trust internal code once validated. Don't re-check invariants every layer down.

## Quality checklist (before declaring done)

- [ ] Readable without comments.
- [ ] Functions are small and focused; same level of abstraction within each.
- [ ] No abbreviations in identifiers (cumulative vs cum, etc.).
- [ ] No redundant operations — nothing computed twice, nothing allocated then discarded.
- [ ] No dead code or unused helpers.
- [ ] Edge cases handled (empty batch, `T_t=0`, unusual `d`/`N`, etc.).
- [ ] Matches surrounding Mojo patterns (LayoutTensor-first, State/Scratch structs, free kernels with `_` prefix).
- [ ] No `alias` — uses `comptime`.
- [ ] Tests pass: `pixi run mojo run -I . tests/test_memory_array.mojo`.

## Mojo-specific gotchas that already cost time

- `alias` is deprecated — use `comptime` for type/value aliases.
- `owned self` is old syntax — use `deinit self` in destructors.
- `UnsafePointer.alloc` as a static method doesn't exist — use the free function `alloc[Scalar[F32]](count)` from `std.memory`.
- LayoutTensor indexing returns `SIMD[F32, 1]`. Extract a scalar with `tensor[i, j][0]`, not `Float32(tensor[i, j])`.
- `log1p` has a GPU-path bug that crashes with `XPC_ERROR_CONNECTION_INTERRUPTED`. Use `log(1 + exp(x))` explicitly.
- On macOS 26.1+, if the Metal toolchain is missing: `xcodebuild -downloadComponent MetalToolchain`.

## Licensing

Dual MIT OR Apache-2.0. Both `LICENSE-MIT` and `LICENSE-APACHE` exist at the repo root.

## AGENTS.md

Per the user's global setup instruction, `AGENTS.md` is a symlink to this file. Any edit here is visible under both names; don't edit them independently.
