# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project: HIRPA

**HIerarchical Recursive Plastic Architecture** — a 0.5–0.8B non-transformer LM trained from scratch, char-level across 7 languages, with a brain-inspired memory array instead of attention. Full design in `architecture.md` (English primary) / `architecture.ko.md` (Korean). Design discussion archives live in `ideas/`.

Implementation currently sits at **Milestone 3d** — full Layer 1 + Layer 3 end-to-end skeleton:
- M1/M2: memory array + 4 brain features (Hebbian, PC, Neuromod, Sleep) via `HIRPA[P, G, R, U]`.
- M3a: `Signal` trait + text/image signal plugins + `EncoderRegistry`.
- M3b: mean-pool sequence encoder (§2.2 fallback; fractal inner recursion deferred).
- M3c: halt head + tied-embedding text decoder.
- M3d: `react(signal) -> Reaction` recursive-CoT loop per §2.7 — emits `Thought` segments while iterating, switches to `Speech` on halt or max-iterations.

Next: M4 data pipeline (tokenizer + synthetic data generators). See `architecture.md` §9.2. Milestones are deliverable-driven; there are no time estimates and the doc deliberately avoids week/month wording.

## Behavioral rules (load-bearing, read first)

**Architecture decisions are co-designed, not delivered.** This project is a learning exercise; the thinking is the point. Do **not** unilaterally pick, default to, or implement a concrete architectural choice (e.g. "let's use Mamba-2", creating `src/model/custom_arch.mojo` unprompted). When the user asks about architectures, explain mechanics and tradeoffs; let them drive the choice. Neutral infrastructure (data pipeline, test harness, build config) is fine to write without the gate.

**Mojo from day one, not later.** Core numerical code lives in Mojo/MAX starting at M1. Do not fall back to pure PyTorch "for now, we'll port later" — the user rejected that framing explicitly. If a specific Mojo feature is immature (autograd, a missing op), drop to Python interop only for that part, keeping the rest in Mojo.

**No task tracking.** This project is under `/Users/lee/Developer/personal/` and is explicitly off the Google Sheet work tracker. During `/commit` and similar flows, skip the task-tracking step silently — don't even ask.

**Evaluation benchmarks must be current and credible.** For <1B pretrain (no instruction tuning), use HellaSwag, ARC, PIQA, WinoGrande, SciQ, OpenBookQA, LAMBADA via EleutherAI `lm-evaluation-harness` or HuggingFace `lighteval`. Skip benches that are near-random at this scale (MMLU, GSM8K, BBH, MATH, GPQA) unless we've scaled up. Verify benchmark freshness against official sources — don't trust stale training knowledge.

## Stack

- Mojo toolchain and MAX come from the `modular` conda package (channel `https://conda.modular.com/max`).
- Environments are managed with **pixi** (not bare pip / venv).
- Python is a secondary runtime; currently no Python source exists in `src/`.
- Modal GPU jobs for this repo must always use the **`eastriver0720`** profile (`MODAL_PROFILE=eastriver0720 modal run ...`).

## Commands

Everything runs through `pixi`. Don't invoke `mojo` directly — it won't find MAX kernels without the pixi env.

```bash
# Run Mojo tests
pixi run mojo run -I . tests/test_memory_array.mojo        # base HIRPA[] — 4 tests
pixi run mojo run -I . tests/test_hebbian.mojo             # Hebbian variant — 4 tests
pixi run mojo run -I . tests/test_predictive.mojo          # PC variant — 3 tests
pixi run mojo run -I . tests/test_neuromodulation.mojo     # Neuromod variant — 4 tests
pixi run mojo run -I . tests/test_sleep.mojo               # Sleep consolidation — 4 tests
pixi run mojo run -I . tests/test_text_signal.mojo         # TextSignal / TextEncoder — 5 tests
pixi run mojo run -I . tests/test_encoder_decoder.mojo     # mean-pool encoder — 3 tests
pixi run mojo run -I . tests/test_halt_and_decoder.mojo    # halt head + decoder — 5 tests
pixi run mojo run -I . tests/test_react.mojo               # recursive-CoT react() — 5 tests

# Run a single Mojo file
pixi run mojo run -I . path/to/file.mojo

# Env sanity
pixi run mojo --version
```

The `-I .` puts the repo root on the Mojo include path so `from src.model.memory_array import ...` resolves. Mojo requires `__init__.mojo` marker files for every package directory — **don't delete them**, imports break silently at the LSP level and loudly at the CLI (verified experimentally).

### IDE

`.vscode/settings.json` pins `mojo.lsp.includeDirs` to the workspace root so the LSP matches the CLI's `-I .`. After pulling or renaming packages, run `Mojo: Restart the Mojo LSP Server` from the command palette if "unable to locate module 'src'" appears.

## Architecture: Layer 1 source layout

```
src/
  tensor.mojo                     # shared types + generic kernels (project-agnostic)
  model/
    contracts.mojo                # traits: PathStrategy, ReadStrategy, PlasticityUpdate
    memory_array.mojo             # MemoryArrayBase, MemoryArrayScratch, DefaultPath, DefaultGate, DefaultRead, NoOpPlasticity, HIRPA[P,G,R,U]
    brain/
      hebbian.mojo                # HebbianRead (ReadStrategy) + HebbianPlasticity (PlasticityUpdate)
      predictive.mojo             # PredictivePath (PathStrategy) with per-slot W_pred_i
      neuromodulation.mojo        # NeuromodGate (GateModulator) with f_mod MLP
      sleep.mojo                  # distill / decay / reset primitives (no forward hook)
```

**LayoutTensor-first.** `LayoutTensor` is the primary abstraction for all kernels. Raw `UnsafePointer` storage is **only** held inside `MemoryArrayBase`, `MemoryArrayScratch`, and feature strategies (e.g. `HebbianPlasticity._eta_raw_storage`). Every kernel takes `LayoutTensor` values. Do not pass pointers around in new code.

**Trait-composed forward.** `HIRPA[P: PathStrategy = DefaultPath, G: GateModulator = DefaultGate, R: ReadStrategy = DefaultRead, U: PlasticityUpdate = NoOpPlasticity]` owns `base: MemoryArrayBase`, `scratch: MemoryArrayScratch`, `path: P`, `gate: G`, `read: R`, `plasticity: U`. A single `forward(v_0, slots, new_slots, hebbian_in, hebbian_out, u_0, turn_length)` runs the fixed phase sequence and dispatches the **path** (MLP-input construction), **gate modulation** (`m^t` scalar that scales raw gate and Hebbian writes), **read** (u_0 from attention), and **plasticity update** (post-turn fast-weight write) hooks to the strategies. When using defaults, callers pass a dummy `Float4D` view (`_as_4d(single_float_storage, 1,1,1,1)`) for the hebbian tensors — `DefaultRead` and `NoOpPlasticity` ignore them.

**Constructing a model:**

```mojo
# Base model (no brain features)
var model = HIRPA(
    d, N, T_ref, init_scale, batch,
    DefaultPath(), DefaultGate(), DefaultRead(), NoOpPlasticity(),
)

# M2a Hebbian
var model = HIRPA[R=HebbianRead, U=HebbianPlasticity](
    d, N, T_ref, init_scale, batch,
    DefaultPath(), DefaultGate(), HebbianRead(), HebbianPlasticity(N),
)

# M2b PC
var model = HIRPA[P=PredictivePath](
    d, N, T_ref, init_scale, batch,
    PredictivePath(batch, N, d, init_scale), DefaultGate(), DefaultRead(), NoOpPlasticity(),
)

# M2c Neuromod (on top of PC so errors are available)
var model = HIRPA[P=PredictivePath, G=NeuromodGate](
    d, N, T_ref, init_scale, batch,
    PredictivePath(batch, N, d, init_scale),
    NeuromodGate(batch, N, d, init_scale),
    DefaultRead(), NoOpPlasticity(),
)

# M2a + M2b + M2c (full brain-feature stack)
var model = HIRPA[P=PredictivePath, G=NeuromodGate, R=HebbianRead, U=HebbianPlasticity](
    d, N, T_ref, init_scale, batch,
    PredictivePath(batch, N, d, init_scale),
    NeuromodGate(batch, N, d, init_scale),
    HebbianRead(), HebbianPlasticity(N),
)
```

**Math routes through MAX-native kernels.** Matmul is `linalg.matmul` (wrapped as `_matmul` in `src/tensor.mojo`). Activations (silu, sigmoid, softplus, softmax) are hand-written over `LayoutTensor` with `std.math`. No PyTorch, no PythonObject — keep the math layer pure Mojo.

**`forward()` phase sequence** follows `architecture.md` §2.3–2.4:
1. `_cumulative_softplus` reparameterizes `gate_bias_raw` and `read_bias_raw` into monotone cumulative biases (hard-enforced slot-index monotonicity, not a regularizer).
2. **Path hook** — `path.build_mlp_input(...)` dispatches to `DefaultPath` (`concat(v_prev, v_i)`) or `PredictivePath` (`concat(error_{i-1}, v_i)` where `error_{i-1} = v_{i-1} - v_i @ W_pred_i`). Errors are also written to the shared `scratch.errors()` buffer so future Neuromodulation can read them.
3. `_run_slot_mlps` iterates per-slot — each slot owns its own `W_in`/`W_out`/`w_gate` (fractal primitive at slot granularity).
4. **Gate modulation hook** — `gate.compute(...)` dispatches to `DefaultGate` (m=1) or `NeuromodGate` (`m^t = σ(f_mod(||errors||, ||v_0||))`, a 2-layer MLP on per-slot error norms and external-input norm).
5. `_compute_gate` + `_apply_gated_update` produce `new_slots` with modulated, length-compounded gate `g = 1 - (1 - σ(s - b)·m^t)^(T_t / T_ref)`.
6. `_compute_attention` (Q·K + softmax) produces attention weights.
7. **Read hook** — `read.read(...)` dispatches to `DefaultRead` (`W_v · v`) or `HebbianRead` (`(W_v + H) · v`).
8. **Plasticity hook** — `plasticity.update(...)` dispatches to `NoOpPlasticity` (empty) or `HebbianPlasticity` (rank-1 outer product on H, scaled by `m^t`).

**Adding a new brain feature (pattern for M2b/c/d):**
1. Create a new file under `src/model/brain/`, e.g. `predictive.mojo`.
2. Define a strategy struct implementing the relevant trait. Heap storage lives inside the strategy struct (own `__init__`, `__del__`, `__copyinit__`).
3. If the feature needs a new phase hook (PC touches MLP-input construction), add the trait to `contracts.mojo` and a new type parameter to `HIRPA`. Provide a default implementation in `memory_array.mojo`.

Keep the default path runnable (ablation-ready, per architecture principle #2). `HIRPA[]()` must always produce the base-model behavior with zero feature contribution.

## Tests

Three test files, each with its own `TestSuite`:

- `tests/test_memory_array.mojo` — exercises `HIRPA[]` (defaults). 4 tests: forward runs, `T_t=0` leaves slots unchanged, longer turns produce more drift, alternate `d`/`N`/`T_ref` configs work.
- `tests/test_hebbian.mojo` — exercises `HIRPA[R=HebbianRead, U=HebbianPlasticity]`. 4 tests: forward runs, H=0 matches base read numerically (proves Hebbian read is a superset of Default), H≠0 diverges, Hebbian update from H=0 produces nonzero H_out.
- `tests/test_predictive.mojo` — exercises `HIRPA[P=PredictivePath]` and the PC+Hebbian composition. 3 tests: forward runs, PC diverges from Default (u_0 differs by > 1e-3), PC+Hebbian composition runs finite.
- `tests/test_neuromodulation.mojo` — exercises `HIRPA[P=PredictivePath, G=NeuromodGate, ...]`. 4 tests: forward runs, NeuromodGate diverges from DefaultGate, modulation stays in [0, 1], full 4-way composition (PC + Neuromod + Hebbian) runs finite.
- `tests/test_sleep.mojo` — exercises `HIRPA.sleep_step` and its three underlying primitives. 4 tests: `decay_hebbian` gives exact `(1-β)·H` everywhere, `reset_shallow_slots` zeros the first k slot rows and leaves deep ones untouched, `distill_hebbian_into_slow` shifts `W_v` to exactly `mean(H)` when α=1 and `W_v` started at 0, and the composed `sleep_step` runs end-to-end on a Hebbian-enabled HIRPA.

Each test allocates `FloatStorage` directly (no tensor library), instantiates a `HIRPA[]` variant, calls `.forward(...)`, then frees. Re-seed `random.seed()` before each `HIRPA` construction when you want two variants to share identical base parameters (see the `H=0` equivalence test).

To add a test: write `def test_<name>() raises:` and register it in `main()` with `suite.test[test_<name>]()`.

## Core principles

In order, from the user's global rules:

1. **Readability is the highest priority** — code should be self-explanatory.
2. **Functional style** — prefer pure functions; avoid side effects and mutations.
3. **Efficiency** — no redundant operations, no work that gets thrown away.
4. **Simplicity** — minimum code that solves the actual problem (not a hypothetical future one).

## Code style

This project follows the user's global style rules (`~/.claude/CLAUDE.md`). The load-bearing bits for Mojo:

- **No abbreviations by default.** `response` not `res`; `cumulative` not `cum`; `byte_count` not `num_bytes`; `token_count` not `num_tokens`. Reach for the full word unless a specific exception applies.
- **Exception: recognized math / programming conventions stay abbreviated.**
  - Math: `max`, `min`, `sum`, `exp`, `log`, `abs`, `sqrt`, `cumsum`, `softmax`. These are widely understood standalone words in math and ML.
  - Hyperparameter math symbols from `architecture.md`: `d` (slot dim), `N` (slot count), `B` / `B_max` (batch / max pondering), `T_ref`, `W_q` / `W_k` / `W_v`, `η` / `eta`, `α` / `alpha`, `β` / `beta`. Don't rename these to `dimension` / `slot_count` / `batch_size`.
  - Established Python/ML idioms: `init_scale`, `__init__`, `len`.
- **`num_` is always wrong.** Use `_count` suffix. `num_bytes` → `byte_count`, `num_tokens` → `token_count`.
- **Audit at write time, not after.** Whenever you add a variable, pause and check: is this an abbreviation? If yes, is it in the exception list above? If no, spell it out before moving on. Don't rely on a later `/refactor` pass to catch it.
- **Initialism casing in camelCase** (when writing Python later): leading initialisms lowercase (`idToken`, `urlParams`), trailing UPPERCASE (`userID`, `callbackURL`).
- **No comments by default.** Rely on descriptive names. Only add a comment when it explains a non-obvious *why* (a hidden constraint, a workaround for a bug). Never explain *what* the code does — the identifiers do that.
- **Functions do one thing, ~10–20 lines.** Same level of abstraction within a function. Use guard clauses / early returns, not nested conditionals.
- **Functional preference, readability wins.** Pure functions by default; imperative loops are fine when they're clearer than a chain of transforms.
- **Leading `_` on free functions = module-internal.** Don't import them from tests.

Refactor corrections that have already happened in this repo (consult before choosing a name — if you're about to write one of these, use the right-hand form instead):
- `alias` → `comptime` for type/value aliases (deprecation).
- `gate_bias_cum` → `gate_bias_cumulative` (abbreviation, and `cum` has unfortunate English reading).
- `_softmax_2d_inplace` → `_softmax_rows` (was not actually in-place and the dimension suffix was redundant).
- `_vector_dot_rows` → `_matvec` (it was a matrix-vector product, the name obscured that).
- `scratch.__init__(batch, slot_count, dimension)` → `(batch, N, d)` (consistency with `State`).
- `MemoryArrayState` + `forward`/`forward_with_hebbian` → `MemoryArrayBase` + `HIRPA[P, G, R, U]` with trait-dispatched `forward` (single entry point via strategy traits).
- `num_tokens` → `token_count`, `num_bytes` → `byte_count`. `num_` prefix is never the right answer — use `_count` suffix.
- `lhs` / `rhs` → `left` / `right` in matmul wrappers.
- `PCPath` → `PredictivePath` (abbreviation).
- `<sp:N>` / `<thk:N>` / `<act:N>` / `<narr>` special-token names → spelled out `<speech:N>` / `<thought:N>` / `<action:N>` / `<narration>`.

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
- [ ] Matches surrounding Mojo patterns (LayoutTensor-first, Base/Scratch structs, free kernels with `_` prefix, trait-dispatched strategies for pluggable hooks).
- [ ] No `alias` — uses `comptime`.
- [ ] Tests pass: both `test_memory_array.mojo` and `test_hebbian.mojo`.

## Mojo-specific gotchas that already cost time

- `alias` is deprecated — use `comptime` for type/value aliases.
- `owned self` is old syntax — use `deinit self` in destructors. `owned` on args is likewise replaced: for generic-typed args use `var path: Self.P`; for `Self` args use `deinit take: Self`.
- `UnsafePointer.alloc` as a static method doesn't exist — use the free function `alloc[Scalar[F32]](count)` from `std.memory`.
- LayoutTensor indexing returns `SIMD[F32, 1]`. Extract a scalar with `tensor[i, j][0]`, not `Float32(tensor[i, j])`.
- `log1p` has a GPU-path bug that crashes with `XPC_ERROR_CONNECTION_INTERRUPTED`. Use `log(1 + exp(x))` explicitly.
- On macOS 26.1+, if the Metal toolchain is missing: `xcodebuild -downloadComponent MetalToolchain`.
- Traits held as generic fields must conform to `Movable, ImplicitlyDestructible` (and `Copyable` only if the impl can deep-copy). Bare `trait Foo: ...` fails with "self abandoned without being explicitly destroyed" when the impl is embedded.
- Inside a generic struct, reference the struct's type parameters as `Self.P`, not bare `P`. Compiler rejects unqualified access.
- `@fieldwise_init` auto-generates `__init__` from fields. Cleaner than hand-written for simple structs; conflicts with a hand-written `__init__` with the same signature.
- `__copyinit__` source argument **must** be named `copy` — compiler rejects other names (e.g. `other`).
- `__moveinit__(out self, deinit take: Self)` is the same signature as `__init__(out self, deinit take: Self)`. Define only one.
- Default generic parameters work: `struct S[T: Trait = Default]`, callable as `S[]()` or with keyword override `S[R=Hebbian](...)`.

## Licensing

Dual MIT OR Apache-2.0. Both `LICENSE-MIT` and `LICENSE-APACHE` exist at the repo root.

## AGENTS.md

Per the user's global setup instruction, `AGENTS.md` is a symlink to this file. Any edit here is visible under both names; don't edit them independently.
