# Mojo Port Plan — Phase 1 Inference Parity

This document tracks what has to change in the Mojo side to match the
Phase 1 PyTorch architecture (pre-norm RMSNorm + FractalHIRPA). The
goal is inference-only parity; autograd stays on the PyTorch side per
§8 of `architecture.md`.

## Status snapshot

| Component | PyTorch (Phase 1) | Mojo | Parity |
|---|---|---|---|
| RMSNorm primitive | `_rmsnorm` in `model.py` | `_rmsnorm_rows`, `_rmsnorm_slot_rows` in `tensor.mojo` | ✅ primitive done |
| `ln_input` param | `BaseHIRPA.ln_input` | not in `memory_array.mojo` | ❌ |
| `ln_slot` param | `BaseHIRPA.ln_slot` | not in `memory_array.mojo` | ❌ |
| `ln_output` param | `BaseHIRPA.ln_output` | not in `memory_array.mojo` | ❌ |
| Forward applies 4× `_rmsnorm` | `model.py::forward` | not in `memory_array.mojo` | ❌ |
| Fractal outer/inner loop | `FractalHIRPA.forward_chunk` | not in `hirpa.mojo` | ❌ |
| ChunkDecoder (K-char parallel) | `chunk_decoder.py` | not in `encoder_decoder.mojo` | ❌ (not used on fractal path; Phase 1 v2 uses inner HIRPA instead) |
| Weight-safetensors loader picks up new params | `load_fractal_checkpoint` | `weight_loader.mojo` needs new keys | ❌ |
| `tests/test_forward_equivalence.mojo` | N/A | currently asserts old spec | ❌ drifted, needs update |

The Mojo port is mechanical translation; the blockers are (a)
enumerating the right call sites and (b) extending the weight loader
and equivalence test fixture.

## 1. Param additions in `MemoryArrayBase`

Add three learnable scale tensors of shape `[d]`, initialized to ones:

```mojo
struct MemoryArrayBase:
    # ... existing fields ...
    var _ln_input_scale: FloatStorage
    var _ln_slot_scale: FloatStorage
    var _ln_output_scale: FloatStorage

    fn ln_input_scale(self) -> Float1D:
        return _as_1d(self._ln_input_scale, self.d)
    fn ln_slot_scale(self) -> Float1D:
        return _as_1d(self._ln_slot_scale, self.d)
    fn ln_output_scale(self) -> Float1D:
        return _as_1d(self._ln_output_scale, self.d)
```

Init: `_allocate_filled(d, 1.0)`. Freed in `__del__` alongside existing
storages.

## 2. Forward rewire in `HIRPA.forward`

Before path dispatch, normalize `v_0` and `slots` into scratch buffers:

```mojo
_rmsnorm_rows(
    self.scratch.v_0_normed(), v_0,
    self.base.ln_input_scale(), batch, d,
)
_rmsnorm_slot_rows(
    self.scratch.slots_normed(), slots,
    self.base.ln_slot_scale(), batch, N, d,
)
```

Then feed `self.scratch.v_0_normed()` / `self.scratch.slots_normed()`
into `path.build_mlp_input`, the gate computation, and the attention
Q/K/V projections — replacing every `v_0` / `slots` input to those
kernels. Storage (`new_slots`, `hebbian`) stays raw per §2.3 design.

Before writing `u_0`, normalize:

```mojo
_rmsnorm_rows(
    u_0_normed_scratch, u_0_raw,
    self.base.ln_output_scale(), batch, d,
)
copy u_0_normed_scratch → u_0  # output argument
```

Two new scratch slots required: `v_0_normed [batch, d]` and
`slots_normed [batch, N, d]`. Add to `MemoryArrayScratch` alongside
existing buffers.

## 3. Weight loader extension

`src/model/weight_loader.mojo::apply_trained_weights_to_base` currently
maps the eight core matrices from a safetensors directory. Add:

```
ln_input_scale   ← model.ln_input
ln_slot_scale    ← model.ln_slot
ln_output_scale  ← model.ln_output
```

Keys follow the `model.<name>` convention used by
`_prefixed_state_dict`. Tensor shape: `[d]`, written by PyTorch as
`(d,)`.

## 4. FractalHIRPA in Mojo

For the pre-fractal Phase 1 path (M3b mean-pool encoder), only the
single-`HIRPA` forward above is needed.

For full Phase 1.5 fractal inference:

- New file: `src/model/fractal.mojo` wraps two `HIRPA` instances
  (`outer`, `inner`) plus a shared embedding table.
- `forward_chunk(input_chunk, slots_outer)`:
  1. `v_0_outer = mean_pool(embedding[input_chunk])`  — `[batch, d]`.
  2. `new_slots_outer, u_0_outer, _p_halt = outer.forward(v_0_outer, slots_outer, …)`.
  3. Allocate inner slots `[batch, N, d]` = zeros.
  4. For `k in 0..chunk_size-1`:
     - `v_0_inner = u_0_outer if k == 0 else embedding[predicted_token_{k-1}]`.
     - `inner_slots, u_0_inner, _p_halt = inner.forward(v_0_inner, inner_slots, …)`.
     - `logits_k = u_0_inner @ embedding.T` — argmax or sampled token.
  5. Return `new_slots_outer, predicted_tokens[0..chunk_size]`.
- CLI: `scripts/infer_fractal_mojo.mojo` mirrors
  `scripts/infer_fractal.py` but without Python dependency.

`src/torch_hirpa/fractal.py` is ~90 lines; the Mojo version should be
~150 lines with explicit allocation boilerplate.

## 5. Test fixture sync

`scripts/fixture_forward_equivalence.py` writes a single-turn
PyTorch forward of `BaseHIRPA` into `/tmp/hirpa_forward_fixture/`.
After the RMSNorm additions, the fixture's expected `u_0` will
change. Regenerate once both sides are updated:

```bash
pixi run -e train python scripts/fixture_forward_equivalence.py
pixi run mojo run -I . tests/test_forward_equivalence.mojo
```

If `|u_0_mojo - u_0_pytorch|∞ < 2e-2`, parity confirmed.

## 6. Rough effort estimate

- RMSNorm primitive (tensor.mojo): **done** (this commit).
- MemoryArrayBase param additions: 1 hour.
- Scratch-buffer allocation: 30 minutes.
- Forward rewire in `hirpa.mojo`: 1 hour.
- Weight loader keys: 20 minutes.
- Fixture regeneration + equivalence test debugging: 1–2 hours.
- Fractal wrapper (optional, for chunk-decode inference): 2–3 hours.

Total for non-fractal parity: **~4 hours focused**.
Total incl. fractal wrapper: **~7 hours focused**.

## 7. Not in scope

- Autograd on Mojo side. Still PyTorch-only per §8 policy.
- The `candidate_norm_scale` / `slot_clip_scale` params from the
  earlier abandoned experiments — those were removed from the
  PyTorch model before Phase 1 stabilized; Mojo never had them.
- ChunkDecoder (`src/torch_hirpa/chunk_decoder.py`). The fractal
  path does not use it; `chunk_decoder` only matters if the
  parallel-K-chars branch (Phase 1.5 chunked, ceiling PPL 20) is
  revived.

## 8. Invoke order for next porter

1. Add three `_ln_*_scale` storages to `MemoryArrayBase`, fill with
   ones in `__init__`, free in `__del__`.
2. Add two new scratch buffers to `MemoryArrayScratch`.
3. Thread the two `_rmsnorm_*_rows` calls into `HIRPA.forward`
   and adjust every downstream kernel that currently reads raw
   `v_0` / `slots` to use the normed copies instead (keep raw for
   Hebbian write + storage).
4. Extend `apply_trained_weights_to_base` with the three new keys.
5. Regenerate the forward-equivalence fixture, run the test.
6. Only then: decide whether to add the Fractal wrapper.

The core insight: the Mojo side has been frozen at pre-fix Phase 1
(no pre-norm). PyTorch pulled ahead with pre-norm + fractal. The
port is mechanical but needs to be done in one sitting so the test
fixture can be regenerated cleanly once at the end.
