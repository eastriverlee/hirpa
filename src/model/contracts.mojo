"""Phase contracts for the HIRPA memory-array forward pass.

Traits describe the pluggable hooks a brain feature can provide. The base
forward pipeline in `memory_array.mojo` calls these trait methods at fixed
phase boundaries, letting each feature override its own slice of behavior.

Method signatures take individual tensor arguments rather than concrete
state structs, so `contracts.mojo` has no dependency on `memory_array.mojo`
and there is no import cycle.

Currently defined:
- `PathStrategy`   — builds the slot MLP input. Default concatenates v_prev
  with v_i; PC variant concatenates `error_{i-1} = v_{i-1} - Pred_i(v_i)`.
- `GateModulator`  — computes the neuromodulation scalar `m^t` from errors
  and external input. Default returns `m = 1` (identity); Neuromod variant
  produces `m ∈ [0, 1]` via a small MLP on error norms.
- `ReadStrategy`   — produces `u_0` from attention over slots. Default reads
  `Σ attn_i · (W_v · v_i)`; Hebbian variant fuses `(W_v + H_i) · v_i`.
- `PlasticityUpdate` — updates fast-weight state after a turn. NoOp is a
  stub; Hebbian applies `H_i ← (1-η_i)·H_i + η_i · m^t · (v_{i-1} ⊗ cand_i)`.
- `Signal`         — structured content unit (architecture §5.4). Each
  modality supplies its own concrete struct (TextSignal, ImageSignal...);
  the trait itself only exposes `kind()` and `subject_id()`.
"""

from src.tensor import Float1D, Float2D, Float3D, Float4D


# Kind taxonomy (5 kinds, architecture §5.4)
comptime KindNarration = 0
comptime KindSpeech = 1
comptime KindThought = 2
comptime KindAction = 3
comptime KindData = 4

# Sentinel for "no subject" (Narration kind)
comptime NoSubject = -1


trait Signal(Movable, ImplicitlyDestructible):
    fn kind(self) -> Int: ...
    fn subject_id(self) -> Int: ...


trait PathStrategy(Movable, ImplicitlyDestructible):
    fn build_mlp_input(
        self,
        mlp_input: Float3D,
        errors: Float3D,
        v_0: Float2D,
        slots: Float3D,
        batch: Int, N: Int, d: Int,
    ) raises: ...


trait GateModulator(Movable, ImplicitlyDestructible):
    fn compute(
        self,
        modulation: Float1D,
        errors: Float3D,
        v_0: Float2D,
        batch: Int, N: Int, d: Int,
    ) raises: ...


trait ReadStrategy(Movable, ImplicitlyDestructible):
    fn read(
        self,
        u_0: Float2D,
        attention: Float2D,
        slots: Float3D,
        W_v: Float2D,
        hebbian_in: Float4D,
        batch: Int, N: Int, d: Int,
    ) raises: ...


trait PlasticityUpdate(Movable, ImplicitlyDestructible):
    fn update(
        self,
        hebbian_out: Float4D,
        hebbian_in: Float4D,
        v_0: Float2D,
        slots: Float3D,
        candidates: Float3D,
        modulation: Float1D,
        batch: Int, N: Int, d: Int,
    ) raises: ...
