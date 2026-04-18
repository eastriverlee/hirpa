"""Phase contracts for the HIRPA memory-array forward pass.

Traits describe the pluggable hooks a brain feature can provide. The base
forward pipeline in `memory_array.mojo` calls these trait methods at fixed
phase boundaries, letting each feature override its own slice of behavior.

Method signatures take individual tensor arguments rather than concrete
state structs, so `contracts.mojo` has no dependency on `memory_array.mojo`
and there is no import cycle.

Currently defined:
- `ReadStrategy`   — produces `u_0` from attention over slots. Default reads
  `Σ attn_i · (W_v · v_i)`; Hebbian variant fuses `(W_v + H_i) · v_i`.
- `PlasticityUpdate` — updates fast-weight state after a turn. NoOp is a
  stub; Hebbian applies `H_i ← (1-η_i)·H_i + η_i · (v_{i-1} ⊗ cand_i)`.

Future additions:
- `PathStrategy`   (M2b) — builds the MLP input. Default concatenates v_prev;
  PC variant concatenates `error_{i-1}`.
- `GateModulator`  (M2c) — multiplies raw gate by the neuromodulation scalar.
"""

from src.tensor import Float2D, Float3D, Float4D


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
        batch: Int, N: Int, d: Int,
    ) raises: ...
