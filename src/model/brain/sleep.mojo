"""Sleep / consolidation step (architecture §2.6).

Periodic offline operation, not part of the per-turn forward pass.
Exposes three primitives and lets `HIRPA.sleep_step` compose them:

1. `distill_hebbian_into_slow` — `W_v += α · mean(H_i)`; fast-weight
   knowledge migrates into the shared slow weight.
2. `decay_hebbian` — `H_i ← (1 - β)·H_i`; fast-weight memory gradually
   forgets to make room for new associations.
3. `reset_shallow_slots` — `slots[:, 0..shallow_count, :] *= reset_factor`;
   the hippocampal-like shallow slots are flushed between sleep cycles so
   they can accumulate fresh short-term content.

Replay generation and the replay-driven gradient step (§2.6 items 1, 2)
live in the training pipeline (M5+), not here. This file only implements
the state-mutation primitives that run regardless of whether training is
currently active.
"""

from src.tensor import Float2D, Float3D, Float4D


def distill_hebbian_into_slow(
    W_v: Float2D,
    hebbian: Float4D,
    alpha: Float32,
    batch: Int, N: Int, d: Int,
) raises:
    """`W_v += α · mean_over_batch_and_slot(H_i)`.

    Averages the fast-weight tensor across the batch and slot dimensions,
    then nudges the slow value-projection matrix toward that average by
    `alpha`. Architecture §2.6 step 3 ("Fast → slow distillation").
    """
    if batch <= 0 or N <= 0:
        raise Error("distill_hebbian_into_slow: batch and N must be positive")
    var normalizer = Float32(batch * N)
    for row in range(d):
        for col in range(d):
            var accumulator: Float32 = 0.0
            for b in range(batch):
                for slot_index in range(N):
                    accumulator = accumulator + hebbian[b, slot_index, row, col][0]
            W_v[row, col] = W_v[row, col][0] + alpha * (accumulator / normalizer)


def decay_hebbian(
    hebbian_out: Float4D,
    hebbian_in: Float4D,
    beta: Float32,
    batch: Int, N: Int, d: Int,
):
    """`H_i ← (1 - β)·H_i`. Out-of-place into `hebbian_out`.

    Architecture §2.6 step 3 ("Fast → slow distillation"), second half —
    fast weights shrink after distilling their content into the slow W_v.
    """
    var retention = Float32(1.0) - beta
    for b in range(batch):
        for slot_index in range(N):
            for row in range(d):
                for col in range(d):
                    hebbian_out[b, slot_index, row, col] = (
                        retention * hebbian_in[b, slot_index, row, col][0]
                    )


def reset_shallow_slots(
    slots: Float3D,
    shallow_count: Int,
    reset_factor: Float32,
    batch: Int, N: Int, d: Int,
) raises:
    """`slots[:, 0..shallow_count, :] *= reset_factor`.

    `reset_factor = 0.0` = full reset (zero); `0.5` = partial; `1.0` = no-op.
    Architecture §2.6 step 4. Shallow slots (hippocampal-like, §2.1) are
    the transient ones that benefit from periodic flushing; deep
    cortical-like slots are left alone.
    """
    if shallow_count < 0 or shallow_count > N:
        raise Error("reset_shallow_slots: shallow_count must satisfy 0 <= shallow_count <= N")
    for b in range(batch):
        for slot_index in range(shallow_count):
            for k in range(d):
                slots[b, slot_index, k] = reset_factor * slots[b, slot_index, k][0]
