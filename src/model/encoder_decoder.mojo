"""Inner recursion helpers (architecture §2.2, M3b).

Bridges a char-stream encoding produced by `TextEncoder` (`Float2D [T, d]`)
to the single `v_0 Float2D [B, d]` that `HIRPA.forward` expects.

M3b ships the **mean-pool fallback** mentioned in §2.2 ("실패 시 하이브리드
fallback"). It's position-order-agnostic and intentionally dumb — it gets
`react()` end-to-end running so M3c (decoder + halt) and M3d (recursive
CoT loop) can proceed on top.

The architectural goal for §2.2 is **true fractal recursion** — feeding
each char embedding one-by-one through the same forward primitive that
the outer turn uses, with weight sharing. That implementation will replace
this fallback in a later milestone once the outer pipeline is validated
end-to-end. Mean-pool stays here as a named baseline for ablation.
"""

from src.tensor import Float2D


def mean_pool_encode(
    char_embeddings: Float2D,
    v_0_out: Float2D,
    token_count: Int,
    d: Int,
):
    if token_count <= 0:
        for k in range(d):
            v_0_out[0, k] = Float32(0.0)
        return
    var normalizer = Float32(token_count)
    for k in range(d):
        var total: Float32 = 0.0
        for t in range(token_count):
            total = total + char_embeddings[t, k][0]
        v_0_out[0, k] = total / normalizer
