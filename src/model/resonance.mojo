"""Resonance layer — belief stratification + doubt-weighted input filter.

Implements the per-token, per-slot resonance tensor from
architecture.md §2.8. Initial scope is the **doubt-weighted
mean-pool encoder** that replaces the §2.2 uniform mean pool — the
primary application (A) from §2.8. Applications (B) gate modulation
and (C) read-attention modulation are separate HIRPA integration
work and land in a later step.

Math (for batch = 1):

    predicted_t,i = W_pred_outer_i · slot_i              (ℝ^d)
    R[t, i]       = cos(char_emb[t], predicted_t,i)      (∈ [-1, 1])
    doubt[t]      = Σ_i depth_weight_i · (1 - R[t, i])
    w[t]          = σ(β · (τ - doubt[t]))
    v_0           = Σ_t w[t] · char_emb[t] / Σ_t w[t]

When `slot_i` is all zero (first iteration), all predicted vectors
are zero, every cos is 0, doubt is uniform, and the doubt-weighted
mean pool reduces to the plain mean pool. So the layer is a strict
superset of §2.2 mean_pool_encode.

`depth_weight_i` is monotone non-decreasing with slot index so that
deeper slots weigh their resonance more heavily — the structural
"belief weight" from §2.8.
"""

from std.math import exp, log, sqrt

from layout import row_major

from src.tensor import (
    F32,
    Float1D,
    Float2D,
    FloatStorage,
    _allocate_filled,
    _allocate_normal,
    _allocate_zeros,
    _as_1d,
    _as_2d_at,
    _matvec,
    _sigmoid,
    _softplus,
    _cumulative_softplus,
)


struct ResonanceModel:
    var _w_pred_outer_storage: FloatStorage
    var _depth_weight_raw_storage: FloatStorage
    var _N: Int
    var _d: Int

    def __init__(out self, N: Int, d: Int, init_scale: Float32):
        self._N = N
        self._d = d
        self._w_pred_outer_storage = _allocate_normal(N * d * d, init_scale)
        # Raw scalars reparameterized via cumulative softplus → monotone
        # non-decreasing depth weights at lookup time.
        self._depth_weight_raw_storage = _allocate_filled(N, Float32(0.0))

    def __deinit__(deinit self):
        self._w_pred_outer_storage.free()
        self._depth_weight_raw_storage.free()

    def slot_count(self) -> Int:
        return self._N

    def embedding_dim(self) -> Int:
        return self._d

    def w_pred_outer_slot(self, slot_index: Int) -> Float2D:
        var offset = slot_index * self._d * self._d
        return _as_2d_at(self._w_pred_outer_storage, offset, self._d, self._d)

    def depth_weight_storage(self) -> Float1D:
        return _as_1d(self._depth_weight_raw_storage, self._N)


def _cosine_similarity(
    left: Float1D, right: Float1D, dimension: Int
) -> Float32:
    var dot: Float32 = 0.0
    var left_norm_squared: Float32 = 0.0
    var right_norm_squared: Float32 = 0.0
    for index in range(dimension):
        var l = left[index][0]
        var r = right[index][0]
        dot += l * r
        left_norm_squared += l * l
        right_norm_squared += r * r
    if left_norm_squared <= Float32(1e-12) or right_norm_squared <= Float32(1e-12):
        return Float32(0.0)
    return dot / (sqrt(left_norm_squared) * sqrt(right_norm_squared))


def compute_depth_weights(
    raw: Float1D, cumulative_out: Float1D, slot_count: Int
):
    _cumulative_softplus(cumulative_out, raw, slot_count)


def compute_resonance_tensor(
    char_embeddings: Float2D,
    slots: Float2D,
    model: ResonanceModel,
    resonance_out: Float2D,
    token_count: Int,
) raises:
    var slot_count = model.slot_count()
    var embedding_dim = model.embedding_dim()
    var predicted_storage = _allocate_zeros(embedding_dim)
    var predicted = _as_1d(predicted_storage, embedding_dim)
    for slot_index in range(slot_count):
        var w_pred = model.w_pred_outer_slot(slot_index)
        var slot_row = Float1D(slots.ptr.unsafe_offset(slot_index * embedding_dim), row_major(embedding_dim))
        _matvec(predicted, w_pred, slot_row, embedding_dim, embedding_dim)
        for token_index in range(token_count):
            var char_row = Float1D(
                char_embeddings.ptr.unsafe_offset(token_index * embedding_dim),
                row_major(embedding_dim),
            )
            var similarity = _cosine_similarity(char_row, predicted, embedding_dim)
            resonance_out[token_index, slot_index] = similarity
    predicted_storage.free()


def doubt_weighted_mean_pool_encode(
    char_embeddings: Float2D,
    resonance: Float2D,
    depth_weights: Float1D,
    v_0_out: Float2D,
    token_count: Int,
    slot_count: Int,
    embedding_dim: Int,
    beta: Float32,
    tau: Float32,
) raises:
    var token_weight_storage = _allocate_zeros(token_count)
    var token_weights = _as_1d(token_weight_storage, token_count)
    var total_weight: Float32 = 0.0
    for token_index in range(token_count):
        var doubt: Float32 = 0.0
        for slot_index in range(slot_count):
            var depth_weight = depth_weights[slot_index][0]
            var resonance_value = resonance[token_index, slot_index][0]
            doubt += depth_weight * (Float32(1.0) - resonance_value)
        var weight = _sigmoid(beta * (tau - doubt))
        token_weights[token_index] = weight
        total_weight += weight

    for feature_index in range(embedding_dim):
        var weighted_sum: Float32 = 0.0
        for token_index in range(token_count):
            weighted_sum += (
                token_weights[token_index][0]
                * char_embeddings[token_index, feature_index][0]
            )
        if total_weight > Float32(1e-12):
            v_0_out[0, feature_index] = weighted_sum / total_weight
        else:
            v_0_out[0, feature_index] = Float32(0.0)

    token_weight_storage.free()
