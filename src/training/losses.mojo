"""Cross-entropy loss and perplexity computation.

Forward-side training metrics — computes loss values and perplexity for
monitoring. Gradient/backward pass is intentionally out of scope here;
those require either autograd or hand-written backprop through the
HIRPA forward graph, both substantial and best handled in a separate
module once we pick an approach.

What's here:
- `softmax_log_probabilities(logits_row, output)` — numerically stable
  log-softmax. Writes `log_softmax(logits_row)` into `output`.
- `cross_entropy_loss_row(logits_row, target_token_id)` — scalar CE
  loss for a single position: `-log(softmax(logits)[target])`.
- `batch_cross_entropy_mean(logits_2d, target_token_ids)` — mean loss
  across a batch of predictions.
- `perplexity_from_loss(mean_loss)` — `exp(mean_loss)`.

All operations are numerically stable (subtract row max before exp).
"""

from std.math import exp, log

from src.tensor import F32, Float1D, Float2D, FloatStorage, _as_1d


def _row_max(logits_row: Float1D, vocab_size: Int) -> Float32:
    var maximum = logits_row[0][0]
    for vocab_index in range(1, vocab_size):
        var value = logits_row[vocab_index][0]
        if value > maximum:
            maximum = value
    return maximum


def _row_log_sum_exp(logits_row: Float1D, vocab_size: Int) -> Float32:
    var maximum = _row_max(logits_row, vocab_size)
    var total: Float32 = 0.0
    for vocab_index in range(vocab_size):
        total += exp(logits_row[vocab_index][0] - maximum)
    return maximum + log(total)


def softmax_log_probabilities(
    logits_row: Float1D,
    output: Float1D,
    vocab_size: Int,
):
    var log_denominator = _row_log_sum_exp(logits_row, vocab_size)
    for vocab_index in range(vocab_size):
        output[vocab_index] = logits_row[vocab_index][0] - log_denominator


def cross_entropy_loss_row(
    logits_row: Float1D,
    target_token_id: Int,
    vocab_size: Int,
) raises -> Float32:
    if target_token_id < 0 or target_token_id >= vocab_size:
        raise Error("cross_entropy_loss_row: target_token_id out of range")
    var log_denominator = _row_log_sum_exp(logits_row, vocab_size)
    return log_denominator - logits_row[target_token_id][0]


def batch_cross_entropy_mean(
    logits_2d: Float2D,
    target_token_ids: List[Int],
    batch_size: Int,
    vocab_size: Int,
) raises -> Float32:
    if len(target_token_ids) != batch_size:
        raise Error("batch_cross_entropy_mean: target length must equal batch_size")
    var total_loss: Float32 = 0.0
    for row_index in range(batch_size):
        var target = target_token_ids[row_index]
        if target < 0 or target >= vocab_size:
            raise Error("batch_cross_entropy_mean: target out of range")
        # Inline the row loss to avoid needing a Float1D row view over Float2D
        var maximum = logits_2d[row_index, 0][0]
        for vocab_index in range(1, vocab_size):
            var value = logits_2d[row_index, vocab_index][0]
            if value > maximum:
                maximum = value
        var total: Float32 = 0.0
        for vocab_index in range(vocab_size):
            total += exp(logits_2d[row_index, vocab_index][0] - maximum)
        var log_denominator = maximum + log(total)
        total_loss += log_denominator - logits_2d[row_index, target][0]
    return total_loss / Float32(batch_size)


def perplexity_from_loss(mean_loss: Float32) -> Float32:
    return exp(mean_loss)
