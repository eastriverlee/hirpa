"""Shuffle and fixed-size batch partitioning for tokenized examples.

Training needs to iterate generated examples in shuffled, fixed-size
batches — e.g., batch 32 at a time for a given step, reshuffle every
epoch. This module provides the two primitives:

- `shuffle_tokenized_examples_in_place(examples)` — Fisher-Yates shuffle.
  In-place to avoid allocating a copy of large batches. Reproducibility
  is the caller's job (seed `std.random` before calling).
- `partition_into_fixed_batches(examples, batch_size)` — splits into
  consecutive chunks of `batch_size`. A trailing partial batch is
  dropped (training typically skips it rather than pad). Use
  `include_final_partial=True` if you want to keep it.
"""

from std.random import random_si64

from src.data.batch import TokenizedExample


def shuffle_tokenized_examples_in_place(
    mut examples: List[TokenizedExample],
) raises:
    var last_index = len(examples) - 1
    for index in range(last_index, 0, -1):
        var target = Int(random_si64(0, Int64(index)))
        if target == index:
            continue
        var moved = examples[index].copy()
        examples[index] = examples[target].copy()
        examples[target] = moved^


def partition_into_fixed_batches(
    examples: List[TokenizedExample],
    batch_size: Int,
    include_final_partial: Bool,
) raises -> List[List[TokenizedExample]]:
    if batch_size <= 0:
        raise Error("partition_into_fixed_batches: batch_size must be positive")
    var batches = List[List[TokenizedExample]]()
    var total = len(examples)
    var offset = 0
    while offset + batch_size <= total:
        var batch = List[TokenizedExample]()
        for within_batch in range(batch_size):
            batch.append(examples[offset + within_batch].copy())
        batches.append(batch^)
        offset += batch_size
    if include_final_partial and offset < total:
        var final_batch = List[TokenizedExample]()
        for within_final in range(total - offset):
            final_batch.append(examples[offset + within_final].copy())
        batches.append(final_batch^)
    return batches^
