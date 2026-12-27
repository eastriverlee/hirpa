"""Pack shortcut-free decision/ProofWriter JSONL splits into padded NPZ bundles for TPU relay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.eval_decision_suite import load_decision_jsonl
from scripts.run_decision_stage3 import _decision_item_to_example
from src.torch_hirpa.cognitive_core.frontend import ProtectedByteSubwordTokenizer, RoleTokenIDs


def pack_jsonl_to_arrays(
    paths: list[Path],
    tokenizer: ProtectedByteSubwordTokenizer,
    thought_mix: float,
    max_seq_len: int,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    sequences: list[tuple[list[int], int]] = []
    skipped_too_long = 0
    for path in paths:
        for item in load_decision_jsonl(path):
            use_thought = bool(item.get("thought")) and float(rng.random()) < thought_mix
            example = _decision_item_to_example(item, tokenizer, use_thought=use_thought)
            full_ids = list(example.prompt_ids) + list(example.target_ids)
            if len(full_ids) - 1 > max_seq_len:
                skipped_too_long += 1
                continue
            sequences.append((full_ids, len(example.prompt_ids)))

    count = len(sequences)
    input_ids = np.full((count, max_seq_len), RoleTokenIDs.PAD, dtype=np.int32)
    target_ids = np.full((count, max_seq_len), RoleTokenIDs.PAD, dtype=np.int32)
    loss_mask = np.zeros((count, max_seq_len), dtype=bool)
    for row_index, (full_ids, target_start) in enumerate(sequences):
        length = len(full_ids) - 1
        input_ids[row_index, :length] = np.asarray(full_ids[:-1], dtype=np.int32)
        target_ids[row_index, :length] = np.asarray(full_ids[1:], dtype=np.int32)
        loss_mask[row_index, max(0, target_start - 1) : length] = True
    return {
        "input_ids": input_ids,
        "target_ids": target_ids,
        "loss_mask": loss_mask,
        "skipped_too_long": np.array([skipped_too_long], dtype=np.int32),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--thought-mix", type=float, default=0.5)
    parser.add_argument("--max-seq-len", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tokenizer = ProtectedByteSubwordTokenizer()
    arrays = pack_jsonl_to_arrays(
        args.inputs,
        tokenizer,
        thought_mix=args.thought_mix,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "rows": int(arrays["input_ids"].shape[0]),
                "max_seq_len": int(arrays["input_ids"].shape[1]),
                "skipped_too_long": int(arrays["skipped_too_long"][0]),
                "bytes": int(args.out.stat().st_size),
            }
        )
    )


if __name__ == "__main__":
    main()
