# Neural Network of Transformers (NNT) Loop Lessons for HIRPA

Source: Abderrahmene Hamdi and Ryohei Sasano (Nagoya University), *Neural Network of Transformers* (64 cells in an 8x8 grid sharing a single Transformer block, communicating via token-aligned linear maps without cross-cell attention).

## Takeaways Worth Ablating at 0.5B Scale-Up

### 1. Per-pass input re-injection and unit-RMS boundary rescaling

- In NNT, bottom-layer cells re-receive raw input `x` on every pass, and every cell rescales its outgoing hidden state to unit RMS before the next pass.
- Our Ouro loop (`scripts/run_loop_abstain_stage3.py:forward_loop_passes`) injects `model.embedding(token_ids)` only at Pass 0 and leaves hidden norms unnormalized across passes.
- That matches our empirical ProofWriter curve (`P2 57.5% -> P3 56.8% -> P4 55.7%`), where deeper passes drift away from grounded facts.
- Low-cost ablation: `hidden = rescale_rms(hidden) + tanh(alpha_pass) * x_embed` with zero-initialized `alpha_pass` so checkpoints start identity-matched at near-zero parameter and FLOP overhead.

### 2. Small parallel working-memory streams (`K=2..4`) with linear messages

- A single recurrent hidden state forces language fluency, multi-hop reasoning, and epistemic calibration to overwrite one another (seen in Stage A2 ProofWriter vs ambient interference).
- Test `K=2..4` parallel residual streams exchanging position-aligned linear messages across passes while sharing the `slot_delta_3to1` block, rather than 64 cells.

## Traps to Reject

- Reject the 8x8 (64-cell) grid for an LM: sharing one block cuts parameter count (`252K -> 57K`) while multiplying compute and activation VRAM by `64 x P`, which is prohibitive at `125M-0.8B`.
- Watch for scale reversal: the authors reported no gain inside training lengths, worse generalization at `3.3M` and `13M`, and `2.5%` full-sequence exact match on reversal despite `92.6%` bit accuracy.
- Hold backbone edits until bilingual speech fluency (`bpb < 1.8`) is established or during the `0.5B` architecture pass alongside `LastKV`.
