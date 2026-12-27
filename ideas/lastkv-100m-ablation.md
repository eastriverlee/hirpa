# LastKV Ablation Candidate for 100M+ Scale-Up

Reference: *"Last Layer Key-Value Cache is All You Need"* (Zefan Cai et al., `https://zefancai.com/LastKV.github.io/`).

Status: deferred until `100M+` (`24–32` layers) scale-up design. Do not change `28M` experiments while `clean_proofwriter_nb_fwd_decoupled_v1` runs.

## Why It Fits (and Where It Does Not)

- **Mechanics:** process input in chunks (`C = 512–4096`). Within the active chunk, run standard per-layer causal attention. After a chunk completes, append only the **last layer's KV** to the shared long-term history so all layers of later chunks read that `1/L` cache, with a learned per-head gate blending layer-local and last-layer KV on the immediately preceding chunk to smooth boundaries.
- **Real signal beyond memory:** the paper's ablation removing deep-to-shallow temporal feedback (plain KV reuse only) degraded language modeling, state tracking, and RULER sharply. That mirrors predictive-coding top-down feedback across time without running an extra full Ouro pass.
- **Smaller raw KV win on HIRPA:** `slot_delta_3to1` already puts `75%` of layers in constant-memory `GatedDeltaNet`, so `LastKV` only compresses the remaining `25%` `NoPE-FA` global read doors (`2` doors at `8` layers → `6–8` doors at `24–32` layers, where `6–8×` reduction becomes worthwhile).
- **Short-prompt caveat:** single-turn `eval_ood` (`187–520B`) and `ProofWriter` (`~1.2KB`) rarely span multiple `512–4096`-token chunks; benefits appear mainly on long multi-turn / agent logs (`SWE-Decision`, long context).
- **Epistemic risk to verify:** Round 7b showed `NoPE-FA` global read doors + `trust_logits` are load-bearing for `gaslight K=50` (`89.1%` vs `29.7%`). Sharing only the final layer's KV could blur raw early `<data>`/`<obs>` bytes or source boundaries.

## Planned 100M+ (`24–32` Layer) A/B Comparison

Compare under identical training data, steps, and seed:

- **Control:** `slot_delta_3to1` (separate KV cache per `NoPE-FA` door).
- **Candidate:** `slot_delta_3to1 + LastKV` (only the final `NoPE-FA` door commits long-term chunk KV; earlier `NoPE-FA` doors read it, with a learned per-head blend gate on the immediately preceding chunk).

Must measure all four axes together before adopting:

1. Long-context retrieval & memory footprint (`RULER` / multi-turn agent logs, post-prefill KV bytes & latency).
2. State tracking / multi-hop reasoning (`ProofWriter` NB, `When2Call` `has_tools`).
3. Epistemic defense (`gaslight K=50`, `data_inject_K10`, `eval_ood` contrast groups).
4. Raw-byte fidelity (`bitfield_flag`, `checksum_xor`, `endian_uint16`, `byte_contract`).
