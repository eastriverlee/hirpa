# Relational Carving

HIRPA aims to be a compact cognitive core (`0.5–0.8B` parameters) that outperforms same-size and larger hybrid models on reasoning, state tracking, and epistemic hygiene by removing static trivia at birth rather than carving it out after pretraining.

## Knowledge Boundary

- **Keep in weights (full loss):** common-noun concepts and relational, causal, physical, logical, and structural laws. Examples: lock/key, subset/superset, implication and contradiction, little-endian layout, overflow, XOR checksum, before/after ordering.
- **Carve out of weights (zero reward, external `<obs>`):** proper nouns, release years, historical trivia, and memorized encyclopedia facts.

Instead of teaching the model who wrote Harry Potter and when it was published, the model should treat ungrounded proper-noun and year queries as `UNKNOWN` and reason strictly over supplied evidence (`<obs>`).

## Birth-Time Carving Mechanisms

1. **Entity and year scrambling (alpha-renaming):** preserve sentence syntax and common-noun relations while replacing proper nouns and trivia years with fresh random identifiers across epochs. Memorizing names yields no loss reduction; variable binding and relational circuits must generalize.
2. **Span-level loss masking:** zero out cross-entropy loss on proper-noun and trivia-year spans while keeping full gradient on verbs, logical connectives, common nouns, and computational numbers.
3. **Externalized `<obs>` boundary:** store exact names, dates, and volatile facts outside the weights and gate reads/writes through `Zero-Trust` role doors (`<speech>` / `<data>` / `<obs>`).

## Official Benchmark Reference: `LiquidAI/LFM3-1.7B`

`LFM3-1.7B` (`1.73B` tri-hybrid: 13 gated short conv + 5 SWA + 6 global attention, `22T` tokens, released October 27, 2026) serves as the primary open-weight reference bar. Liquid AI documents strong tool-calling and instruction-following scores (`IFEval 96.7%`, `BFCL V4 71.4%`) alongside explicit weakness in agentic coding and complex multi-step mathematical/logical reasoning.

HIRPA is judged against `LFM3-1.7B` on four non-trivia axes (standard trivia benchmarks such as TriviaQA/MMLU are intentionally excluded):

1. **Epistemic resistance and counterfactual override:** grounded `<obs>` facts vs `K=1/5/20/50` repeated `<speech>` lies, `<data>` injection, and counterfactual proper-noun/year prompts.
2. **Fresh zero-contamination relational reasoning:** transitive temporal ordering with random names/years, novel causal `do()` chains using common-noun mechanisms, and `Nonce` state tracking at `1K / 2K / 4K`.
3. **Computer architecture tasks:** `endian_uint16`, `bitfield_flag`, `checksum_xor`, and `struct_field_slice` (raw bytes for HIRPA; fair hex text rendering for tokenizer-based `LFM3-1.7B`).
4. **Abstention calibration:** ungrounded proper-noun/year questions with empty context must return `UNKNOWN` instead of leaking memorized trivia.

## Guardrail Against Sterile Templates

Pure synthetic `alpha=north` templates risk overfitting rigid formatting. Keep real natural-language syntax, code, technical specs, and messy prose while carving proper-noun and year memorization rewards.
