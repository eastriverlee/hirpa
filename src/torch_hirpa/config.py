"""Configuration dataclass mirroring the Mojo HIRPA constants.

The names match `architecture.md` §4.6 hyperparameters so either
implementation can load from the same YAML at training / inference
time.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HIRPAConfig:
    """Hyperparameters shared between Mojo inference and PyTorch training.

    Attributes match the Mojo `MemoryArrayBase` constructor arguments plus
    the scalar hyperparameters from architecture.md §4.6.
    """

    # Architecture sizes (must match Mojo runtime values)
    slot_dimension: int = 1024
    slot_count: int = 8
    batch_size: int = 1

    # Dynamics parameters
    reference_turn_length: float = 128.0
    initialization_scale: float = 0.02
    vocab_size: int = 1024

    # Brain features (enable per phase)
    use_predictive_path: bool = False
    use_neuromodulation_gate: bool = False
    use_hebbian_read: bool = False
    use_hebbian_plasticity: bool = False

    # Resonance §2.8
    use_resonance_layer: bool = False

    # Training knobs
    learning_rate: float = 2e-4
    gradient_clip_global: float = 0.5
    gradient_clip_hebbian: float = 10.0
    bptt_depth: int = 16

    # Recursive CoT
    max_iterations: int = 16
    halt_threshold: float = 0.99
    halt_alpha: float = 0.001

    # Attention stability: Gemma-2-style logit soft-cap.
    # `attn_logits = cap * tanh(raw / cap)` before softmax. Values ≪ cap
    # pass through unchanged; blow-ups saturate at ±cap, preventing the
    # softmax-overflow NaN pattern seen around step 1.7k–8k in Phase 1.
    # 0 disables the cap. 10 is a conservative default for our d=1024.
    attention_soft_cap: float = 10.0

    def base_mlp_hidden_dim(self) -> int:
        return 2 * self.slot_dimension
