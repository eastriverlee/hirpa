"""Configuration presets for Path A (HIRPA v2) and Path B (3:1 Hybrid Core)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MixerKind = Literal["deltanet", "swa"]
FrontendKind = Literal["byte_patch", "subword"]


@dataclass
class CognitiveCoreConfig:
    model_dimension: int = 1536
    ffn_dimension: int = 4096
    physical_layer_count: int = 16
    repeat_passes: int = 2
    query_head_count: int = 12
    kv_head_count: int = 2
    head_dimension: int = 128
    deltanet_gate_rank: int = 192
    deltanet_conv_kernel: int = 4
    monotone_slot_decay: bool = False
    sliding_window: int = 2048
    rope_theta: float = 500_000.0
    local_mixer: MixerKind = "deltanet"
    full_attention_interval: int = 4
    full_attention_use_rope: bool = False
    hyper_connection_lanes: int = 1
    pass_lora_rank: int = 16
    final_logit_softcap: float = 20.0
    tie_embeddings: bool = True
    vocab_size: int = 32768
    frontend: FrontendKind = "subword"
    byte_vocab_size: int = 768
    byte_dimension: int = 512
    byte_ffn_dimension: int = 1536
    macro_slot_count: int = 8
    control_bus_dimension: int = 128
    predictive_coding_rank: int = 64
    kind_vocab_size: int = 9
    rms_norm_epsilon: float = 1e-6
    initializer_std: float = 0.02
    max_position_embeddings: int = 4096

    @property
    def effective_layer_count(self) -> int:
        return self.physical_layer_count * self.repeat_passes


def hirpa_v2_full_config(
    frontend: FrontendKind = "byte_patch",
    full_attention_interval: int = 4,
) -> CognitiveCoreConfig:
    return CognitiveCoreConfig(
        model_dimension=1536,
        ffn_dimension=4096,
        physical_layer_count=16,
        repeat_passes=2,
        query_head_count=12,
        kv_head_count=2,
        head_dimension=128,
        deltanet_gate_rank=192,
        local_mixer="deltanet",
        full_attention_interval=full_attention_interval,
        hyper_connection_lanes=1,
        pass_lora_rank=16,
        final_logit_softcap=20.0,
        tie_embeddings=True,
        vocab_size=32768,
        frontend=frontend,
        macro_slot_count=8,
        control_bus_dimension=128,
        predictive_coding_rank=64,
    )


def sn_hirpa_full_config(vocab_size: int = 268) -> CognitiveCoreConfig:
    """Tokenizer-free ~0.48B Surprisal-Native HIRPA preset (d_byte=512, d_core=1536)."""
    return CognitiveCoreConfig(
        model_dimension=1536,
        ffn_dimension=4096,
        physical_layer_count=16,
        repeat_passes=2,
        query_head_count=12,
        kv_head_count=2,
        head_dimension=128,
        deltanet_gate_rank=192,
        local_mixer="deltanet",
        full_attention_interval=4,
        hyper_connection_lanes=1,
        pass_lora_rank=16,
        final_logit_softcap=20.0,
        tie_embeddings=True,
        vocab_size=vocab_size,
        frontend="subword",
        byte_vocab_size=vocab_size,
        byte_dimension=512,
        byte_ffn_dimension=1536,
        macro_slot_count=0,
        control_bus_dimension=0,
        predictive_coding_rank=0,
        max_position_embeddings=8192,
    )


def path_b_dn_8x4_config(tie_embeddings: bool = True) -> CognitiveCoreConfig:
    return CognitiveCoreConfig(
        model_dimension=2048,
        ffn_dimension=5632,
        physical_layer_count=8,
        repeat_passes=4,
        query_head_count=16,
        kv_head_count=1,
        head_dimension=128,
        deltanet_gate_rank=192,
        local_mixer="deltanet",
        full_attention_interval=4,
        hyper_connection_lanes=2,
        pass_lora_rank=16,
        final_logit_softcap=20.0,
        tie_embeddings=tie_embeddings,
        vocab_size=32768,
        frontend="subword",
        macro_slot_count=0,
        control_bus_dimension=0,
    )


def path_b_dn_12x3_config(tie_embeddings: bool = True) -> CognitiveCoreConfig:
    config = path_b_dn_8x4_config(tie_embeddings=tie_embeddings)
    config.physical_layer_count = 12
    config.repeat_passes = 3
    return config


def path_b_swa_16x2_config(tie_embeddings: bool = True) -> CognitiveCoreConfig:
    return CognitiveCoreConfig(
        model_dimension=2048,
        ffn_dimension=5632,
        physical_layer_count=16,
        repeat_passes=2,
        query_head_count=16,
        kv_head_count=1,
        head_dimension=128,
        sliding_window=2048,
        local_mixer="swa",
        full_attention_interval=4,
        hyper_connection_lanes=2,
        pass_lora_rank=16,
        final_logit_softcap=20.0,
        tie_embeddings=tie_embeddings,
        vocab_size=32768,
        frontend="subword",
        macro_slot_count=0,
        control_bus_dimension=0,
    )


def path_b_unshared_32l_config() -> CognitiveCoreConfig:
    return CognitiveCoreConfig(
        model_dimension=1536,
        ffn_dimension=4608,
        physical_layer_count=32,
        repeat_passes=1,
        query_head_count=12,
        kv_head_count=1,
        head_dimension=128,
        sliding_window=2048,
        local_mixer="swa",
        full_attention_interval=4,
        hyper_connection_lanes=1,
        pass_lora_rank=0,
        final_logit_softcap=20.0,
        tie_embeddings=True,
        vocab_size=32768,
        frontend="subword",
        macro_slot_count=0,
        control_bus_dimension=0,
    )


def local_probe_config(
    local_mixer: MixerKind = "deltanet",
    frontend: FrontendKind = "subword",
    vocab_size: int = 384,
    model_dimension: int = 128,
    physical_layer_count: int = 4,
    repeat_passes: int = 2,
    macro_slot_count: int = 0,
    control_bus_dimension: int = 0,
    hyper_connection_lanes: int = 1,
    full_attention_interval: int = 4,
) -> CognitiveCoreConfig:
    head_dimension = 32
    query_head_count = max(2, model_dimension // head_dimension)
    return CognitiveCoreConfig(
        model_dimension=model_dimension,
        ffn_dimension=model_dimension * 3,
        physical_layer_count=physical_layer_count,
        repeat_passes=repeat_passes,
        query_head_count=query_head_count,
        kv_head_count=1,
        head_dimension=head_dimension,
        deltanet_gate_rank=max(16, model_dimension // 4),
        deltanet_conv_kernel=4,
        sliding_window=32,
        local_mixer=local_mixer,
        full_attention_interval=full_attention_interval,
        hyper_connection_lanes=hyper_connection_lanes,
        pass_lora_rank=8 if repeat_passes > 1 else 0,
        final_logit_softcap=20.0,
        tie_embeddings=True,
        vocab_size=vocab_size,
        frontend=frontend,
        byte_vocab_size=vocab_size,
        byte_dimension=max(64, model_dimension // 2),
        byte_ffn_dimension=max(128, model_dimension),
        macro_slot_count=macro_slot_count,
        control_bus_dimension=control_bus_dimension,
        predictive_coding_rank=max(8, model_dimension // 8),
        max_position_embeddings=2048,
    )
