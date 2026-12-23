"""Benchmark and verify numerical parity of FLA Triton chunk_gated_delta_rule on CUDA.

Compares against GatedDeltaNetLayer's pure-PyTorch sequential and WY chunkwise paths
across both fortress-sized (T=128) and real-byte-sized (T=512/1024) sequences, plus a
matched-shape FlashAttention SDPA reference.
"""

from __future__ import annotations

import json
import time

import torch
import torch.nn.functional as F

from src.torch_hirpa.cognitive_core.config import local_probe_config
from src.torch_hirpa.cognitive_core.layers import GatedDeltaNetLayer


def _measure_ms(fn, warmup: int = 5, repeats: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0 / float(repeats)


def _check_parity() -> dict[str, object]:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    torch.manual_seed(0)
    device = torch.device("cuda")
    cfg = local_probe_config(
        local_mixer="deltanet",
        frontend="subword",
        vocab_size=268,
        model_dimension=256,
        physical_layer_count=1,
        repeat_passes=1,
        full_attention_interval=0,
    )
    layer = GatedDeltaNetLayer(cfg).to(device=device, dtype=torch.float32)
    batch_size, sequence_length = 2, 64
    head_count, head_dim = cfg.query_head_count, cfg.head_dimension
    query = F.normalize(torch.randn(batch_size, sequence_length, head_count, head_dim, device=device), dim=-1)
    key = F.normalize(torch.randn(batch_size, sequence_length, head_count, head_dim, device=device), dim=-1)
    value = torch.randn(batch_size, sequence_length, head_count, head_dim, device=device)
    g = -0.2 * F.softplus(torch.randn(batch_size, sequence_length, head_count, device=device))
    alpha = torch.exp(g)
    beta = torch.sigmoid(torch.randn(batch_size, sequence_length, head_count, device=device))

    ref_out, ref_state = layer._forward_sequential(query, key, value, alpha, beta, None)
    wy_out, wy_state = layer._forward_chunkwise(query, key, value, alpha, beta, None, chunk_size=32)

    # Check both standard FLA convention (v) and post-decay write convention (v * alpha).
    fla_raw_out, fla_raw_state = chunk_gated_delta_rule(
        query, key, value, g, beta, scale=1.0, output_final_state=True
    )
    fla_scaled_out, fla_scaled_state = chunk_gated_delta_rule(
        query,
        key,
        value * alpha.unsqueeze(-1),
        g,
        beta,
        scale=1.0,
        output_final_state=True,
    )
    fla_raw_out_bf16, _ = chunk_gated_delta_rule(
        query.bfloat16(),
        key.bfloat16(),
        value.bfloat16(),
        g.float(),
        beta.float(),
        scale=1.0,
        output_final_state=False,
    )
    return {
        "stage": "parity",
        "wy_vs_seq_out_max_diff": round((wy_out - ref_out).abs().max().item(), 6),
        "fla_raw_vs_seq_out_max_diff": round((fla_raw_out - ref_out).abs().max().item(), 6),
        "fla_raw_vs_seq_state_max_diff": round((fla_raw_state - ref_state).abs().max().item(), 6),
        "fla_alpha_v_vs_seq_out_max_diff": round((fla_scaled_out - ref_out).abs().max().item(), 6),
        "fla_alpha_v_vs_seq_state_max_diff": round((fla_scaled_state - ref_state).abs().max().item(), 6),
        "fla_bf16_raw_vs_seq_out_max_diff": round((fla_raw_out_bf16.float() - ref_out).abs().max().item(), 6),
    }


def _benchmark_shape(batch_size: int, sequence_length: int, dimension: int) -> dict[str, object]:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    device = torch.device("cuda")
    cfg = local_probe_config(
        local_mixer="deltanet",
        frontend="subword",
        vocab_size=268,
        model_dimension=dimension,
        physical_layer_count=1,
        repeat_passes=1,
        full_attention_interval=0,
    )
    layer = GatedDeltaNetLayer(cfg).to(device=device, dtype=torch.bfloat16)
    head_count, head_dim = cfg.query_head_count, cfg.head_dimension

    def _run_wy_step() -> None:
        query = F.normalize(
            torch.randn(batch_size, sequence_length, head_count, head_dim, device=device, dtype=torch.bfloat16),
            dim=-1,
        ).requires_grad_(True)
        key = F.normalize(
            torch.randn(batch_size, sequence_length, head_count, head_dim, device=device, dtype=torch.bfloat16),
            dim=-1,
        ).requires_grad_(True)
        value = torch.randn(
            batch_size, sequence_length, head_count, head_dim, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        alpha = torch.exp(-0.2 * F.softplus(torch.randn(batch_size, sequence_length, head_count, device=device))).requires_grad_(True)
        beta = torch.sigmoid(torch.randn(batch_size, sequence_length, head_count, device=device)).requires_grad_(True)
        out, _ = layer._forward_chunkwise(query, key, value, alpha, beta, None, chunk_size=32)
        out.sum().backward()

    def _run_fla_step() -> None:
        query = F.normalize(
            torch.randn(batch_size, sequence_length, head_count, head_dim, device=device, dtype=torch.bfloat16),
            dim=-1,
        ).requires_grad_(True)
        key = F.normalize(
            torch.randn(batch_size, sequence_length, head_count, head_dim, device=device, dtype=torch.bfloat16),
            dim=-1,
        ).requires_grad_(True)
        value = torch.randn(
            batch_size, sequence_length, head_count, head_dim, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        g = (-0.2 * F.softplus(torch.randn(batch_size, sequence_length, head_count, device=device))).requires_grad_(True)
        beta = torch.sigmoid(torch.randn(batch_size, sequence_length, head_count, device=device)).requires_grad_(True)
        out, _ = chunk_gated_delta_rule(query, key, value, g, beta, scale=1.0)
        out.sum().backward()

    def _run_sdpa_step() -> None:
        query = torch.randn(
            batch_size, head_count, sequence_length, head_dim, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        key = torch.randn(
            batch_size, head_count, sequence_length, head_dim, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        value = torch.randn(
            batch_size, head_count, sequence_length, head_dim, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        out = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        out.sum().backward()

    wy_ms = _measure_ms(_run_wy_step, warmup=3, repeats=10)
    fla_ms = _measure_ms(_run_fla_step, warmup=3, repeats=10)
    sdpa_ms = _measure_ms(_run_sdpa_step, warmup=3, repeats=10)
    return {
        "stage": "bench",
        "batch_size": batch_size,
        "sequence_length": sequence_length,
        "dimension": dimension,
        "wy_eager_ms": round(wy_ms, 3),
        "fla_triton_ms": round(fla_ms, 3),
        "sdpa_causal_ms": round(sdpa_ms, 3),
        "speedup_vs_wy": round(wy_ms / max(fla_ms, 1e-6), 2),
        "ratio_vs_sdpa": round(fla_ms / max(sdpa_ms, 1e-6), 2),
    }


def main() -> None:
    import fla
    import triton

    print(
        json.dumps(
            {
                "stage": "env",
                "torch": torch.__version__,
                "triton": triton.__version__,
                "fla": getattr(fla, "__version__", "unknown"),
                "gpu": torch.cuda.get_device_name(0),
            }
        ),
        flush=True,
    )
    print(json.dumps(_check_parity()), flush=True)
    for batch_size, sequence_length, dimension in (
        (16, 128, 256),
        (8, 512, 256),
        (8, 512, 512),
        (4, 1024, 512),
    ):
        print(json.dumps(_benchmark_shape(batch_size, sequence_length, dimension)), flush=True)


if __name__ == "__main__":
    main()
