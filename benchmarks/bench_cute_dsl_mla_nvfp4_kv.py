# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Benchmark the scale-free raw-E3M2 ceiling against dense FP8 MLA decode.

Latent K/V is packed E3M2 and K-RoPE is stored as E4M3, preserving the
original legal 64-d RoPE MMA. Scale tensors are ABI-only placeholders: the
kernel neither loads nor applies them. This isolates the mixed-MMA ceiling.
"""

import argparse

import numpy as np
import torch

from flashinfer.cute_dsl.attention import BatchMLADecodeCuteDSLWrapper
from flashinfer.testing import bench_gpu_time


NUM_HEADS = 128
LATENT_DIM = 512
ROPE_DIM = 64
LOGICAL_DIM = LATENT_DIM + ROPE_DIM


@torch.no_grad()
def _pack_e3m2(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round to finite E3M2 and densely pack four 6-bit codes into 3 bytes."""
    magnitude_lut = torch.tensor(
        [
            0.0,
            0.0625,
            0.125,
            0.1875,
            0.25,
            0.3125,
            0.375,
            0.4375,
            0.5,
            0.625,
            0.75,
            0.875,
            1.0,
            1.25,
            1.5,
            1.75,
            2.0,
            2.5,
            3.0,
            3.5,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            10.0,
            12.0,
            14.0,
            16.0,
            20.0,
            24.0,
            28.0,
        ],
        dtype=torch.float32,
        device=values.device,
    )
    thresholds = (magnitude_lut[:-1] + magnitude_lut[1:]) * 0.5
    magnitude_codes = torch.bucketize(values.abs().float(), thresholds)
    codes = magnitude_codes | ((values < 0).to(torch.int64) << 5)
    groups = codes.view(*codes.shape[:-1], codes.shape[-1] // 4, 4)
    packed24 = (
        groups[..., 0]
        | (groups[..., 1] << 6)
        | (groups[..., 2] << 12)
        | (groups[..., 3] << 18)
    )
    packed = (
        torch.stack(
            [packed24 & 0xFF, (packed24 >> 8) & 0xFF, (packed24 >> 16) & 0xFF],
            dim=-1,
        )
        .flatten(-2)
        .to(torch.uint8)
    )
    dequantized = magnitude_lut[magnitude_codes] * torch.where(values < 0, -1.0, 1.0)
    return packed, dequantized


@torch.no_grad()
def make_inputs(batch_size: int, seq_len: int, page_size: int):
    pages_per_batch = (seq_len + page_size - 1) // page_size
    total_pages = batch_size * pages_per_batch
    query = (
        torch.randn(
            batch_size,
            1,
            NUM_HEADS,
            LOGICAL_DIM,
            dtype=torch.float16,
            device="cuda",
        )
        * 0.1
    ).to(torch.float8_e4m3fn)
    kv_source = (
        torch.randn(
            total_pages * page_size,
            LOGICAL_DIM,
            dtype=torch.float16,
            device="cuda",
        )
        * 0.1
    )
    kv_pages = kv_source.view(total_pages, page_size, LOGICAL_DIM).float()
    normalizer = (kv_pages.abs().amax(dim=-1) / 28.0).clamp(max=448.0)
    safe_normalizer = torch.where(normalizer == 0, 1.0, normalizer)
    normalized = kv_pages / safe_normalizer[..., None]
    # The inherited prototype ABI still accepts scale tensors.  Use explicit
    # one-valued placeholders so the benchmark cannot accidentally depend on
    # the normalization factors used only to generate representative raw data.
    kv_scale = torch.ones(1, dtype=torch.float32, device="cuda")
    token_sf = torch.ones_like(normalizer, dtype=torch.float8_e4m3fn)
    latent_packed, latent_raw = _pack_e3m2(normalized[..., :LATENT_DIM])
    rope_raw = normalized[..., LATENT_DIM:].to(torch.float8_e4m3fn)
    # One compact allocation, laid out as two planes. This preserves the ideal
    # 384B FP6 latent + 64B FP8 RoPE footprint without per-token padding.
    kv_mixed = torch.cat(
        [latent_packed.reshape(-1), rope_raw.view(torch.uint8).reshape(-1)]
    ).view(total_pages, page_size, LATENT_DIM * 3 // 4 + ROPE_DIM)
    # Compare against the same *raw normalized* values materialized as FP8.
    # No scale is represented in either comparison path.
    kv_dequant = torch.cat([latent_raw, rope_raw.float()], dim=-1)
    kv_fp8 = kv_dequant.to(torch.float8_e4m3fn)
    block_tables = torch.arange(total_pages, dtype=torch.int32, device="cuda").view(
        batch_size, pages_per_batch
    )
    seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device="cuda")
    return query, kv_mixed, token_sf, kv_scale, kv_fp8, block_tables, seq_lens


def make_runner(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_len: int,
    page_size: int,
    kv_cache_sf: torch.Tensor | None = None,
    kv_scale: torch.Tensor | None = None,
):
    workspace = torch.empty(256 * 1024 * 1024, dtype=torch.int8, device="cuda")
    wrapper = BatchMLADecodeCuteDSLWrapper(workspace)
    wrapper.plan(
        kv_lora_rank=LATENT_DIM,
        qk_rope_head_dim=ROPE_DIM,
        num_heads=NUM_HEADS,
        page_size=page_size,
        q_dtype=query.dtype,
        out_dtype=torch.bfloat16,
        is_var_seq=False,
        enable_pdl=False,
        kv_dtype=kv_cache.dtype,
    )
    out = torch.empty(
        query.shape[0],
        1,
        NUM_HEADS,
        LATENT_DIM,
        dtype=torch.bfloat16,
        device="cuda",
    )

    def run(q, kv, tables, lengths, output, scales, global_scale):
        wrapper.run(
            q,
            kv,
            tables,
            lengths,
            seq_len,
            1.0 / (LATENT_DIM**0.5),
            out=output,
            kv_cache_sf=scales,
            kv_scale=global_scale,
        )

    args = (
        query,
        kv_cache,
        block_tables,
        seq_lens,
        out,
        kv_cache_sf,
        kv_scale,
    )
    run(*args)
    torch.cuda.synchronize()
    return run, args, out


def benchmark_case(
    batch_size: int,
    seq_len: int,
    page_size: int,
    cold_l2_cache: bool,
    check_correctness: bool,
):
    torch.manual_seed(42)
    query, kv_packed, kv_sf, kv_scale, kv_fp8, block_tables, seq_lens = make_inputs(
        batch_size, seq_len, page_size
    )
    fp8_run, fp8_args, fp8_out = make_runner(
        query,
        kv_fp8,
        block_tables,
        seq_lens,
        seq_len,
        page_size,
    )
    raw_fp6_run, raw_fp6_args, raw_fp6_out = make_runner(
        query,
        kv_packed,
        block_tables,
        seq_lens,
        seq_len,
        page_size,
        kv_sf,
        kv_scale,
    )
    if check_correctness:
        max_abs = (raw_fp6_out.float() - fp8_out.float()).abs().max().item()
        torch.testing.assert_close(
            raw_fp6_out.float(), fp8_out.float(), atol=6e-2, rtol=0
        )
        print(f"  correctness max_abs_vs_fp8={max_abs:.6f}")

    def measure(run, args):
        samples = bench_gpu_time(
            run,
            dry_run_iters=5,
            repeat_iters=30,
            use_cuda_graph=True,
            num_iters_within_graph=10,
            input_args=args,
            cold_l2_cache=cold_l2_cache,
        )
        return float(np.median(samples))

    fp8_ms = measure(fp8_run, fp8_args)
    raw_fp6_ms = measure(raw_fp6_run, raw_fp6_args)
    print(
        f"B={batch_size:3d} S={seq_len:5d} page={page_size:3d} "
        f"cache={'cold' if cold_l2_cache else 'warm'} "
        f"FP8={fp8_ms * 1000:8.3f} us "
        f"RAWFP6={raw_fp6_ms * 1000:8.3f} us "
        f"ratio={raw_fp6_ms / fp8_ms:.3f}x"
    )


def profile_case(
    mode: str,
    batch_size: int,
    seq_len: int,
    page_size: int,
):
    """Run one warmed MLA launch inside a CUDA profiler API capture range."""
    torch.manual_seed(42)
    query, kv_packed, kv_sf, kv_scale, kv_fp8, block_tables, seq_lens = make_inputs(
        batch_size, seq_len, page_size
    )
    if mode == "fp8":
        run, run_args, _ = make_runner(
            query,
            kv_fp8,
            block_tables,
            seq_lens,
            seq_len,
            page_size,
        )
    else:
        run, run_args, _ = make_runner(
            query,
            kv_packed,
            block_tables,
            seq_lens,
            seq_len,
            page_size,
            kv_sf,
            kv_scale,
        )
    for _ in range(5):
        run(*run_args)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    run(*run_args)
    torch.cuda.cudart().cudaProfilerStop()
    torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    parser.add_argument(
        "--seq-lens", type=int, nargs="+", default=[512, 1024, 2048, 4096]
    )
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument(
        "--warm-l2",
        action="store_true",
        help="Reuse the same buffers instead of rotating them out of L2.",
    )
    parser.add_argument(
        "--profile-mode",
        choices=["fp8", "raw-fp6"],
        help="Run only the first case once inside a CUDA profiler API range.",
    )
    parser.add_argument(
        "--skip-correctness",
        action="store_true",
        help="Skip the candidate-vs-materialized-FP8 smoke check.",
    )
    args = parser.parse_args()
    if args.profile_mode is not None:
        profile_case(
            args.profile_mode,
            args.batch_sizes[0],
            args.seq_lens[0],
            args.page_size,
        )
        return
    for batch_size in args.batch_sizes:
        for seq_len in args.seq_lens:
            benchmark_case(
                batch_size,
                seq_len,
                args.page_size,
                not args.warm_l2,
                not args.skip_correctness,
            )


if __name__ == "__main__":
    main()
