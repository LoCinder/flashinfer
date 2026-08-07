# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Benchmark the raw-E2M1 mixed-MMA ceiling against dense FP8 MLA decode.

The ``fp8`` mode materializes the block-scaled NVFP4 input as E4M3.  The
experimental ``nvfp4-kv`` mode instead treats the payload as unscaled E2M1,
ignores all scale tensors, and feeds latent K/V directly to F8F6F4 MMA.  Its
64-d RoPE K load is also omitted because the 2-SM K-major F4 path requires
K to be a multiple of 128.  Consequently its output has no numerical meaning;
the benchmark is only valid with ``--skip-correctness``.
"""

import argparse

import numpy as np
import torch

import flashinfer
from flashinfer.cute_dsl.attention import BatchMLADecodeCuteDSLWrapper
from flashinfer.testing import bench_gpu_time


NUM_HEADS = 128
LATENT_DIM = 512
ROPE_DIM = 64
LOGICAL_DIM = LATENT_DIM + ROPE_DIM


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
    kv_scale = torch.tensor([0.0037], dtype=torch.float32, device="cuda")
    kv_packed, kv_sf = flashinfer.nvfp4_kv_quantize(kv_source, kv_scale)
    kv_fp8 = flashinfer.nvfp4_kv_dequantize(
        kv_packed,
        kv_sf,
        kv_scale,
        output_dtype=torch.float16,
    ).to(torch.float8_e4m3fn)
    kv_packed = kv_packed.view(total_pages, page_size, LOGICAL_DIM // 2)
    kv_sf = kv_sf.view(total_pages, page_size, LOGICAL_DIM // 16)
    kv_fp8 = kv_fp8.view(total_pages, page_size, LOGICAL_DIM)
    block_tables = torch.arange(total_pages, dtype=torch.int32, device="cuda").view(
        batch_size, pages_per_batch
    )
    seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device="cuda")
    return query, kv_packed, kv_sf, kv_scale, kv_fp8, block_tables, seq_lens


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
    nvfp4_run, nvfp4_args, nvfp4_out = make_runner(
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
        raise ValueError(
            "raw-E2M1 ceiling output is intentionally invalid; "
            "pass --skip-correctness"
        )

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
    nvfp4_ms = measure(nvfp4_run, nvfp4_args)
    print(
        f"B={batch_size:3d} S={seq_len:5d} page={page_size:3d} "
        f"cache={'cold' if cold_l2_cache else 'warm'} "
        f"FP8={fp8_ms * 1000:8.3f} us "
        f"NVFP4={nvfp4_ms * 1000:8.3f} us "
        f"ratio={nvfp4_ms / fp8_ms:.3f}x"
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
        choices=["fp8", "nvfp4-kv"],
        help="Run only the first case once inside a CUDA profiler API range.",
    )
    parser.add_argument(
        "--skip-correctness",
        action="store_true",
        help="Performance-ceiling mode for raw E2M1 mixed MMA.",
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
