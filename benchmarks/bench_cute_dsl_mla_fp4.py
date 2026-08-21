# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Benchmark W512 per-token FP4 KV against dense FP8 MLA decode.

Each token has one E4M3 scale for all 512 latent dimensions. QK applies the
complete reconstruction scale before adding RoPE, and PV absorbs that same
scale into P. K-RoPE remains independent E4M3.
"""

import argparse

import numpy as np
import torch

from flashinfer.cute_dsl.attention import (
    BatchMLADecodeCuteDSLFP4Wrapper,
    BatchMLADecodeCuteDSLWrapper,
)
from flashinfer.testing import bench_gpu_time


NUM_HEADS = 128
LATENT_DIM = 512
ROPE_DIM = 64
LOGICAL_DIM = LATENT_DIM + ROPE_DIM
SCALE_GROUP_WIDTH = 512
NUM_SCALE_GROUPS = LATENT_DIM // SCALE_GROUP_WIDTH


@torch.no_grad()
def _pack_e2m1(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    thresholds = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0],
        dtype=torch.float32,
        device=values.device,
    )
    magnitude_codes = torch.bucketize(values.abs().float(), thresholds)
    nibbles = magnitude_codes | ((values < 0).to(torch.int64) << 3)
    packed = (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).to(torch.uint8)
    magnitude_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=values.device,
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
        * 1.0
    )
    kv_pages = kv_source.view(total_pages, page_size, LOGICAL_DIM).float()
    token_ids = torch.arange(
        total_pages * page_size, dtype=torch.int64, device="cuda"
    ).view(total_pages, page_size)
    # Deliberately nonuniform across tokens. Powers of two keep
    # the materialized-FP8 reference exact enough to expose indexing/layout
    # bugs rather than ordinary scale-rounding noise.
    actual_scale = torch.where(token_ids % 2 == 0, 0.5, 1.0)[..., None]
    kv_scale = torch.tensor([0.125], dtype=torch.float32, device="cuda")
    token_sf = (actual_scale / kv_scale).to(torch.float8_e4m3fn)
    latent_groups = kv_pages[..., :LATENT_DIM].view(
        total_pages, page_size, NUM_SCALE_GROUPS, SCALE_GROUP_WIDTH
    )
    normalized_groups = latent_groups / (token_sf.float()[..., None] * kv_scale)
    latent_packed_groups, latent_raw_groups = _pack_e2m1(normalized_groups)
    latent_packed = latent_packed_groups.reshape(
        total_pages, page_size, LATENT_DIM // 2
    )
    latent_raw = latent_raw_groups * token_sf.float()[..., None] * kv_scale
    latent_raw = latent_raw.reshape(total_pages, page_size, LATENT_DIM)
    rope_raw = kv_pages[..., LATENT_DIM:].to(torch.float8_e4m3fn)
    kv_mixed = torch.cat([latent_packed, rope_raw.view(torch.uint8)], dim=-1)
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
    wrapper = (
        BatchMLADecodeCuteDSLFP4Wrapper(workspace)
        if kv_cache_sf is not None
        else BatchMLADecodeCuteDSLWrapper(workspace)
    )
    plan_args = dict(
        kv_lora_rank=LATENT_DIM,
        qk_rope_head_dim=ROPE_DIM,
        num_heads=NUM_HEADS,
        page_size=page_size,
        q_dtype=query.dtype,
        out_dtype=torch.bfloat16,
        is_var_seq=False,
        enable_pdl=False,
    )
    if kv_cache_sf is not None:
        plan_args["kv_dtype"] = torch.uint8
    wrapper.plan(**plan_args)
    out = torch.empty(
        query.shape[0],
        1,
        NUM_HEADS,
        LATENT_DIM,
        dtype=torch.bfloat16,
        device="cuda",
    )

    def run(q, kv, tables, lengths, output, scales, global_scale):
        run_args = dict(
            q=q,
            kv_cache=kv,
            block_tables=tables,
            seq_lens=lengths,
            max_seq_len=seq_len,
            softmax_scale=1.0 / (LATENT_DIM**0.5),
            out=output,
        )
        if scales is not None:
            run_args["kv_cache_sf"] = scales
            run_args["kv_scale"] = global_scale
        wrapper.run(**run_args)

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
    fp4_run, fp4_args, fp4_out = make_runner(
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
        candidate = fp4_out.float()
        reference = fp8_out.float()
        max_abs = (candidate - reference).abs().max().item()
        cosine = torch.nn.functional.cosine_similarity(
            candidate.flatten(), reference.flatten(), dim=0
        ).item()
        print(f"  correctness cosine_vs_fp8={cosine:.8f} max_abs_vs_fp8={max_abs:.6f}")
        if cosine < 0.98:
            raise AssertionError(f"W512 correctness cosine too low: {cosine:.8f}")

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
    fp4_ms = measure(fp4_run, fp4_args)
    print(
        f"B={batch_size:3d} S={seq_len:5d} page={page_size:3d} "
        f"cache={'cold' if cold_l2_cache else 'warm'} "
        f"FP8={fp8_ms * 1000:8.3f} us "
        f"W512={fp4_ms * 1000:8.3f} us "
        f"ratio={fp4_ms / fp8_ms:.3f}x"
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
        choices=["fp8", "fp4-kv"],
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
