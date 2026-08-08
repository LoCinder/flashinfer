# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Kernel-output accuracy check for W512 per-token E2M1 MLA.

The W512 candidate is compared with the original FP8 kernel fed by the same
unquantized source rounded directly to E4M3. This intentionally measures the
complete format error rather than only checking implementation equivalence.
"""

import argparse
import json
import math

import torch

from flashinfer.cute_dsl.attention import BatchMLADecodeCuteDSLWrapper


NUM_HEADS = 128
LATENT_DIM = 512
ROPE_DIM = 64
LOGICAL_DIM = LATENT_DIM + ROPE_DIM
PROXY_VOCAB_SIZE = 2048
PROXY_LOGIT_STD = 3.0
_PROXY_PROJECTIONS: dict[tuple[int, int], torch.Tensor] = {}


@torch.no_grad()
def _pack_e2m1(values: torch.Tensor) -> torch.Tensor:
    thresholds = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0],
        dtype=torch.float32,
        device=values.device,
    )
    magnitude_codes = torch.bucketize(values.abs().float(), thresholds)
    nibbles = magnitude_codes | ((values < 0).to(torch.int64) << 3)
    return (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).to(torch.uint8)


@torch.no_grad()
def _make_common(batch_size: int, seq_len: int, page_size: int, seed: int):
    torch.manual_seed(seed)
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
    kv_pages = kv_source.view(total_pages, page_size, LOGICAL_DIM)
    kv_fp8 = kv_pages.to(torch.float8_e4m3fn)
    block_tables = torch.arange(total_pages, dtype=torch.int32, device="cuda").view(
        batch_size, pages_per_batch
    )
    seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device="cuda")
    return query, kv_source, kv_pages, kv_fp8, block_tables, seq_lens


@torch.no_grad()
def make_w512_inputs(
    batch_size: int,
    seq_len: int,
    page_size: int,
    seed: int,
):
    query, _, kv_pages, kv_fp8, block_tables, seq_lens = _make_common(
        batch_size, seq_len, page_size, seed
    )
    latent = kv_pages[..., :LATENT_DIM].float()
    global_scale = torch.tensor([0.125], dtype=torch.float32, device="cuda")
    raw_scale = latent.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-12) / 6.0
    token_sf = (raw_scale / global_scale).to(torch.float8_e4m3fn)
    represented_scale = token_sf.float() * global_scale
    latent_packed = _pack_e2m1(latent / represented_scale)
    rope_fp8 = kv_pages[..., LATENT_DIM:].to(torch.float8_e4m3fn)
    kv_mixed = torch.cat((latent_packed, rope_fp8.view(torch.uint8)), dim=-1)
    return (
        query,
        kv_mixed,
        token_sf,
        global_scale,
        kv_fp8,
        block_tables,
        seq_lens,
    )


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
    wrapper.run(
        query,
        kv_cache,
        block_tables,
        seq_lens,
        seq_len,
        1.0 / (LATENT_DIM**0.5),
        out=out,
        kv_cache_sf=kv_cache_sf,
        kv_scale=kv_scale,
    )
    torch.cuda.synchronize()
    return out


@torch.no_grad()
def downstream_sensitivity_proxy(
    candidate: torch.Tensor, reference: torch.Tensor
) -> dict[str, float]:
    """Measure output drift after a fixed synthetic downstream projection.

    This is deliberately a lightweight sensitivity proxy, not model perplexity:
    it does not use model weights, a tokenizer, or autoregressive feedback.  The
    projection is fixed across modes/runs, and its logits are calibrated from
    the reference output to avoid reporting agreement for an artificially flat
    distribution.
    """
    candidate_flat = candidate.flatten(start_dim=1).to(torch.bfloat16)
    reference_flat = reference.flatten(start_dim=1).to(torch.bfloat16)
    input_dim = reference_flat.shape[-1]
    projection_key = (input_dim, PROXY_VOCAB_SIZE)
    projection = _PROXY_PROJECTIONS.get(projection_key)
    if projection is None:
        generator = torch.Generator(device=reference.device)
        generator.manual_seed(20260808)
        projection = torch.randn(
            input_dim,
            PROXY_VOCAB_SIZE,
            dtype=torch.bfloat16,
            device=reference.device,
            generator=generator,
        )
        projection.mul_(1.0 / math.sqrt(input_dim))
        _PROXY_PROJECTIONS[projection_key] = projection

    reference_logits = (reference_flat @ projection).float()
    candidate_logits = (candidate_flat @ projection).float()
    logit_scale = PROXY_LOGIT_STD / reference_logits.std(
        dim=-1, unbiased=False, keepdim=True
    ).clamp_min(1.0e-6)
    reference_logits *= logit_scale
    candidate_logits *= logit_scale

    reference_log_probs = torch.log_softmax(reference_logits, dim=-1)
    candidate_log_probs = torch.log_softmax(candidate_logits, dim=-1)
    reference_probs = reference_log_probs.exp()
    reference_top1 = reference_logits.argmax(dim=-1)
    candidate_top1 = candidate_logits.argmax(dim=-1)
    reference_top5 = reference_logits.topk(5, dim=-1).indices
    candidate_top5 = candidate_logits.topk(5, dim=-1).indices
    top5_overlap = (candidate_top5.unsqueeze(-1) == reference_top5.unsqueeze(-2)).any(
        dim=-1
    ).float().sum(dim=-1) / 5.0
    reference_argmax_nll = -reference_log_probs.gather(
        -1, reference_top1.unsqueeze(-1)
    ).squeeze(-1)
    candidate_argmax_nll = -candidate_log_probs.gather(
        -1, reference_top1.unsqueeze(-1)
    ).squeeze(-1)
    kl = (reference_probs * (reference_log_probs - candidate_log_probs)).sum(dim=-1)
    return {
        "proxy_logit_cosine": torch.nn.functional.cosine_similarity(
            candidate_logits, reference_logits, dim=-1
        )
        .mean()
        .item(),
        "proxy_top1_agreement": (candidate_top1 == reference_top1)
        .float()
        .mean()
        .item(),
        "proxy_top5_overlap": top5_overlap.mean().item(),
        "proxy_kl_ref_to_candidate": kl.mean().item(),
        "proxy_distribution_ppl_ratio": torch.exp(kl.mean()).item(),
        "proxy_ref_argmax_nll": reference_argmax_nll.mean().item(),
        "proxy_candidate_argmax_nll": candidate_argmax_nll.mean().item(),
        "proxy_argmax_ppl_ratio": torch.exp(
            candidate_argmax_nll.mean() - reference_argmax_nll.mean()
        ).item(),
    }


@torch.no_grad()
def run_case(
    batch_size: int,
    seq_len: int,
    page_size: int,
    seed: int,
    proxy_logits: bool,
):
    inputs = make_w512_inputs(batch_size, seq_len, page_size, seed)
    query, kv_candidate, kv_sf, kv_scale, kv_fp8, block_tables, seq_lens = inputs
    reference = make_runner(
        query, kv_fp8, block_tables, seq_lens, seq_len, page_size
    ).float()
    candidate = make_runner(
        query,
        kv_candidate,
        block_tables,
        seq_lens,
        seq_len,
        page_size,
        kv_sf,
        kv_scale,
    ).float()
    error = candidate - reference
    metrics = {
        "mode": "w512",
        "scale_quant": "e4m3-w512",
        "batch": batch_size,
        "seq_len": seq_len,
        "seed": seed,
        "cosine": torch.nn.functional.cosine_similarity(
            candidate.flatten(), reference.flatten(), dim=0
        ).item(),
        "relative_l2": (error.norm() / reference.norm()).item(),
        "mae": error.abs().mean().item(),
        "max_abs": error.abs().max().item(),
        "norm_ratio": (candidate.norm() / reference.norm()).item(),
    }
    if proxy_logits:
        metrics.update(downstream_sensitivity_proxy(candidate, reference))
    print(json.dumps(metrics, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=(1, 8))
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--seeds", type=int, nargs="+", default=(41, 42, 43))
    parser.add_argument(
        "--proxy-logits",
        action="store_true",
        help=(
            "Also run a fixed synthetic output projection and report token/logit "
            "sensitivity metrics. This is not language-model perplexity."
        ),
    )
    args = parser.parse_args()
    for batch_size in args.batch_sizes:
        for seed in args.seeds:
            run_case(
                batch_size,
                args.seq_len,
                args.page_size,
                seed,
                args.proxy_logits,
            )


if __name__ == "__main__":
    main()
