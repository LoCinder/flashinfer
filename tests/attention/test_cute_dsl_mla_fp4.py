# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for W512 per-token FP4 CuTe DSL MLA decode."""

import pytest
import torch

from flashinfer.cute_dsl import is_cute_dsl_available
from flashinfer.cute_dsl.attention import (
    BatchMLADecodeCuteDSLFP4Wrapper,
    BatchMLADecodeCuteDSLWrapper,
)
from flashinfer.utils import is_sm100a_supported, is_sm110a_supported


def _skip_if_unsupported() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    device = torch.device("cuda")
    if not (is_sm100a_supported(device) or is_sm110a_supported(device)):
        pytest.skip("W512 FP4 MLA requires SM100-SM110 (tcgen05)")
    if not is_cute_dsl_available():
        pytest.skip("CuTe DSL is not available")


@torch.no_grad()
def _make_w512_cache(
    source: torch.Tensor,
    latent_dim: int,
    rope_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack latent E2M1 and return a materialized E4M3 reference cache."""

    num_pages, page_size, _ = source.shape
    token_ids = torch.arange(
        num_pages * page_size,
        dtype=torch.int64,
        device=source.device,
    ).view(num_pages, page_size)
    actual_scale = torch.where(token_ids % 2 == 0, 0.5, 1.0)[..., None]
    global_scale = torch.tensor(
        [0.125],
        dtype=torch.float32,
        device=source.device,
    )
    token_scale = (actual_scale / global_scale).to(torch.float8_e4m3fn)
    represented_scale = token_scale.float() * global_scale

    normalized = source[..., :latent_dim].float() / represented_scale
    thresholds = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0],
        dtype=torch.float32,
        device=source.device,
    )
    magnitude_codes = torch.bucketize(normalized.abs(), thresholds)
    nibbles = magnitude_codes | ((normalized < 0).to(torch.int64) << 3)
    packed = (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).to(torch.uint8)

    magnitude_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=source.device,
    )
    latent = (
        magnitude_lut[magnitude_codes]
        * torch.where(normalized < 0, -1.0, 1.0)
        * represented_scale
    )
    rope = source[..., latent_dim : latent_dim + rope_dim].to(torch.float8_e4m3fn)
    mixed_cache = torch.cat((packed, rope.view(torch.uint8)), dim=-1).contiguous()
    reference_cache = torch.cat((latent, rope.float()), dim=-1).to(torch.float8_e4m3fn)
    return mixed_cache, token_scale, global_scale, reference_cache


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("seq_len", [128, 512, 2048])
@pytest.mark.parametrize("page_size", [32, 64, 128])
@pytest.mark.parametrize("is_var_seq", [False, True])
def test_cute_dsl_mla_decode_fp4(
    batch_size: int,
    seq_len: int,
    page_size: int,
    is_var_seq: bool,
) -> None:
    """Compare W512 FP4 against the same cache materialized as E4M3."""

    _skip_if_unsupported()
    torch.manual_seed(42)
    device = torch.device("cuda")
    num_heads = 128
    latent_dim = 512
    rope_dim = 64
    logical_dim = latent_dim + rope_dim
    pages_per_batch = (seq_len + page_size - 1) // page_size
    total_pages = batch_size * pages_per_batch + 2

    query = (
        torch.randn(
            batch_size,
            1,
            num_heads,
            logical_dim,
            dtype=torch.float16,
            device=device,
        )
        * 0.1
    ).to(torch.float8_e4m3fn)
    source = torch.randn(
        total_pages,
        page_size,
        logical_dim,
        dtype=torch.float16,
        device=device,
    )
    mixed_cache, token_scale, global_scale, reference_cache = _make_w512_cache(
        source,
        latent_dim,
        rope_dim,
    )

    logical_fp8_bytes = total_pages * page_size * logical_dim
    expected_bytes = total_pages * page_size * (latent_dim // 2 + rope_dim + 1)
    assert mixed_cache.nbytes + token_scale.nbytes == expected_bytes
    assert expected_bytes / logical_fp8_bytes < 0.558

    block_tables = torch.arange(
        batch_size * pages_per_batch,
        dtype=torch.int32,
        device=device,
    ).view(batch_size, pages_per_batch)
    if is_var_seq:
        seq_lens = torch.tensor(
            [max(1, seq_len - 1 - batch_idx * 17) for batch_idx in range(batch_size)],
            dtype=torch.int32,
            device=device,
        )
        mixed_cache = mixed_cache.unsqueeze(1)
        token_scale = token_scale.unsqueeze(1)
        reference_cache = reference_cache.unsqueeze(1)
    else:
        seq_lens = torch.full(
            (batch_size,),
            seq_len,
            dtype=torch.int32,
            device=device,
        )

    workspace = torch.empty(
        256 * 1024 * 1024,
        dtype=torch.int8,
        device=device,
    )
    fp4_wrapper = BatchMLADecodeCuteDSLFP4Wrapper(workspace)
    fp4_wrapper.plan(
        kv_lora_rank=latent_dim,
        qk_rope_head_dim=rope_dim,
        num_heads=num_heads,
        page_size=page_size,
        q_dtype=query.dtype,
        out_dtype=torch.bfloat16,
        is_var_seq=is_var_seq,
        enable_pdl=False,
        kv_dtype=torch.uint8,
    )
    fp8_wrapper = BatchMLADecodeCuteDSLWrapper(workspace)
    fp8_wrapper.plan(
        kv_lora_rank=latent_dim,
        qk_rope_head_dim=rope_dim,
        num_heads=num_heads,
        page_size=page_size,
        q_dtype=query.dtype,
        out_dtype=torch.bfloat16,
        is_var_seq=is_var_seq,
        enable_pdl=False,
    )

    max_seq_len = int(seq_lens.max().item())
    softmax_scale = 1.0 / (latent_dim**0.5)
    fp4_output = fp4_wrapper.run(
        q=query,
        kv_cache=mixed_cache,
        kv_cache_sf=token_scale,
        kv_scale=global_scale,
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len=max_seq_len,
        softmax_scale=softmax_scale,
    )
    fp8_output = fp8_wrapper.run(
        q=query,
        kv_cache=reference_cache,
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len=max_seq_len,
        softmax_scale=softmax_scale,
    )

    assert fp4_output.shape == (
        batch_size,
        1,
        num_heads,
        latent_dim,
    )
    assert fp4_output.dtype == torch.bfloat16
    assert torch.isfinite(fp4_output).all()
    torch.testing.assert_close(
        fp4_output.float(),
        fp8_output.float(),
        atol=1.5e-3,
        rtol=0,
    )
