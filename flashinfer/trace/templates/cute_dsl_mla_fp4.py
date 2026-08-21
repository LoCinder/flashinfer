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

"""Trace template for W512 FP4 CuTe DSL MLA decode."""

import torch

from ..template import Const, Scalar, Tensor, TraceTemplate, Var


def _unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """Decode packed E2M1 with the low nibble as the first logical value."""

    values = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
        device=packed.device,
    )
    codes = packed.view(torch.uint8).to(torch.int64)
    low = values[codes & 0x0F]
    high = values[(codes >> 4) & 0x0F]
    return torch.stack((low, high), dim=-1).flatten(-2)


@torch.no_grad()
def _cute_dsl_batch_mla_fp4_run_reference(
    q,
    kv_cache,
    block_tables,
    seq_lens,
    max_seq_len,
    softmax_scale,
    output_scale=1.0,
    out=None,
    kv_cache_sf=None,
    kv_scale=None,
    **_unused,
):
    """Materialize W512 latent values, then evaluate MLA in float32."""

    del max_seq_len
    if kv_cache.dim() == 4:
        kv_cache = kv_cache.squeeze(1)
    if kv_cache_sf.dim() == 4:
        kv_cache_sf = kv_cache_sf.squeeze(1)

    latent_dim = 512
    rope_dim = 64
    latent_packed = kv_cache[..., : latent_dim // 2]
    rope = kv_cache[..., latent_dim // 2 :].view(torch.float8_e4m3fn).float()
    token_scale = (
        kv_cache_sf.view(torch.float8_e4m3fn)
        if kv_cache_sf.dtype == torch.uint8
        else kv_cache_sf
    ).float()
    latent = _unpack_e2m1(latent_packed)
    latent = latent * token_scale * kv_scale.float().reshape(1, 1, 1)

    batch_size, q_len, num_heads, _ = q.shape
    output_dtype = out.dtype if out is not None else torch.bfloat16
    output = torch.empty(
        (batch_size, q_len, num_heads, latent_dim),
        dtype=output_dtype,
        device=q.device,
    )
    page_size = kv_cache.shape[1]
    for batch_idx in range(batch_size):
        kv_len = int(seq_lens[batch_idx].item())
        num_pages = (kv_len + page_size - 1) // page_size
        pages = block_tables[batch_idx, :num_pages].to(torch.long)
        k_latent = latent[pages].reshape(-1, latent_dim)[:kv_len]
        k_rope = rope[pages].reshape(-1, rope_dim)[:kv_len]
        q_latent = q[batch_idx, ..., :latent_dim].float()
        q_rope = q[batch_idx, ..., latent_dim:].float()
        logits = (
            torch.einsum("qhd,kd->qhk", q_latent, k_latent)
            + torch.einsum("qhd,kd->qhk", q_rope, k_rope)
        ) * float(softmax_scale)
        probabilities = torch.softmax(logits, dim=-1)
        result = torch.einsum("qhk,kd->qhd", probabilities, k_latent)
        output[batch_idx] = (result * float(output_scale)).to(output_dtype)

    if out is not None:
        out.copy_(output)
    return output


_cute_dsl_batch_mla_fp4_run_reference._trace_reference_dependencies = (_unpack_e2m1,)


cute_dsl_batch_mla_fp4_run_trace = TraceTemplate(
    op_type="mla_paged_fp4",
    name_prefix="cute_dsl_batch_mla_fp4_run",
    description=(
        "CuTe DSL MLA decode with packed E2M1 latent KV, one E4M3 scale "
        "per 512-value token, and an independent E4M3 RoPE field."
    ),
    axes={
        "batch_size": Var(),
        "q_len_per_request": Var(),
        "num_heads": Const(abbrev="h"),
        "head_dim_qk": Const(abbrev="d_qk"),
        "num_pages": Var(),
        "page_size": Const(abbrev="ps"),
        "kv_storage_dim": Const(abbrev="d_kv"),
        "kv_lora_rank": Var(description="Fixed to 512 by the FP4 wrapper."),
        "max_pages_per_seq": Var(),
        "num_scale_groups": Const(abbrev="sg"),
        "global_scale_size": Const(abbrev=""),
    },
    inputs={
        "q": Tensor(["batch_size", "q_len_per_request", "num_heads", "head_dim_qk"]),
        "kv_cache": Tensor(["num_pages", "page_size", "kv_storage_dim"]),
        "block_tables": Tensor(
            ["batch_size", "max_pages_per_seq"],
            dtype="int32",
        ),
        "seq_lens": Tensor(["batch_size"], dtype="int32"),
        "max_seq_len": Scalar("int32"),
        "softmax_scale": Scalar("float32"),
        "output_scale": Scalar("float32", optional=True),
        "out": Tensor(
            ["batch_size", "q_len_per_request", "num_heads", "kv_lora_rank"],
            optional=True,
        ),
        "kv_cache_sf": Tensor(["num_pages", "page_size", "num_scale_groups"]),
        "kv_scale": Tensor(["global_scale_size"], dtype="float32"),
    },
    outputs={
        "output": Tensor(
            ["batch_size", "q_len_per_request", "num_heads", "kv_lora_rank"],
            dtype_from="out",
            dtype="bfloat16",
        )
    },
    constraints=[
        "head_dim_qk == 576",
        "kv_storage_dim == 320",
        "kv_lora_rank == 512",
        "num_scale_groups == 1",
        "global_scale_size == 1",
    ],
    tags=[
        "status:verified",
        "stage:decode",
        "backend:cute-dsl",
        "mla",
        "fp4",
        "w512",
    ],
    reference=_cute_dsl_batch_mla_fp4_run_reference,
)


__all__ = ["cute_dsl_batch_mla_fp4_run_trace"]
