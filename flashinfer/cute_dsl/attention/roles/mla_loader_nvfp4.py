# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Loader roles for FP8-query MLA with a packed NVFP4 KV cache.

The persistent cache contains only E2M1 values (two per byte) and one E4M3
scale per 16 logical values.  K and V warp groups vector-load sixteen E2M1
values at a time, apply the block/global scales in registers, round once to
E4M3, and publish the original dense-FP8 SMEM operands to tcgen05.
"""

from types import SimpleNamespace

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
from cutlass.pipeline import PipelineProducer

from ..mla_config import MLAConfig
from ..scheduler.mla_persistent import (
    MLAStaticTileSchedulerParams,
    create_mla_static_tile_scheduler,
)


class MLANVFP4LoaderQRole:
    """TMA-load the FP8 query once per scheduled work tile."""

    def __init__(self, config: MLAConfig):
        self.config = config
        self.mma_qk_tiler = config.mma_qk_tiler
        self.mma_qk_rope_tiler = config.mma_qk_rope_tiler
        self.iterations_qk_latent = config.iterations_qk_latent
        self.iterations_qk_rope = config.iterations_qk_rope
        self.is_var_split_kv = config.is_var_split_kv

    @cute.jit
    def _get_k_tile_count(
        self,
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        block_split_kvs: cute.Tensor,
        blk_coord: cute.Coord,
    ) -> cutlass.Int32:
        K = cache_seqs[blk_coord[2]]
        if cutlass.const_expr(self.is_var_split_kv):
            split_kv = block_split_kvs[blk_coord[2]]
        k_tile_total = cute.ceil_div(K, self.mma_qk_tiler[1])
        k_tile_per_cta = cute.ceil_div(k_tile_total, split_kv)
        k_index = blk_coord[3] * k_tile_per_cta
        return max(0, min(k_tile_total, k_index + k_tile_per_cta) - k_index)

    @cute.jit
    def _setup_partitions(
        self,
        q_params: SimpleNamespace,
        blk_coord: cute.Coord,
    ):
        q_tiler_mk = cute.select(self.mma_qk_tiler, mode=[0, 2])
        gQL = cute.flat_divide(q_params.mQL, q_tiler_mk)
        q_rope_tiler_mk = cute.select(self.mma_qk_rope_tiler, mode=[0, 2])
        gQR = cute.flat_divide(q_params.mQR, q_rope_tiler_mk)

        thr_mma = q_params.tiled_mma_qk.get_slice(
            blk_coord[0] % cute.size(q_params.tiled_mma_qk.thr_id)
        )
        tSgQL = thr_mma.partition_A(gQL)
        tSgQR = thr_mma.partition_A(gQR)

        tQsQ, tQLgQL_mkl = cpasync.tma_partition(
            q_params.tma_atom_q_latent,
            0,
            cute.make_layout(1),
            cute.group_modes(q_params.sQ, 0, 3),
            cute.group_modes(tSgQL, 0, 3),
        )
        tQsQ_rope, tQRgQR_mkl = cpasync.tma_partition(
            q_params.tma_atom_q_rope,
            0,
            cute.make_layout(1),
            cute.group_modes(q_params.sQ_rope, 0, 3),
            cute.group_modes(tSgQR, 0, 3),
        )
        return (
            tQsQ,
            tQsQ_rope,
            tQLgQL_mkl[None, None, None, blk_coord[1], blk_coord[2]],
            tQRgQR_mkl[None, None, None, blk_coord[1], blk_coord[2]],
        )

    @cute.jit
    def load_one_work_tile(
        self,
        q_params: SimpleNamespace,
        blk_coord: cute.Coord,
        load_q_producer: PipelineProducer,
    ):
        q_handle = load_q_producer.acquire_and_advance()
        self.copy_one_work_tile(q_params, blk_coord, q_handle)

    @cute.jit
    def copy_one_work_tile(
        self,
        q_params: SimpleNamespace,
        blk_coord: cute.Coord,
        q_handle,
    ):
        tQsQ, tQsQ_rope, tQLgQL, tQRgQR = self._setup_partitions(q_params, blk_coord)
        for i in cutlass.range_constexpr(self.iterations_qk_latent):
            cute.copy(
                q_params.tma_atom_q_latent,
                tQLgQL[None, 0, i],
                tQsQ[None, (i, 0)],
                tma_bar_ptr=q_handle.barrier,
            )
        for i in cutlass.range_constexpr(self.iterations_qk_rope):
            cute.copy(
                q_params.tma_atom_q_rope,
                tQRgQR[None, 0, i],
                tQsQ_rope[None, i],
                tma_bar_ptr=q_handle.barrier,
            )

    @cute.jit
    def run(
        self,
        q_params: SimpleNamespace,
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        block_split_kvs: cute.Tensor,
        load_q_producer: PipelineProducer,
        tile_sched_params: MLAStaticTileSchedulerParams,
    ):
        tile_sched = create_mla_static_tile_scheduler(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()
        while work_tile.is_valid_tile:
            blk_coord = work_tile.tile_idx
            k_tile_count = self._get_k_tile_count(
                split_kv, cache_seqs, block_split_kvs, blk_coord
            )
            if k_tile_count > 0:
                self.load_one_work_tile(q_params, blk_coord, load_q_producer)

            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()

        load_q_producer.tail()


class _MLANVFP4DequantBase:
    """Shared scheduler helpers for the K and V expansion roles."""

    # Group four adjacent NVFP4 blocks in the normal 32-byte packed load.
    # Each block is still dequantized and stored independently so the
    # original 16-byte FP8 operand swizzle is preserved.
    block_size = 16
    load_size = 64
    blocks_per_load = load_size // block_size
    # Split the 64-value RoPE row across two lanes.  The K group otherwise
    # leaves half of its 128 threads idle during the final RoPE expansion.
    rope_load_size = 32
    rope_blocks_per_load = rope_load_size // block_size

    def __init__(self, config: MLAConfig, warp_ids: tuple[int, ...]):
        self.config = config
        self.mma_qk_tiler = config.mma_qk_tiler
        self.page_size = config.page_size
        self.is_var_split_kv = config.is_var_split_kv
        self.warp_ids = warp_ids
        self.num_threads = len(warp_ids) * 32
        self.first_thread = warp_ids[0] * 32

    @cute.jit
    def _get_k_tile_count(
        self,
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        block_split_kvs: cute.Tensor,
        blk_coord: cute.Coord,
    ) -> tuple[cutlass.Int32, cutlass.Int32]:
        K = cache_seqs[blk_coord[2]]
        if cutlass.const_expr(self.is_var_split_kv):
            split_kv = block_split_kvs[blk_coord[2]]
        k_tile_total = cute.ceil_div(K, self.mma_qk_tiler[1])
        k_tile_per_cta = cute.ceil_div(k_tile_total, split_kv)
        k_index = blk_coord[3] * k_tile_per_cta
        k_tile_count = max(0, min(k_tile_total, k_index + k_tile_per_cta) - k_index)
        return k_index, k_tile_count

    @cute.jit
    def _load_fp4_vector(self, row: cute.Tensor, vector_idx: cutlass.Int32):
        fp4_ptr = row.iterator + vector_idx * self.load_size
        byte_ptr = cute.make_ptr(
            cutlass.Uint8,
            fp4_ptr.toint(),
            row.memspace,
            assumed_align=32,
        )
        src = cute.make_tensor(
            byte_ptr,
            cute.make_layout(self.load_size // 2),
        )
        regs = cute.make_rmem_tensor(
            cute.make_layout(self.load_size),
            cutlass.Float4E2M1FN,
        )
        byte_regs = cute.make_tensor(
            cute.recast_ptr(
                regs.iterator,
                dtype=cutlass.Uint8,
            ),
            cute.make_layout(self.load_size // 2),
        )
        cute.autovec_copy(src, byte_regs)
        return regs

    @cute.jit
    def _load_fp4_rope_vector(self, row: cute.Tensor, vector_idx: cutlass.Int32):
        fp4_ptr = row.iterator + vector_idx * self.rope_load_size
        byte_ptr = cute.make_ptr(
            cutlass.Uint8,
            fp4_ptr.toint(),
            row.memspace,
            assumed_align=self.rope_load_size // 2,
        )
        src = cute.make_tensor(
            byte_ptr,
            cute.make_layout(self.rope_load_size // 2),
        )
        regs = cute.make_rmem_tensor(
            cute.make_layout(self.rope_load_size),
            cutlass.Float4E2M1FN,
        )
        byte_regs = cute.make_tensor(
            cute.recast_ptr(
                regs.iterator,
                dtype=cutlass.Uint8,
            ),
            cute.make_layout(self.rope_load_size // 2),
        )
        cute.autovec_copy(src, byte_regs)
        return regs

    @cute.jit
    def _load_scale_vector(
        self,
        row: cute.Tensor,
        scale_idx: cutlass.Int32,
        num_scales: cutlass.Constexpr[int],
    ):
        """Load all scales for one packed vector with one vector transaction."""
        scale_ptr = row.iterator + scale_idx
        byte_ptr = cute.make_ptr(
            cutlass.Uint8,
            scale_ptr.toint(),
            row.memspace,
            # A scale row is 36 bytes (32 latent + 4 RoPE), so adjacent
            # token rows are only four-byte aligned even when this vector
            # contains eight scales.
            assumed_align=min(num_scales, 4),
        )
        src = cute.make_tensor(byte_ptr, cute.make_layout(num_scales))
        regs = cute.make_rmem_tensor(
            cute.make_layout(num_scales),
            cutlass.Float8E4M3FN,
        )
        byte_regs = cute.make_tensor(
            cute.recast_ptr(
                regs.iterator,
                dtype=cutlass.Uint8,
            ),
            cute.make_layout(num_scales),
        )
        cute.autovec_copy(src, byte_regs)
        return regs

    @cute.jit
    def _store_fp8_vector(
        self,
        smem: cute.Tensor,
        coord: cute.Coord,
        values: cute.Tensor,
    ):
        """Store one aligned NVFP4 block through the operand's SMEM swizzle."""
        offset = cute.crd2idx(coord, smem.layout)
        dst = cute.make_tensor(
            smem.iterator + offset,
            cute.make_layout(self.block_size),
        )
        cute.autovec_copy(values, dst)

    @cute.jit
    def _dequantize(
        self,
        packed: cute.Tensor,
        scale: cutlass.Float8E4M3FN,
        global_scale: cutlass.Float16,
    ):
        values = packed.load().to(cutlass.Float16)
        combined_scale = scale.to(cutlass.Float16) * global_scale
        result = cute.make_rmem_tensor(
            cute.make_layout(self.block_size), cutlass.Float8E4M3FN
        )
        result.store((values * combined_scale).to(cutlass.Float8E4M3FN))
        return result


class MLANVFP4DequantKRole(_MLANVFP4DequantBase):
    """Expand the CTA-local 64x(512+64) K tile into FP8 SMEM."""

    def __init__(self, config: MLAConfig, warp_ids: tuple[int, ...]):
        super().__init__(config, warp_ids)
        # The 64-token specialization benefits from fewer, wider K loads;
        # the 128-token path spills less with the base 64-element vector.
        self.load_size = 128 if config.mma_qk_tiler[1] == 64 else 64
        self.blocks_per_load = self.load_size // self.block_size
        self.latent_dim = config.latent_dim
        self.rope_dim = config.rope_dim
        self.cta_tokens = config.mma_qk_tiler[1] // config.cluster_shape_mnk[0]
        self.latent_vectors = self.latent_dim // self.load_size
        self.rope_vectors = self.rope_dim // self.rope_load_size
        self.latent_total_vectors = self.cta_tokens * self.latent_vectors
        self.rope_total_vectors = self.cta_tokens * self.rope_vectors
        self.latent_iterations = (
            self.latent_total_vectors + self.num_threads - 1
        ) // self.num_threads
        self.rope_iterations = (
            self.rope_total_vectors + self.num_threads - 1
        ) // self.num_threads
        self.use_paired_latent_loads = (
            config.mma_qk_tiler[1] == 128 and config.page_size == 64
        )
        if self.use_paired_latent_loads:
            self.paired_latent_iterations = self.latent_total_vectors // (
                2 * self.num_threads
            )
            self.latent_tail_start = (
                self.paired_latent_iterations * 2 * self.num_threads
            )
            latent_tail_vectors = self.latent_total_vectors - self.latent_tail_start
            self.latent_iterations = (
                latent_tail_vectors + self.num_threads - 1
            ) // self.num_threads
        else:
            self.paired_latent_iterations = 0
            self.latent_tail_start = 0

    @cute.jit
    def _expand_latent_pairs(
        self,
        params: SimpleNamespace,
        physical_page: cutlass.Int32,
        token_base: cutlass.Uint32,
        stage: cutlass.Int32,
        local_tid: cutlass.Uint32,
        global_scale: cutlass.Float16,
    ):
        """Issue two independent packed/scales loads before either dequantizes."""
        token_step = self.num_threads // self.latent_vectors
        for i in cutlass.range(self.paired_latent_iterations, unroll=1):
            linear_vec = local_tid + cutlass.Uint32(i * self.num_threads * 2)
            token_0 = linear_vec // self.latent_vectors
            vector_in_token = linear_vec - token_0 * self.latent_vectors
            token_1 = token_0 + token_step
            token_in_page_0 = token_base + token_0
            token_in_page_1 = token_base + token_1

            packed_0 = self._load_fp4_vector(
                params.mCL[token_in_page_0, None, physical_page],
                vector_in_token,
            )
            packed_1 = self._load_fp4_vector(
                params.mCL[token_in_page_1, None, physical_page],
                vector_in_token,
            )
            scale_idx = vector_in_token * self.blocks_per_load
            scales_0 = self._load_scale_vector(
                params.mCLSF[token_in_page_0, None, physical_page],
                scale_idx,
                self.blocks_per_load,
            )
            scales_1 = self._load_scale_vector(
                params.mCLSF[token_in_page_1, None, physical_page],
                scale_idx,
                self.blocks_per_load,
            )
            packed_blocks_0 = cute.logical_divide(
                packed_0, cute.make_layout(self.block_size)
            )
            packed_blocks_1 = cute.logical_divide(
                packed_1, cute.make_layout(self.block_size)
            )
            dim = vector_in_token * self.load_size
            for block in cutlass.range_constexpr(self.blocks_per_load):
                values_0 = self._dequantize(
                    packed_blocks_0[None, block],
                    scales_0[block],
                    global_scale,
                )
                values_1 = self._dequantize(
                    packed_blocks_1[None, block],
                    scales_1[block],
                    global_scale,
                )
                block_global_dim = dim + block * self.block_size
                block_q_stage = block_global_dim // self.mma_qk_tiler[2]
                block_dim = block_global_dim - block_q_stage * self.mma_qk_tiler[2]
                self._store_fp8_vector(
                    params.sKC,
                    (
                        (token_0, block_dim % 32),
                        0,
                        block_dim // 32,
                        (block_q_stage, stage),
                    ),
                    values_0,
                )
                self._store_fp8_vector(
                    params.sKC,
                    (
                        (token_1, block_dim % 32),
                        0,
                        block_dim // 32,
                        (block_q_stage, stage),
                    ),
                    values_1,
                )

    @cute.jit
    def _expand_one_tile(
        self,
        params: SimpleNamespace,
        page_table: cute.Tensor,
        k_index: cutlass.Int32,
        cta_rank: cutlass.Int32,
        stage: cutlass.Int32,
        local_tid: cutlass.Uint32,
        global_scale: cutlass.Float16,
    ):
        seq_base = cutlass.Uint32(
            k_index * self.mma_qk_tiler[1] + cta_rank * self.cta_tokens
        )
        if cutlass.const_expr(self.page_size >= self.cta_tokens):
            page_slot = seq_base // self.page_size
            token_base = seq_base - page_slot * self.page_size
            physical_page = page_table[page_slot]
        elif cutlass.const_expr(self.page_size * 2 == self.cta_tokens):
            page_slot = seq_base // self.page_size
            physical_page_0 = page_table[page_slot]
            physical_page_1 = page_table[page_slot + 1]

        if cutlass.const_expr(self.use_paired_latent_loads):
            self._expand_latent_pairs(
                params,
                physical_page,
                token_base,
                stage,
                local_tid,
                global_scale,
            )

        # Keep latent and RoPE in separate power-of-two-shaped loops.  The
        # combined 36-vectors-per-token indexing otherwise lowers to a signed
        # integer division and a data-dependent branch for every NVFP4 block.
        for i in cutlass.range(self.latent_iterations, unroll=1):
            linear_vec = (
                cutlass.Uint32(self.latent_tail_start)
                + local_tid
                + cutlass.Uint32(i * self.num_threads)
            )
            if linear_vec < self.latent_total_vectors:
                token = linear_vec // self.latent_vectors
                vector_in_token = linear_vec - token * self.latent_vectors
                if cutlass.const_expr(self.page_size * 2 == self.cta_tokens):
                    token_in_page = token % self.page_size
                    token_physical_page = physical_page_0
                    if token >= self.page_size:
                        token_physical_page = physical_page_1
                elif cutlass.const_expr(self.page_size < self.cta_tokens):
                    seq_offset = seq_base + token
                    token_page_slot = seq_offset // self.page_size
                    token_in_page = seq_offset - token_page_slot * self.page_size
                    token_physical_page = page_table[token_page_slot]
                else:
                    token_in_page = token_base + token
                    token_physical_page = physical_page

                dim = vector_in_token * self.load_size
                packed = self._load_fp4_vector(
                    params.mCL[token_in_page, None, token_physical_page],
                    vector_in_token,
                )
                packed_blocks = cute.logical_divide(
                    packed, cute.make_layout(self.block_size)
                )
                scale_idx = vector_in_token * self.blocks_per_load
                scales = self._load_scale_vector(
                    params.mCLSF[token_in_page, None, token_physical_page],
                    scale_idx,
                    self.blocks_per_load,
                )
                for block in cutlass.range_constexpr(self.blocks_per_load):
                    values = self._dequantize(
                        packed_blocks[None, block],
                        scales[block],
                        global_scale,
                    )
                    block_global_dim = dim + block * self.block_size
                    block_q_stage = block_global_dim // self.mma_qk_tiler[2]
                    block_dim = block_global_dim - block_q_stage * self.mma_qk_tiler[2]
                    self._store_fp8_vector(
                        params.sKC,
                        (
                            (token, block_dim % 32),
                            0,
                            block_dim // 32,
                            (block_q_stage, stage),
                        ),
                        values,
                    )

        for i in cutlass.range(self.rope_iterations, unroll=1):
            linear_vec = local_tid + cutlass.Uint32(i * self.num_threads)
            if linear_vec < self.rope_total_vectors:
                token = linear_vec // self.rope_vectors
                rope_vector = linear_vec - token * self.rope_vectors
                if cutlass.const_expr(self.page_size * 2 == self.cta_tokens):
                    token_in_page = token % self.page_size
                    token_physical_page = physical_page_0
                    if token >= self.page_size:
                        token_physical_page = physical_page_1
                elif cutlass.const_expr(self.page_size < self.cta_tokens):
                    seq_offset = seq_base + token
                    token_page_slot = seq_offset // self.page_size
                    token_in_page = seq_offset - token_page_slot * self.page_size
                    token_physical_page = page_table[token_page_slot]
                else:
                    token_in_page = token_base + token
                    token_physical_page = physical_page
                dim = rope_vector * self.rope_load_size
                packed = self._load_fp4_rope_vector(
                    params.mKR[token_in_page, None, token_physical_page],
                    rope_vector,
                )
                packed_blocks = cute.logical_divide(
                    packed, cute.make_layout(self.block_size)
                )
                scale_idx = rope_vector * self.rope_blocks_per_load
                scales = self._load_scale_vector(
                    params.mKRSF[token_in_page, None, token_physical_page],
                    scale_idx,
                    self.rope_blocks_per_load,
                )
                for block in cutlass.range_constexpr(self.rope_blocks_per_load):
                    values = self._dequantize(
                        packed_blocks[None, block],
                        scales[block],
                        global_scale,
                    )
                    block_dim = dim + block * self.block_size
                    self._store_fp8_vector(
                        params.sKC_rope,
                        (
                            (token, block_dim % 32),
                            0,
                            block_dim // 32,
                            stage,
                        ),
                        values,
                    )

    @cute.jit
    def run(
        self,
        params: SimpleNamespace,
        mPT: cute.Tensor,
        mKVScale: cute.Tensor,
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        block_split_kvs: cute.Tensor,
        load_k_producer: PipelineProducer,
        tile_sched_params: MLAStaticTileSchedulerParams,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        local_tid = cutlass.Uint32(tidx - self.first_thread)
        global_scale = cutlass.Float16(mKVScale[0])
        tile_sched = create_mla_static_tile_scheduler(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()
        while work_tile.is_valid_tile:
            blk_coord = work_tile.tile_idx
            page_table = mPT[None, blk_coord[2]]
            k_index, k_tile_count = self._get_k_tile_count(
                split_kv, cache_seqs, block_split_kvs, blk_coord
            )
            while k_tile_count > 0:
                handle = load_k_producer.acquire_and_advance()
                self._expand_one_tile(
                    params,
                    page_table,
                    k_index,
                    blk_coord[0],
                    handle.index,
                    local_tid,
                    global_scale,
                )
                cute.arch.fence_view_async_shared()
                handle.commit()
                k_index += 1
                k_tile_count -= 1

            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()

        load_k_producer.tail()


class MLANVFP4DequantVRole(_MLANVFP4DequantBase):
    """Expand the CTA-local 128x256 V tile into FP8 SMEM."""

    def __init__(
        self,
        config: MLAConfig,
        warp_ids: tuple[int, ...],
        q_loader: MLANVFP4LoaderQRole,
    ):
        super().__init__(config, warp_ids)
        self.q_loader = q_loader
        self.latent_dim = config.latent_dim
        self.cta_dims = config.latent_dim // config.cluster_shape_mnk[0]
        self.dims_per_acc_stage = config.mma_pv_tiler[1] // config.cluster_shape_mnk[0]
        self.tile_tokens = config.mma_qk_tiler[1]
        self.tokens_per_p_stage = config.mma_pv_tiler[2]
        self.vectors_per_token = self.cta_dims // self.load_size
        self.total_vectors = self.tile_tokens * self.vectors_per_token
        self.iterations = (
            self.total_vectors + self.num_threads - 1
        ) // self.num_threads
        self.use_paired_loads = self.tile_tokens == 128 and config.page_size == 64
        if self.use_paired_loads:
            self.paired_iterations = self.total_vectors // (2 * self.num_threads)
            self.tail_start = self.paired_iterations * 2 * self.num_threads
            tail_vectors = self.total_vectors - self.tail_start
            self.iterations = (tail_vectors + self.num_threads - 1) // self.num_threads
        else:
            self.paired_iterations = 0
            self.tail_start = 0

    @cute.jit
    def _logical_local_tid(self, tidx: cutlass.Uint32):
        """Keep the shared Q/V warp out of the partial V tail iteration."""
        local_tid = cutlass.Uint32(tidx - self.first_thread)
        if local_tid < 32:
            local_tid += cutlass.Uint32(self.num_threads - 32)
        else:
            local_tid -= 32
        return local_tid

    @cute.jit
    def _expand_pairs(
        self,
        params: SimpleNamespace,
        physical_page_0: cutlass.Int32,
        physical_page_1: cutlass.Int32,
        cta_rank: cutlass.Int32,
        stage: cutlass.Int32,
        local_tid: cutlass.Uint32,
        global_scale: cutlass.Float16,
    ):
        """Overlap two V packed/scales reads before converting either vector."""
        token_step = self.num_threads // self.vectors_per_token
        for i in cutlass.range(self.paired_iterations, unroll=1):
            linear_vec = local_tid + cutlass.Uint32(i * self.num_threads * 2)
            token_0 = linear_vec // self.vectors_per_token
            vector_in_token = linear_vec - token_0 * self.vectors_per_token
            token_1 = token_0 + token_step
            local_dim = vector_in_token * self.load_size

            acc_stage = local_dim // self.dims_per_acc_stage
            dim_in_stage = local_dim - acc_stage * self.dims_per_acc_stage
            global_dim = (
                acc_stage * self.config.mma_pv_tiler[1]
                + cta_rank * self.dims_per_acc_stage
                + dim_in_stage
            )

            physical_page_for_0 = physical_page_0
            if token_0 >= self.page_size:
                physical_page_for_0 = physical_page_1
            physical_page_for_1 = physical_page_0
            if token_1 >= self.page_size:
                physical_page_for_1 = physical_page_1
            token_in_page_0 = token_0 % self.page_size
            token_in_page_1 = token_1 % self.page_size
            packed_0 = self._load_fp4_vector(
                params.mCL[token_in_page_0, None, physical_page_for_0],
                global_dim // self.load_size,
            )
            packed_1 = self._load_fp4_vector(
                params.mCL[token_in_page_1, None, physical_page_for_1],
                global_dim // self.load_size,
            )
            scale_idx = global_dim // self.block_size
            scales_0 = self._load_scale_vector(
                params.mCLSF[token_in_page_0, None, physical_page_for_0],
                scale_idx,
                self.blocks_per_load,
            )
            scales_1 = self._load_scale_vector(
                params.mCLSF[token_in_page_1, None, physical_page_for_1],
                scale_idx,
                self.blocks_per_load,
            )
            packed_blocks_0 = cute.logical_divide(
                packed_0, cute.make_layout(self.block_size)
            )
            packed_blocks_1 = cute.logical_divide(
                packed_1, cute.make_layout(self.block_size)
            )
            p_stage_0 = token_0 // self.tokens_per_p_stage
            token_in_stage_0 = token_0 - p_stage_0 * self.tokens_per_p_stage
            p_stage_1 = token_1 // self.tokens_per_p_stage
            token_in_stage_1 = token_1 - p_stage_1 * self.tokens_per_p_stage
            for block in cutlass.range_constexpr(self.blocks_per_load):
                values_0 = self._dequantize(
                    packed_blocks_0[None, block],
                    scales_0[block],
                    global_scale,
                )
                values_1 = self._dequantize(
                    packed_blocks_1[None, block],
                    scales_1[block],
                    global_scale,
                )
                block_dim = dim_in_stage + block * self.block_size
                self._store_fp8_vector(
                    params.sVC,
                    (
                        (block_dim, token_in_stage_0 % 32),
                        0,
                        token_in_stage_0 // 32,
                        ((acc_stage, p_stage_0), stage),
                    ),
                    values_0,
                )
                self._store_fp8_vector(
                    params.sVC,
                    (
                        (block_dim, token_in_stage_1 % 32),
                        0,
                        token_in_stage_1 // 32,
                        ((acc_stage, p_stage_1), stage),
                    ),
                    values_1,
                )

    @cute.jit
    def _expand_one_tile(
        self,
        params: SimpleNamespace,
        page_table: cute.Tensor,
        k_index: cutlass.Int32,
        cta_rank: cutlass.Int32,
        stage: cutlass.Int32,
        local_tid: cutlass.Uint32,
        global_scale: cutlass.Float16,
    ):
        seq_base = cutlass.Uint32(k_index * self.tile_tokens)
        if cutlass.const_expr(self.page_size >= self.tile_tokens):
            page_slot_base = seq_base // self.page_size
            token_base = seq_base - page_slot_base * self.page_size
            physical_page_0 = page_table[page_slot_base]
        elif cutlass.const_expr(self.page_size * 2 == self.tile_tokens):
            page_slot_base = seq_base // self.page_size
            physical_page_0 = page_table[page_slot_base]
            physical_page_1 = page_table[page_slot_base + 1]
        elif cutlass.const_expr(self.page_size * 4 == self.tile_tokens):
            page_slot_base = seq_base // self.page_size
            physical_page_0 = page_table[page_slot_base]
            physical_page_1 = page_table[page_slot_base + 1]
            physical_page_2 = page_table[page_slot_base + 2]
            physical_page_3 = page_table[page_slot_base + 3]

        if cutlass.const_expr(self.use_paired_loads):
            self._expand_pairs(
                params,
                physical_page_0,
                physical_page_1,
                cta_rank,
                stage,
                local_tid,
                global_scale,
            )

        for i in cutlass.range(self.iterations, unroll=1):
            linear_vec = (
                cutlass.Uint32(self.tail_start)
                + local_tid
                + cutlass.Uint32(i * self.num_threads)
            )
            if linear_vec < self.total_vectors:
                token = linear_vec // self.vectors_per_token
                local_dim = (
                    linear_vec - token * self.vectors_per_token
                ) * self.load_size

                acc_stage = local_dim // self.dims_per_acc_stage
                dim_in_stage = local_dim - acc_stage * self.dims_per_acc_stage
                global_dim = (
                    acc_stage * self.config.mma_pv_tiler[1]
                    + cta_rank * self.dims_per_acc_stage
                    + dim_in_stage
                )

                if cutlass.const_expr(self.page_size >= self.tile_tokens):
                    token_in_page = token_base + token
                    physical_page = physical_page_0
                elif cutlass.const_expr(self.page_size * 2 == self.tile_tokens):
                    token_in_page = token % self.page_size
                    physical_page = physical_page_0
                    if token >= self.page_size:
                        physical_page = physical_page_1
                elif cutlass.const_expr(self.page_size * 4 == self.tile_tokens):
                    token_in_page = token % self.page_size
                    physical_page = physical_page_0
                    if token >= self.page_size:
                        physical_page = physical_page_1
                    if token >= self.page_size * 2:
                        physical_page = physical_page_2
                    if token >= self.page_size * 3:
                        physical_page = physical_page_3
                else:
                    seq_offset = seq_base + token
                    page_slot = seq_offset // self.page_size
                    token_in_page = seq_offset - page_slot * self.page_size
                    physical_page = page_table[page_slot]

                packed = self._load_fp4_vector(
                    params.mCL[token_in_page, None, physical_page],
                    global_dim // self.load_size,
                )
                packed_blocks = cute.logical_divide(
                    packed, cute.make_layout(self.block_size)
                )
                scale_idx = global_dim // self.block_size
                scales = self._load_scale_vector(
                    params.mCLSF[token_in_page, None, physical_page],
                    scale_idx,
                    self.blocks_per_load,
                )

                p_stage = token // self.tokens_per_p_stage
                token_in_stage = token - p_stage * self.tokens_per_p_stage
                for block in cutlass.range_constexpr(self.blocks_per_load):
                    values = self._dequantize(
                        packed_blocks[None, block],
                        scales[block],
                        global_scale,
                    )
                    block_dim = dim_in_stage + block * self.block_size
                    self._store_fp8_vector(
                        params.sVC,
                        (
                            (block_dim, token_in_stage % 32),
                            0,
                            token_in_stage // 32,
                            ((acc_stage, p_stage), stage),
                        ),
                        values,
                    )

    @cute.jit
    def run_with_q(
        self,
        params: SimpleNamespace,
        q_params: SimpleNamespace,
        mPT: cute.Tensor,
        mKVScale: cute.Tensor,
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        block_split_kvs: cute.Tensor,
        load_q_producer: PipelineProducer,
        load_v_producer: PipelineProducer,
        tile_sched_params: MLAStaticTileSchedulerParams,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        local_tid = self._logical_local_tid(tidx)
        global_scale = cutlass.Float16(mKVScale[0])
        tile_sched = create_mla_static_tile_scheduler(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()
        while work_tile.is_valid_tile:
            blk_coord = work_tile.tile_idx
            page_table = mPT[None, blk_coord[2]]
            k_index, k_tile_count = self._get_k_tile_count(
                split_kv, cache_seqs, block_split_kvs, blk_coord
            )
            if k_tile_count > 0:
                q_handle = load_q_producer.acquire_and_advance()
                self.q_loader.copy_one_work_tile(
                    q_params,
                    blk_coord,
                    q_handle,
                )
            while k_tile_count > 0:
                handle = load_v_producer.acquire_and_advance()
                self._expand_one_tile(
                    params,
                    page_table,
                    k_index,
                    blk_coord[0],
                    handle.index,
                    local_tid,
                    global_scale,
                )
                cute.arch.fence_view_async_shared()
                handle.commit()
                k_index += 1
                k_tile_count -= 1

            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()

        load_q_producer.tail()
        load_v_producer.tail()

    @cute.jit
    def run(
        self,
        params: SimpleNamespace,
        mPT: cute.Tensor,
        mKVScale: cute.Tensor,
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        block_split_kvs: cute.Tensor,
        load_v_producer: PipelineProducer,
        tile_sched_params: MLAStaticTileSchedulerParams,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        local_tid = self._logical_local_tid(tidx)
        global_scale = cutlass.Float16(mKVScale[0])
        tile_sched = create_mla_static_tile_scheduler(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()
        while work_tile.is_valid_tile:
            blk_coord = work_tile.tile_idx
            page_table = mPT[None, blk_coord[2]]
            k_index, k_tile_count = self._get_k_tile_count(
                split_kv, cache_seqs, block_split_kvs, blk_coord
            )
            while k_tile_count > 0:
                handle = load_v_producer.acquire_and_advance()
                self._expand_one_tile(
                    params,
                    page_table,
                    k_index,
                    blk_coord[0],
                    handle.index,
                    local_tid,
                    global_scale,
                )
                cute.arch.fence_view_async_shared()
                handle.commit()
                k_index += 1
                k_tile_count -= 1

            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()

        load_v_producer.tail()
