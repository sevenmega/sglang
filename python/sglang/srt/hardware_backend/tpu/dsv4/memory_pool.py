"""TPU KV-pool storage for DeepSeek-V4.

Rows are plain bfloat16 ``[slots, qk_nope + qk_rope]`` tensors (the device has
no fp8/FlashMLA layout and attention runs in torch bf16).  Slot addressing is
unchanged from the CUDA pools so the model's compressed-window bookkeeping
works as designed:

* SWA rows are addressed by the SWA allocator's slots (``swa_loc``);
* compressed rows live in a pool whose slot is ``full_loc // ratio`` (the
  page-aligned full index divided by the ratio), so a request's compressed
  entries sit at ``page_id * (page_size // ratio) + w_in_page`` and are
  reached through the request's page table;
* indexer keys are bf16 ``[slots, index_head_dim]`` rows addressed the same
  way as the c4 compressed pool (``full_loc // 4``).

The base ``DeepSeekV4TokenToKVPool`` still owns layer mapping, per-ratio
pools, state pools and the full->SWA translation; only the row storage is
replaced through its ``_make_kv_pool`` / ``_make_indexer_pool`` /
``_make_compress_state_pool`` factories.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch

from sglang.srt.mem_cache.deepseek_v4_compress_state import CompressStatePool
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    DeepSeekV4IndexerPool,
    DeepSeekV4SingleKVPool,
    DeepSeekV4TokenToKVPool,
)


class TpuSingleKVPool(DeepSeekV4SingleKVPool):
    """Flat bf16 ``[rows, dim]`` per-layer KV rows, addressed by slot."""

    def __init__(
        self,
        size,
        page_size,
        dtype,
        qk_nope_head_dim,
        qk_rope_head_dim,
        layer_num,
        device,
        enable_memory_saver,
        *args,
        **kwargs,
    ):
        # Force bf16 store regardless of the requested kv-cache dtype.
        kwargs["kv_layout"] = "v4"
        super().__init__(
            size,
            page_size,
            torch.bfloat16,
            qk_nope_head_dim,
            qk_rope_head_dim,
            layer_num,
            device,
            enable_memory_saver,
            *args,
            **kwargs,
        )

    def _create_buffers(self):
        self.kv_buffer = [self.create_buffer(num_pages=1) for _ in range(self.layer_num)]

    def get_bytes_per_token(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    def create_buffer(self, *, num_pages: int):
        self.kv_cache_total_dim = self.get_bytes_per_token()
        # The allocator may reserve slot 0 as a dummy; compressed pools are
        # indexed by full_loc // ratio which stays below size + global_page_size.
        rows = self.size + self.global_page_size + self.page_size
        self.bytes_per_page_padded = self.page_size * self.kv_cache_total_dim * 2
        # Zero-filled: `mqa_single_attention` gathers row 0 for every -1 window
        # index and masks it with a -15000 penalty; uninitialized garbage there
        # swamps the penalty.
        return torch.zeros(
            rows, self.kv_cache_total_dim, dtype=torch.bfloat16, device=self.device
        )

    def get_key_buffer(self, layer_id: int):
        return self.kv_buffer[layer_id - self.start_layer]

    def paged_buffer_info(self):
        raise NotImplementedError("TPU KV pool has no paged buffer info")

    def set_key_buffer(self, layer_id: int, loc: torch.Tensor, pack) -> None:
        raise NotImplementedError("use set_key_buffer_fused on TPU")

    def set_key_buffer_fused(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> None:
        buf = self.get_key_buffer(layer_id)
        buf[loc.to(torch.int32)] = cache_k.to(torch.bfloat16)


class TpuIndexerPool(DeepSeekV4IndexerPool):
    """Flat bf16 ``[rows, index_head_dim]`` indexer-K rows, addressed by slot."""

    def __init__(
        self,
        size,
        page_size,
        dtype,
        index_head_dim,
        layer_num,
        device,
        enable_memory_saver,
        *args,
        **kwargs,
    ):
        super().__init__(
            size,
            page_size,
            torch.bfloat16,
            index_head_dim,
            layer_num,
            device,
            enable_memory_saver,
            *args,
            use_fp4_indexer=False,
            **kwargs,
        )

    def get_bytes_per_token(self) -> int:
        return self.index_head_dim * 2

    def _create_buffer(self):
        rows = self.size + self.global_page_size + self.page_size
        self.index_k_with_scale_buffer = None
        self.index_k_bf16_buffer = [
            torch.zeros(rows, self.index_head_dim, dtype=torch.bfloat16, device=self.device)
            for _ in range(self.layer_num)
        ]

    def get_index_k_bf16_buffer(self, layer_id: int) -> torch.Tensor:
        return self.index_k_bf16_buffer[layer_id]

    def contiguous_page_row_buffers(self) -> List[torch.Tensor]:
        return self.index_k_bf16_buffer

    def indexer_buffer_info(self):
        raise NotImplementedError("TPU indexer pool has no paged buffer info")

    def get_index_k_with_scale_buffer(self, layer_id: int) -> torch.Tensor:
        raise NotImplementedError("TPU indexer pool stores bf16 rows")


class TpuCompressStatePool(CompressStatePool):
    """Same flat state ring as ``CompressStatePool``; plain fp32 torch rows."""

    def _alloc_kv_score_buffer(self, *, dtype, device, enable_memory_saver):
        from sglang.srt.mem_cache.deepseek_v4_compress_state import KVAndScore

        self.memory_saver_adapter = None
        self.enable_custom_mem_pool = False
        self.custom_mem_pool = None
        self.kv_score_buffer = KVAndScore(
            torch.empty((self._size, self.last_dim), dtype=dtype, device=device)
        )


class TpuDsv4TokenToKVPool(DeepSeekV4TokenToKVPool):
    """DeepSeek-V4 pool whose storage is plain bf16/fp32 on the TPU device."""

    def _window_kv_layout(self):
        return self.kv_layout

    def compressed_kv_layout(self, compress_ratio: int):
        return self.kv_layout

    def _make_kv_pool(
        self,
        *,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        global_page_size: int,
        cls: type = DeepSeekV4SingleKVPool,
        kv_layout=None,
    ) -> DeepSeekV4SingleKVPool:
        return TpuSingleKVPool(
            size,
            page_size,
            torch.bfloat16,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            layer_num,
            device,
            enable_memory_saver,
            global_page_size=global_page_size,
            kv_layout="v4",
        )

    def _make_indexer_pool(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        index_head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        force_fp4: bool = False,
        global_page_size: Optional[int] = None,
        index_k_page8: bool = False,
    ) -> DeepSeekV4IndexerPool:
        return TpuIndexerPool(
            size,
            page_size,
            torch.bfloat16,
            index_head_dim,
            layer_num,
            device,
            enable_memory_saver,
            global_page_size=global_page_size,
        )

    def _make_compress_state_pool(
        self, ratio: int, *, head_dim: int, enable_memory_saver: bool
    ) -> CompressStatePool:
        config = self.compressed_pool_configs[ratio]
        return TpuCompressStatePool(
            size=config.state_size,
            ring_size=self.get_ring_size(ratio),
            overlap=ratio == 4,
            head_dim=head_dim,
            dtype=config.state_dtype,
            device=self.device,
            enable_memory_saver=False,
            ratio=ratio,
            online=False,
            request_scoped=False,
            swa_page_size=self.swa_page_size,
            online_mtp_max_draft_tokens=0,
        )

    def _make_pair_state_pool(self, enable_memory_saver: bool) -> CompressStatePool:
        ring_size = self.get_ring_size(2)
        return TpuCompressStatePool(
            size=self.num_req_slots * ring_size,
            ring_size=ring_size,
            overlap=False,
            head_dim=self.qk_nope_head_dim + self.qk_rope_head_dim,
            dtype=torch.float32,
            device=self.device,
            enable_memory_saver=False,
            ratio=2,
            request_scoped=True,
            online=False,
        )

    # ---- storage accessors used by the TPU attention backend ----

    def get_swa_key_buffer_tpu(self, layer_id: int) -> torch.Tensor:
        return self.get_swa_raw_buffer(layer_id)

    def get_extra_key_buffer_tpu(self, layer_id: int) -> torch.Tensor:
        _, compress_layer_id, compress_kv_pool = self.layer_mapping[layer_id]
        assert compress_kv_pool is not None
        return compress_kv_pool.get_key_buffer(compress_layer_id)

    def get_index_k_buffer_tpu(self, layer_id: int) -> torch.Tensor:
        compress_ratio, compress_layer_id, _ = self.layer_mapping[layer_id]
        pool = self._indexer_pool(compress_ratio)
        return pool.get_index_k_bf16_buffer(compress_layer_id)

    def set_swa_key_buffer_radix_fused_norm_rope(
        self,
        layer_id: int,
        swa_loc: torch.Tensor,
        kv: torch.Tensor,
        kv_weight: torch.Tensor,
        eps: float,
        freqs_cis: torch.Tensor,
        positions: torch.Tensor,
        q: Optional[torch.Tensor] = None,
    ) -> None:
        from sglang.srt.hardware_backend.tpu.dsv4 import ops as tpu_ops

        cos, sin = tpu_ops.rope_tables_for_positions(freqs_cis, positions, kv.device)
        normed = tpu_ops.rms_norm(kv, kv_weight, eps)
        roped = tpu_ops.apply_rope_tail(
            normed, cos, sin, cos.shape[-1] * 2, inplace=False
        ).to(torch.bfloat16)
        buf = self.get_swa_raw_buffer(layer_id)
        # Device int64 tensors are materialised as int32, which index_copy_
        # rejects; setitem accepts the device int32 index.
        buf[swa_loc.to(torch.int32)] = roped
