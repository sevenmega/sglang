"""TPU attention backend for DeepSeek-V4 (DSV4).

The device has no fused DSV4 kernels: this backend runs the same math as the
HF reference (the validated ``test/manual/tpu/dsv4_sgl`` path) in torch on the
TPU:

* attention: per-head 2-D bf16 matmul with sinks over the SWA window and the
  compressed (CSA top-k / HCA full) entries; the inverse RoPE on the output
  rope slice is applied later by ``_project_wo_a``;
* compressors: gated softmax pooling per window, RMSNorm and interleaved RoPE,
  with per-request pending/overlap state kept in Python keyed by request slot
  and validated against the expected token position;
* C4 indexer: own ratio-4 compressor at ``index_head_dim`` plus
  ``sum_h w * relu(q . k)`` scoring and causal top-k selection.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.tpu.dsv4 import ops as tpu_ops
from sglang.srt.hardware_backend.tpu.dsv4 import profile
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

logger = logging.getLogger(__name__)

_DEV_TYPES = ("tpu", "privateuseone")
_FUSED_COMP_SBS = 16
_FUSED_COMP_MIN_CAP = 8
_PREFILL_CHUNK_SEGS = 8


class Dsv4TpuAttnBackend(AttentionBackend):
    def __init__(self, runner):
        super().__init__()
        self.model_runner = runner
        self.page_size = runner.page_size or 256
        self.req_to_token_pool = runner.req_to_token_pool
        self.token_to_kv_pool = runner.token_to_kv_pool
        self.device = torch.device(runner.device)
        cfg = runner.model_config
        self.sliding_window = cfg.sliding_window_size or 128
        self.index_topk = cfg.hf_config.index_topk
        self.tail_forward_metadata = None
        self.forward_metadata = None
        self.max_context_len = cfg.context_len
        # Per-(layer, req_slot, name) compressor state.
        self._comp_state: Dict[tuple, dict] = {}
        # Per-layer selected CSA entries (slots) for the current forward:
        # layer_id -> list over rows of int32 slot lists, or None.
        self._c4_selection: Dict[int, List[Optional[torch.Tensor]]] = {}
        # Dense per-layer top-k CSA selection [T, K] int32 (-1 padded) for the
        # fused prefill/decode ops when the causal set exceeds index_topk.
        self._c4_dense: Dict[int, torch.Tensor] = {}
        self._c4_dense_lens: Dict[int, torch.Tensor] = {}
        self._forward_rows: Optional[dict] = None
        # (id(freqs_cis), version, device) -> (rows, cos_tab, sin_tab) bf16 dup tables
        self._win_tables: Dict[tuple, tuple] = {}
        # (layer_id, name) -> fused decode-compressor device state
        self._fused_comp: Dict[tuple, dict] = {}

    # ---- attention backend interface ----

    def init_forward_metadata(self, forward_batch) -> None:
        self.forward_metadata = self._build_rows(forward_batch)
        self._c4_selection = {}
        self._c4_dense = {}
        self._c4_dense_lens = {}

    def get_swa_out_cache_loc(self, forward_batch) -> torch.Tensor:
        out_loc = forward_batch.out_cache_loc
        mapping = self.token_to_kv_pool.full_to_swa_index_mapping
        if mapping is None:
            return out_loc.to(torch.int32)
        return mapping[out_loc].to(torch.int32)

    def store_cache(self, layer_id: int, swa_k: torch.Tensor, forward_batch) -> None:
        swa_loc = self.get_swa_out_cache_loc(forward_batch)
        buf = self.token_to_kv_pool.get_swa_raw_buffer(layer_id)
        buf[swa_loc.to(torch.int32)] = swa_k.to(torch.bfloat16)

    def support_triton(self) -> bool:
        return False

    # ---- row bookkeeping ----

    def _build_rows(self, forward_batch) -> dict:
        """Per-request segments (row range, absolute positions, req slot)."""
        mode = forward_batch.forward_mode
        positions = forward_batch.positions
        if positions is not None:
            pos_host = tpu_ops.to_host(positions).to(torch.int64).tolist()
        else:
            pos_host = None
        segments = []
        if mode.is_decode_or_idle():
            bs = forward_batch.batch_size
            req_slots = tpu_ops.to_host(forward_batch.req_pool_indices).to(torch.int64).tolist()
            seq_lens = tpu_ops.to_host(forward_batch.seq_lens).to(torch.int64).tolist()
            for i in range(bs):
                p = int(pos_host[i]) if pos_host is not None else int(seq_lens[i]) - 1
                segments.append(
                    dict(req_slot=int(req_slots[i]), rows=[i], positions=[p])
                )
        else:
            bs = forward_batch.batch_size
            req_slots = tpu_ops.to_host(forward_batch.req_pool_indices).to(torch.int64).tolist()
            if forward_batch.extend_seq_lens_cpu is not None:
                ext_lens = [int(x) for x in forward_batch.extend_seq_lens_cpu]
            else:
                ext_lens = tpu_ops.to_host(forward_batch.extend_seq_lens).to(torch.int64).tolist()
            if forward_batch.extend_prefix_lens_cpu is not None:
                prefixes = [int(x) for x in forward_batch.extend_prefix_lens_cpu]
            elif forward_batch.extend_prefix_lens is not None:
                prefixes = tpu_ops.to_host(forward_batch.extend_prefix_lens).to(torch.int64).tolist()
            else:
                prefixes = [0] * bs
            off = 0
            for i in range(bs):
                n = ext_lens[i]
                if n == 0:
                    continue
                base = prefixes[i]
                seg_pos = [base + j for j in range(n)] if pos_host is None else pos_host[off : off + n]
                segments.append(
                    dict(
                        req_slot=int(req_slots[i]),
                        rows=list(range(off, off + n)),
                        positions=[int(p) for p in seg_pos],
                    )
                )
                off += n
        # Per-row static index tensors (layer-independent within a forward):
        # SWA window slots, HCA (ratio 128) compressed slots and CSA (ratio 4)
        # compressed slots for every closed block up to the row's position.
        dev = self.device
        req_to_token = self.req_to_token_pool.req_to_token
        mapping = self.token_to_kv_pool.full_to_swa_index_mapping
        sw = self.sliding_window
        rows_meta = {}
        if mode.is_decode_or_idle():
            for seg in segments:
                req_slot = seg["req_slot"]
                for r, pos in zip(seg["rows"], seg["positions"]):
                    pos = int(pos)
                    kpos = torch.arange(
                        pos, max(pos - sw + 1, 0) - 1, -1, dtype=torch.int64
                    )
                    full_loc = req_to_token[req_slot, kpos.to(dev)].long()
                    swa_loc = (
                        mapping[full_loc].long() if mapping is not None else full_loc
                    )
                    csa_thr = (pos + 1) // 4
                    if csa_thr > 0:
                        lp = torch.arange(csa_thr, dtype=torch.int64) * 4 + 3
                        csa_slots = (
                            req_to_token[req_slot, lp.to(dev)].long() // 4
                        ).to(torch.int32)
                    else:
                        csa_slots = torch.empty(0, dtype=torch.int32, device=dev)
                    hca_thr = (pos + 1) // 128
                    if hca_thr > 0:
                        lp = torch.arange(hca_thr, dtype=torch.int64) * 128 + 127
                        hca_slots = (
                            req_to_token[req_slot, lp.to(dev)].long() // 128
                        ).to(torch.int32)
                    else:
                        hca_slots = None
                    rows_meta[r] = dict(
                        swa_loc=swa_loc.to(torch.int32),
                        swa_valid=swa_loc.numel(),
                        csa_slots=csa_slots,
                        hca_slots=hca_slots,
                    )
        else:
            # Extend: one gather for the whole window matrix per segment; the
            # per-row entries are row views (padded window columns are masked
            # by `swa_valid` in `forward`).
            j = torch.arange(sw, dtype=torch.int64, device=dev)
            for seg in segments:
                req_slot = seg["req_slot"]
                positions = seg["positions"]
                if not positions:
                    continue
                pos_t = torch.tensor(positions, dtype=torch.int64, device=dev)
                kpos = pos_t[:, None] - j[None, :]
                valid = kpos >= 0
                req_row = req_to_token[req_slot]
                full_loc = (
                    req_row.index_select(0, kpos.clamp(min=0).reshape(-1))
                    .long()
                    .view(len(positions), sw)
                )
                if mapping is not None:
                    full_loc = mapping[full_loc].long()
                swa_all = torch.where(
                    valid, full_loc, torch.zeros_like(full_loc)
                ).to(torch.int32)
                max_pos = max(int(p) for p in positions)
                max_csa = (max_pos + 1) // 4
                if max_csa > 0:
                    lp = torch.arange(max_csa, dtype=torch.int64, device=dev) * 4 + 3
                    csa_all = (
                        req_to_token[req_slot, lp].long() // 4
                    ).to(torch.int32)
                else:
                    csa_all = None
                max_hca = (max_pos + 1) // 128
                if max_hca > 0:
                    lp = torch.arange(max_hca, dtype=torch.int64, device=dev) * 128 + 127
                    hca_all = (
                        req_to_token[req_slot, lp].long() // 128
                    ).to(torch.int32)
                else:
                    hca_all = None
                empty = torch.empty(0, dtype=torch.int32, device=dev)
                for i, (r, pos) in enumerate(zip(seg["rows"], positions)):
                    pos = int(pos)
                    csa_thr = (pos + 1) // 4
                    csa_slots = (
                        csa_all[:csa_thr]
                        if csa_all is not None and csa_thr > 0
                        else empty
                    )
                    hca_thr = (pos + 1) // 128
                    hca_slots = (
                        hca_all[:hca_thr]
                        if hca_all is not None and hca_thr > 0
                        else None
                    )
                    rows_meta[r] = dict(
                        swa_loc=swa_all[i],
                        swa_valid=min(sw, pos + 1),
                        csa_slots=csa_slots,
                        hca_slots=hca_slots,
                    )
        meta = dict(segments=segments, rows=rows_meta)
        if mode.is_decode():
            meta["mqa_decode"] = self._build_mqa_decode_inputs(
                segments,
                rows_meta,
                sw,
                positions=positions,
                req_slots=forward_batch.req_pool_indices,
            )
        else:
            meta["mqa_decode"] = None
        return meta

    def _build_mqa_decode_inputs(
        self, segments, rows_meta, sw, positions=None, req_slots=None
    ):
        """Layer-independent index tensors for `my_ops.mqa_single_attention`.

        Built once per forward and reused by every layer: the window slots
        (`req_to_token`-derived) and compressed-entry slots depend only on the
        request positions, not on the layer. Everything is computed on device
        from the request position table so the step pays no host readbacks.
        """
        if sw != 128:
            return None
        if len(segments) != sum(len(seg["rows"]) for seg in segments):
            return None
        T = sum(len(seg["rows"]) for seg in segments)
        if any(seg["rows"] != [i] for i, seg in enumerate(segments)):
            return None
        pos_list = [int(seg["positions"][0]) for seg in segments]
        if any(p < 0 for p in pos_list):
            return None
        csa_w = max(((p + 1) // 4 for p in pos_list), default=0)
        hca_w = max(((p + 1) // 128 for p in pos_list), default=0)
        if hca_w > 512:
            return None
        dev = self.device
        if positions is None:
            positions = torch.tensor(pos_list, dtype=torch.int64, device=dev)
        if req_slots is None:
            req_slots = torch.tensor(
                [int(seg["req_slot"]) for seg in segments],
                dtype=torch.int64,
                device=dev,
            )
        positions = positions.to(torch.int64).to(dev)
        req_slots = req_slots.to(torch.int64).to(dev)
        req_to_token = self.req_to_token_pool.req_to_token
        cols = req_to_token.shape[1]
        req_flat = req_to_token.reshape(-1)
        mapping = self.token_to_kv_pool.full_to_swa_index_mapping

        j = torch.arange(sw, dtype=torch.int32, device=dev).to(torch.int64)
        pos_mat = positions[:, None] + j[None, :] - (sw - 1)
        valid = pos_mat >= 0
        safe_pos = torch.where(valid, pos_mat, torch.zeros_like(pos_mat))
        safe_pos = safe_pos.clamp(max=cols - 1)
        req_mat = req_slots[:, None].expand(T, sw)
        full = req_flat[req_mat * cols + safe_pos]
        if mapping is not None:
            full = mapping[full.long()]
        win_idx = torch.where(valid, full, torch.full_like(full, -1)).to(torch.int32)
        lens = (positions + 1).clamp(max=sw).to(torch.int32)
        save = win_idx[:, -1].contiguous()

        def tier_idx(ratio, width):
            if width == 0:
                return None
            thr = (positions + 1) // ratio
            b = (
                torch.arange(width, dtype=torch.int32, device=dev).to(torch.int64)[None, :]
                - (width - thr)[:, None]
            )
            ok = (b >= 0) & (b < thr[:, None])
            bp = torch.where(ok, b, torch.zeros_like(b))
            lp = (bp * ratio + (ratio - 1)).clamp(max=cols - 1)
            rq = req_slots[:, None].expand(T, width)
            fl = req_flat[rq * cols + lp]
            return torch.where(ok, fl // ratio, torch.full_like(fl, -1)).to(
                torch.int32
            )

        csa_idx = tier_idx(4, csa_w) if csa_w <= 512 else None
        hca_idx = tier_idx(128, hca_w)
        total = torch.tensor([T], dtype=torch.int32, device=dev)
        return dict(
            win_idx=win_idx,
            save=save,
            lens=lens,
            total=total,
            csa_idx=csa_idx,
            csa_w=csa_w,
            hca_idx=hca_idx,
            hca_w=hca_w,
        )

    def mqa_decode_forward(
        self,
        *,
        layer_id: int,
        q: torch.Tensor,
        kv: torch.Tensor,
        freqs_cis: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        attn_sink: torch.Tensor,
        compress_ratio: int,
        scale: float,
    ) -> Optional[torch.Tensor]:
        """Run one fused `mqa_single_attention` launch for a decode batch.

        q is the pre-rope head-normalized query [T, H, D] bf16 and kv the
        pre-rope normed key [T, D] bf16. The op applies RoPE to both, writes
        the roped key into the SWA buffer at each row's slot, attends over the
        SWA window plus the compressed tier with sinks, and applies the
        inverse output RoPE -- returning None when the inputs are not in the
        layout the op accepts (caller falls back to the torch chain).
        """
        meta = self.forward_metadata or self._build_rows(forward_batch)
        info = meta.get("mqa_decode")
        if info is None:
            return None
        if q.dim() != 3 or q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16:
            return None
        T, H, D = q.shape
        if D != 512 or H % 4 != 0 or H > 64:
            return None
        if info["win_idx"].shape[0] != T:
            return None
        dev = q.device
        rope_cache = info.setdefault("rope", {})
        rkey = (id(freqs_cis), freqs_cis._version)
        tab = rope_cache.get(rkey)
        if tab is None:
            tab = tpu_ops.tiled_rope_tables_for_positions(
                freqs_cis, positions, dev, torch.bfloat16
            )
            rope_cache[rkey] = tab
        cos, sin = tab
        swa_buf = self.token_to_kv_pool.get_swa_raw_buffer(layer_id)
        extra_args = (None, None, None)
        if compress_ratio == 128:
            e_idx = info["hca_idx"]
            if e_idx is not None:
                extra_args = (
                    e_idx,
                    None,
                    self.token_to_kv_pool.get_extra_key_buffer_tpu(layer_id),
                )
        elif compress_ratio == 4:
            e_idx = info["csa_idx"]
            if e_idx is None:
                # Long context: the per-layer top-k selection from the indexer.
                e_idx = self._c4_dense.get(layer_id)
                if e_idx is None:
                    return None
            if e_idx is not None:
                extra_args = (
                    e_idx,
                    None,
                    self.token_to_kv_pool.get_extra_key_buffer_tpu(layer_id),
                )
        out = torch.empty(T, H, D, dtype=torch.bfloat16, device=dev)
        extra_lens = None
        if extra_args[0] is not None:
            width = extra_args[0].shape[1]
            lens_cache = info.setdefault("extra_lens", {})
            extra_lens = lens_cache.get(width)
            if extra_lens is None:
                extra_lens = torch.full(
                    (T,), width, dtype=torch.int32, device=dev
                )
                lens_cache[width] = extra_lens
        torch.ops.my_ops.mqa_single_attention(
            out,
            q.contiguous(),
            kv.contiguous(),
            cos,
            sin,
            info["win_idx"],
            info["lens"],
            info["save"],
            info["total"],
            attn_sink.float().contiguous(),
            swa_buf,
            extra_args[0],
            extra_lens,
            extra_args[2],
            float(scale),
        )
        from sglang.srt.environ import envs

        if envs.SGLANG_DSV4_TPU_MQA_DEBUG.get() and layer_id in (0, 2, 3):
            try:
                self._mqa_debug_check(
                    q=q,
                    kv=kv,
                    freqs_cis=freqs_cis,
                    positions=positions,
                    info=info,
                    compress_ratio=compress_ratio,
                    attn_sink=attn_sink,
                    scale=scale,
                    op_out=out,
                    swa_buf=swa_buf,
                    extra_pool=extra_args[2],
                    extra_idx=extra_args[0],
                    cos=cos,
                    sin=sin,
                )
            except Exception as exc:  # noqa: BLE001 - debug hook
                print(f"[mqa dbg] check failed: {exc!r}", flush=True)
        return out

    def _mqa_debug_check(
        self, *, q, kv, freqs_cis, positions, info, compress_ratio,
        attn_sink, scale, op_out, swa_buf, extra_pool, extra_idx, cos, sin,
    ):
        """Compare the fused op's output with the torch attention chain."""
        T, H, D = q.shape
        dev = q.device
        cos_f, sin_f = tpu_ops.rope_tables_for_positions(freqs_cis, positions, dev)
        print(
            f"[mqa dbg] layer ratio={compress_ratio} T={T} H={H} "
            f"cos[0,:4]={cos[0, :4].float().cpu().tolist()} "
            f"cos_f[0,:4]={cos_f[0, :4].float().cpu().tolist()} "
            f"pos={tpu_ops.to_host(positions).tolist()[:8]} "
            f"save={tpu_ops.to_host(info['save']).tolist()[:8]} "
            f"win_last={tpu_ops.to_host(info['win_idx'])[:, -4:].tolist()[:2]} "
            f"sink[:4]={attn_sink.float()[:4].cpu().tolist()}",
            flush=True,
        )
        q_ref = tpu_ops.apply_rope_tail(
            q.clone(), cos_f, sin_f, 64, inplace=False
        ).to(torch.bfloat16)
        kv_ref = tpu_ops.apply_rope_tail(
            kv.clone(), cos_f, sin_f, 64, inplace=False
        ).to(torch.bfloat16)
        cache = swa_buf.clone()
        cache[info["save"].to(torch.int32)] = kv_ref
        win = info["win_idx"].cpu()
        e_idx_h = extra_idx.cpu().tolist() if extra_idx is not None else None
        sink = attn_sink.float().reshape(H)
        out_ref = torch.empty(T, H, D, dtype=torch.bfloat16, device=dev)
        ex_h = (
            extra_pool.index_select(
                0, torch.clamp(extra_idx, min=0).reshape(-1).to(torch.int32)
            ).reshape(T, -1, D)
            if extra_idx is not None
            else None
        )
        for r in range(T):
            valid = [int(s) for s in win[r] if int(s) >= 0]
            keys = [
                cache.index_select(
                    0, torch.tensor(valid, dtype=torch.int32, device=dev)
                )
            ]
            if extra_idx is not None:
                cols = [j for j, x in enumerate(e_idx_h[r]) if x >= 0]
                if cols:
                    keys.append(ex_h[r, cols])
            keys = torch.cat(keys, 0)
            scores = torch.matmul(q_ref[r], keys.t()).float() * scale
            s = torch.cat([scores, sink.view(H, 1)], dim=1)
            s = s - torch.max(s, dim=1, keepdim=True).values
            p = torch.softmax(s, dim=1)[:, :-1].to(torch.bfloat16)
            o_r = torch.matmul(p, keys).to(torch.bfloat16)
            o_r = tpu_ops.apply_rope_tail(
                o_r.clone(), cos_f[r : r + 1], -sin_f[r : r + 1], 64,
                inverse=False, inplace=False,
            ).to(torch.bfloat16)
            out_ref[r] = o_r
        torch.tpu.synchronize()
        a = op_out.float().cpu()
        b = out_ref.float().cpu()
        d = (a - b).abs()
        cs = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        print(
            f"[mqa dbg] cos={cs:.6f} maxdiff={d.max().item():.4g} "
            f"mean={d.mean().item():.4g} op_abs={a.abs().max().item():.4g} "
            f"ref_abs={b.abs().max().item():.4g} "
            f"op_finite={torch.isfinite(a).all().item()} ref_finite={torch.isfinite(b).all().item()}",
            flush=True,
        )


    def _tpu_mqa_ops_ok(self) -> bool:
        return (
            hasattr(torch.ops, "my_ops")
            and hasattr(torch.ops.my_ops, "mqa_single_attention")
            and hasattr(torch.ops.my_ops, "dsv4_mqa_prefill")
        )

    def _c4_needs_scores(self, forward_batch) -> bool:
        """True when a CSA layer's indexer must compute scores (long context).

        When False the selection is the plain causal prefix and the fused
        attention op can read the whole compressed tier itself.
        """
        meta = self.forward_metadata or self._build_rows(forward_batch)
        segments = meta.get("segments") or []
        ratio = 4
        try:
            index_topk = self.index_topk
        except AttributeError:
            return True
        for seg in segments:
            if max(((p + 1) // ratio for p in seg["positions"]), default=0) > index_topk:
                return True
        return False

    def tpu_mqa_mode(self, forward_batch, compress_ratio: int) -> Optional[str]:
        """Which fused attention op can serve this forward, if any.

        'decode' -> my_ops.mqa_single_attention, 'prefill' -> my_ops.dsv4_mqa_prefill,
        None -> the torch attention loop.
        """
        from sglang.srt.environ import envs

        if not self._tpu_mqa_ops_ok():
            return None
        if self.sliding_window != 128 or compress_ratio not in (0, 4, 128):
            return None
        if (
            compress_ratio == 4
            and self._c4_needs_scores(forward_batch)
            and self.index_topk > 512
        ):
            return None
        mode = forward_batch.forward_mode
        meta = self.forward_metadata or self._build_rows(forward_batch)
        if mode.is_decode():
            if not envs.SGLANG_DSV4_TPU_MQA_OP.get():
                return None
            if meta.get("mqa_decode") is None:
                return None
            return "decode"
        if mode.is_extend_without_speculative() and not mode.is_mixed():
            if not envs.SGLANG_DSV4_TPU_MQA_PREFILL.get():
                return None
            if self._prefill_plan(meta, compress_ratio) is not None:
                return "prefill"
        return None

    def _prefill_plan(self, meta, compress_ratio: int):
        """Validate a fresh-prefix extend batch for `dsv4_mqa_prefill`.

        Requires every segment to start at position 0 with consecutive
        positions (the kernel folds logical blocks through a block table and
        has no notion of a cached prefix). Batches larger than the kernel's
        8-request launch limit are chunked by `_prefill_chunk_plan`.
        """
        if not meta.get("segments"):
            return None
        segments = meta["segments"]
        width = 0
        for seg in segments:
            pos = seg["positions"]
            if not pos or pos[0] != 0:
                return None
            if pos != list(range(len(pos))):
                return None
            width += len(pos)
        if width == 0:
            return None
        return segments

    def _prefill_chunk_plan(
        self, meta, forward_batch, compress_ratio: int, positions, dev
    ):
        """Per-forward chunked launch args for `dsv4_mqa_prefill`.

        The kernel reads at most 8 requests per launch (fixed-size scalar
        arrays), so a larger batch is split into chunks of <= 8 segments.
        Every input here depends only on positions and the pools, not on the
        layer, and is cached in `meta` for all layers of the forward.
        """
        cache = meta.setdefault("prefill", {})
        key = (compress_ratio, str(dev))
        plan = cache.get(key)
        if plan is not None:
            return plan if plan is not False else None
        segments = self._prefill_plan(meta, compress_ratio)
        if segments is None:
            cache[key] = False
            return None
        T_total = sum(len(seg["positions"]) for seg in segments)
        swa_host = meta.get("swa_loc_host")
        if swa_host is None:
            swa_loc = self.get_swa_out_cache_loc(forward_batch)
            swa_host = tpu_ops.to_host(swa_loc).to(torch.int64).tolist()
            meta["swa_loc_host"] = swa_host
        if len(swa_host) != T_total:
            cache[key] = False
            return None
        # Blocks must be 64-slot aligned contiguous groups in the SWA pool.
        blocks_per = []
        for seg in segments:
            n = len(seg["positions"])
            blocks_per.append([seg, n, (n + 63) // 64, None])
        row_off = 0
        for ent in blocks_per:
            seg, n = ent[0], ent[1]
            row_slots = swa_host[row_off : row_off + n]
            blocks = []
            for b in range((n + 63) // 64):
                base = row_slots[b * 64]
                if base % 64 != 0:
                    cache[key] = False
                    return None
                for p in range(b * 64, min((b + 1) * 64, n)):
                    if row_slots[p] != base + (p - b * 64):
                        cache[key] = False
                        return None
                blocks.append(base // 64)
            ent[3] = blocks
            row_off += n
        ratio = compress_ratio
        extra_width = 0
        dense_sel = False
        seg_extra = []
        if compress_ratio == 4 and self._c4_needs_scores(forward_batch):
            # Long context: every row's compressed tier is the indexer's
            # top-k selection (threaded per layer from `_c4_dense`), capped at
            # the kernel's EXTRA_MAX.
            max_thr = max(
                (
                    max(((int(p) + 1) // ratio for p in seg["positions"]), default=0)
                    for seg in segments
                ),
                default=0,
            )
            extra_width = min(self.index_topk, max_thr)
            if extra_width <= 0 or extra_width > 512:
                cache[key] = False
                return None
            dense_sel = True
        elif compress_ratio in (4, 128):
            for seg, n, _, _ in blocks_per:
                extra_width = max(extra_width, n // ratio)
            if extra_width > 512:
                cache[key] = False
                return None
        if extra_width and not dense_sel:
            req_to_token = self.req_to_token_pool.req_to_token
            j = torch.arange(extra_width, dtype=torch.int64, device=dev)
            for seg, n, _, _ in blocks_per:
                r = req_to_token[seg["req_slot"], :n].to(torch.int64)
                lp = (j * ratio + ratio - 1).clamp(max=n - 1)
                slots = (r.index_select(0, lp) // ratio).to(torch.int32)
                thr = (
                    torch.arange(n, dtype=torch.int64, device=dev) + 1
                ) // ratio
                mask = j[None, :] < thr[:, None]
                seg_extra.append(
                    torch.where(
                        mask,
                        slots[None, :].repeat(n, 1),
                        torch.full(
                            (n, extra_width), -1, dtype=torch.int32, device=dev
                        ),
                    ).contiguous()
                )
        pos_host = None
        chunks = []
        for ci in range(0, len(segments), _PREFILL_CHUNK_SEGS):
            grp = list(range(ci, min(ci + _PREFILL_CHUNK_SEGS, len(segments))))
            row_start = segments[grp[0]]["rows"][0]
            row_end = segments[grp[-1]]["rows"][-1] + 1
            chunk_blocks = max(blocks_per[i][2] for i in grp)
            block_table = []
            for i in grp:
                blocks = blocks_per[i][3]
                block_table.append(blocks + [blocks[-1]] * (chunk_blocks - len(blocks)))
            chunk = dict(
                row_start=row_start,
                row_end=row_end,
                extra_width=extra_width,
                dense_sel=dense_sel,
                input_lengths=torch.tensor(
                    [blocks_per[i][1] for i in grp],
                    dtype=torch.int32,
                    device=dev,
                ),
                cache_lengths=torch.zeros(
                    len(grp), dtype=torch.int32, device=dev
                ),
                block_table=torch.tensor(
                    block_table, dtype=torch.int32, device=dev
                ),
                save_slots=torch.tensor(
                    swa_host[row_start:row_end], dtype=torch.int32, device=dev
                ),
            )
            if extra_width:
                if pos_host is None:
                    pos_host = tpu_ops.to_host(positions).to(torch.int64).tolist()
                    meta["pos_host"] = pos_host
                if dense_sel:
                    chunk["e_lens"] = torch.tensor(
                        [
                            min((int(p) + 1) // ratio, extra_width)
                            for p in pos_host[row_start:row_end]
                        ],
                        dtype=torch.int32,
                        device=dev,
                    )
                else:
                    parts = []
                    for i in grp:
                        e = seg_extra[i]
                        if e.shape[1] < extra_width:
                            e = torch.cat(
                                [
                                    e,
                                    torch.full(
                                        (e.shape[0], extra_width - e.shape[1]),
                                        -1,
                                        dtype=torch.int32,
                                        device=dev,
                                    ),
                                ],
                                dim=1,
                            )
                        parts.append(e)
                    chunk["e_idx"] = torch.cat(parts, dim=0).contiguous()
                    chunk["e_lens"] = torch.tensor(
                        [(int(p) + 1) // ratio for p in pos_host[row_start:row_end]],
                        dtype=torch.int32,
                        device=dev,
                    )
            chunks.append(chunk)
        plan = dict(chunks=chunks, T=T_total)
        cache[key] = plan
        return plan

    def dsv4_prefill_forward(
        self,
        *,
        layer_id: int,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        attn_sink: torch.Tensor,
        compress_ratio: int,
        scale: float,
        freqs_cis: torch.Tensor,
        csa_causal: bool = True,
    ) -> Optional[torch.Tensor]:
        """Run fused `dsv4_mqa_prefill` launches for a fresh extend batch.

        q is the pre-rope head-normalized query [T, H, 512] bf16 and kv the
        pre-rope normed key [T, 512] bf16. The op applies RoPE to both, scatters
        the roped keys into the SWA cache, attends over the causal 128-band +
        compressed tier with sinks, and applies the inverse output RoPE. One
        launch per chunk of at most 8 requests.
        """
        meta = self.forward_metadata or self._build_rows(forward_batch)
        if (
            q.dim() != 3
            or q.dtype != torch.bfloat16
            or kv.dtype != torch.bfloat16
            or not kv.is_contiguous()
        ):
            return None
        T, H, D = q.shape
        if D != 512 or H > 64:
            return None
        if compress_ratio == 4 and not csa_causal:
            return None
        dev = q.device
        plan = self._prefill_chunk_plan(
            meta, forward_batch, compress_ratio, positions, dev
        )
        if plan is None or plan["T"] != T:
            return None
        rope_cache = meta.setdefault("prefill_rope", {})
        rkey = (id(freqs_cis), freqs_cis._version)
        cs = rope_cache.get(rkey)
        if cs is None:
            cs = tpu_ops.tiled_rope_tables_for_positions(
                freqs_cis, positions, dev, torch.float32
            )
            rope_cache[rkey] = cs
        cos, sin = cs
        swa_buf = self.token_to_kv_pool.get_swa_raw_buffer(layer_id)
        sink = attn_sink.float().contiguous()
        e_pool = (
            self.token_to_kv_pool.get_extra_key_buffer_tpu(layer_id)
            if plan["chunks"][0]["extra_width"]
            else None
        )
        dense_sel = None
        if plan["chunks"][0].get("dense_sel"):
            dense_sel = self._c4_dense.get(layer_id)
            if dense_sel is None:
                return None
            if dense_sel.shape[1] != plan["chunks"][0]["extra_width"]:
                return None
        out = torch.empty_like(q)
        for ch in plan["chunks"]:
            a, b = ch["row_start"], ch["row_end"]
            e_args = (None, None, None)
            if ch["extra_width"]:
                e_idx = dense_sel[a:b].contiguous() if dense_sel is not None else ch["e_idx"]
                e_args = (e_idx, ch["e_lens"], e_pool)
            o, _, _ = torch.ops.my_ops.dsv4_mqa_prefill(
                q[a:b].float().contiguous(),
                kv[a:b],
                cos[a:b],
                sin[a:b],
                ch["input_lengths"],
                ch["cache_lengths"],
                ch["save_slots"],
                ch["block_table"],
                swa_buf,
                sink,
                e_args[0],
                e_args[1],
                e_args[2],
                128,
                ch["extra_width"],
                float(scale),
            )
            out[a:b] = o
        return out

    # ---- compressor ----

    def _state(self, layer_id: int, req_slot: int, name: str) -> dict:
        key = (layer_id, req_slot, name)
        st = self._comp_state.get(key)
        if st is None:
            st = dict(next_pos=None, buf_kv=None, buf_gate=None, prior_kv=None,
                      prior_gate=None, entry_count=0)
            self._comp_state[key] = st
        return st

    def _positions_from_rows(
        self, forward_batch, segments
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """(token positions [T] on device, per-token req slot [T]) aligned to
        the flattened row order."""
        pos = forward_batch.positions
        if pos is None:
            pos_list = []
            slot_list = []
            for seg in segments:
                pos_list.extend(seg["positions"])
                slot_list.extend([seg["req_slot"]] * len(seg["positions"]))
            pos = torch.tensor(pos_list, dtype=torch.int64).to(self.device)
            slots = torch.tensor(slot_list, dtype=torch.int64).to(self.device)
            return pos, slots
        slot_list = []
        for seg in segments:
            slot_list.extend([seg["req_slot"]] * len(seg["positions"]))
        slots = torch.tensor(slot_list, dtype=torch.int64).to(self.device)
        return pos.to(torch.int64), slots

    def _win_build_args(self, compressor, ratio: int, head_dim: int, dev):
        """(bias [ratio, 2D] bf16, gamma [D] bf16) for dsv4_win_build, or None."""
        ape = compressor.ape
        if tuple(ape.shape) != (ratio, 2 * head_dim):
            return None
        key = str(dev)
        cached = getattr(compressor, "_tpu_win_args", None)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        gamma_src = compressor.norm.weight.detach()
        if gamma_src.numel() != head_dim:
            return None
        ape_d = ape.detach()
        if getattr(compressor, "ape_converted", False):
            # hotfix layout: rows [Ca0..Ca3, Cb0..Cb3]; rebuild [ratio, 2D]
            b2 = ape_d.view(-1, head_dim)
            ape_d = torch.cat([b2[:ratio], b2[ratio : 2 * ratio]], dim=-1)
        bias = ape_d.to(device=dev, dtype=torch.bfloat16).contiguous()
        gamma = gamma_src.to(device=dev, dtype=torch.bfloat16).contiguous()
        compressor._tpu_win_args = (key, bias, gamma)
        return bias, gamma

    def _win_build_tables(self, compressor, need: int, dev):
        """[rows, 64] bf16 cos/sin duplicate tables, grown to cover `need` rows."""
        from sglang.srt.hardware_backend.tpu.dsv4 import ops as tpu_ops

        freqs = compressor.freqs_cis
        key = (id(freqs), freqs._version, str(dev))
        ent = self._win_tables.get(key)
        if ent is not None and ent[0] >= need:
            return ent[1], ent[2]
        cos_h, sin_h = tpu_ops.host_cos_sin(freqs)
        if need > cos_h.shape[0]:
            return None
        rows = cos_h.shape[0]
        c = (
            torch.cat([cos_h, cos_h], dim=-1)
            .to(torch.bfloat16)
            .contiguous()
            .to(dev)
        )
        s = (
            torch.cat([sin_h, sin_h], dim=-1)
            .to(torch.bfloat16)
            .contiguous()
            .to(dev)
        )
        self._win_tables[key] = (rows, c, s)
        return c, s

    def _fused_comp_weights(self, compressor, ratio: int, coff: int, head_dim: int, dev):
        """Device args for compressor_decode_fused, cached on the module."""
        weight = compressor.wkv_gate.weight.detach()
        ape_src = compressor.ape.detach()
        norm_w = compressor.norm.weight.detach()
        converted = bool(getattr(compressor, "ape_converted", False))
        key = (
            str(dev),
            weight.data_ptr(),
            weight._version,
            ape_src.data_ptr(),
            ape_src._version,
            norm_w.data_ptr(),
            norm_w._version,
            converted,
        )
        cached = getattr(compressor, "_tpu_fused_args", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        rows = coff * head_dim
        if tuple(weight.shape) != (2 * rows, compressor.dim):
            return None
        if weight.dtype != torch.bfloat16 or weight.device.type not in _DEV_TYPES:
            return None
        if norm_w.numel() != head_dim:
            return None
        if coff == 2:
            if converted:
                b2 = ape_src.reshape(-1, head_dim)
                if b2.shape[0] < 2 * ratio:
                    return None
                ape_f = torch.cat([b2[:ratio], b2[ratio : 2 * ratio]], dim=-1)
            else:
                if ape_src.numel() != ratio * 2 * head_dim:
                    return None
                ape_f = ape_src.reshape(ratio, 2 * head_dim)
        else:
            if ape_src.numel() != ratio * head_dim:
                return None
            ape_f = ape_src.reshape(ratio, head_dim)
        wkv_w = weight[:rows].contiguous()
        wgate_w = weight[rows : 2 * rows].contiguous()
        ape_d = ape_f.to(device=dev, dtype=torch.float32).contiguous()
        gamma_d = norm_w.to(device=dev, dtype=torch.bfloat16).contiguous()
        args = (wkv_w, wgate_w, ape_d, gamma_d)
        # Keep the sources alive so data_ptr() cannot be recycled.
        compressor._tpu_fused_args = (key, args, weight, ape_src, norm_w)
        return args

    def _fused_ensure_capacity(self, fstate, need: int, dev) -> None:
        cap = fstate["capacity"]
        if need <= cap:
            return
        new_cap = max(_FUSED_COMP_MIN_CAP, cap)
        while new_cap < need:
            new_cap *= 2
        head_dim = fstate["head_dim"]
        old = fstate["state"]
        new = torch.zeros(
            new_cap * fstate["window_blocks"] * fstate["sbs"],
            2 * fstate["coff"] * head_dim,
            dtype=torch.float32,
            device=dev,
        )
        if old.shape[0] > 0:
            new[: old.shape[0]] = old
        fstate["state"] = new
        fstate["capacity"] = new_cap
        fstate["scratch_idx"] = torch.zeros(
            new_cap, 1, dtype=torch.int32, device=dev
        )
        fstate["scratch_len"] = torch.zeros(
            new_cap, dtype=torch.int32, device=dev
        )

    def _fused_step_inputs(self, meta, forward_batch, segments, dev) -> dict:
        """Per-forward device inputs shared across layers (positions, dst
        block table, RoPE tables)."""
        fmeta = meta.get("fused")
        if fmeta is not None:
            return fmeta
        batch = len(segments)
        pos = forward_batch.positions
        if pos is None:
            pos = torch.tensor(
                [seg["positions"][0] for seg in segments], dtype=torch.int64
            )
        pos32 = pos.to(device=dev, dtype=torch.int32).reshape(-1).contiguous()
        ones = torch.ones(batch, dtype=torch.int32, device=dev)
        req_to_token = self.req_to_token_pool.req_to_token
        cols = req_to_token.shape[1]
        page_size = self.page_size
        max_dst_blocks = (cols + page_size - 1) // page_size
        req_slots_t = torch.tensor(
            [seg["req_slot"] for seg in segments], dtype=torch.int64, device=dev
        )
        j = torch.arange(max_dst_blocks, dtype=torch.int64, device=dev)
        req_flat = req_to_token.reshape(-1)
        full = req_flat[
            req_slots_t[:, None] * cols + (j * page_size)[None, :]
        ]
        dbt = (full // page_size).to(torch.int32).contiguous()
        sbs = _FUSED_COMP_SBS
        max_sb = (cols + sbs - 1) // sbs
        wblk = (pos32 // sbs).to(torch.int64)
        woff = (pos32 % sbs).to(torch.int32)
        row_off = torch.arange(batch, dtype=torch.int64, device=dev) * max_sb
        blk_sel = row_off + wblk
        fmeta = dict(
            pos32=pos32,
            ones=ones,
            dbt=dbt,
            max_dst_blocks=max_dst_blocks,
            sbs=sbs,
            max_sb=max_sb,
            woff=woff,
            blk_sel=blk_sel,
            rope={},
        )
        meta["fused"] = fmeta
        return fmeta

    def _fused_rope_tables(self, fmeta, compressor, ratio: int, dev):
        freqs = compressor.freqs_cis
        key = (ratio, id(freqs), freqs._version)
        ent = fmeta["rope"].get(key)
        if ent is None:
            pos32 = fmeta["pos32"]
            comp_pos = (pos32 // ratio) * ratio
            cos_t, sin_t = tpu_ops.tiled_rope_tables_for_positions(
                freqs, comp_pos, dev, torch.bfloat16
            )
            ent = (sin_t, cos_t)
            fmeta["rope"][key] = ent
        return ent

    def _fused_seed_slot(
        self, fstate, row: int, req_slot: int, P: int, st: dict, sbt_d, ape_d
    ) -> bool:
        """Populate the fused state rows for a request entering the fused path
        at position P from its host compressor state, on device (no host
        round trips: at batch 32 this runs per request per layer)."""
        ratio = fstate["ratio"]
        coff = fstate["coff"]
        head_dim = fstate["head_dim"]
        sbs = fstate["sbs"]
        dev = fstate["state"].device
        state_flat = fstate["state"].view(-1, head_dim)
        sbt_row = sbt_d[row]
        prior_kv = st["prior_kv"]
        prior_gate = st["prior_gate"]
        if prior_kv is not None:
            if prior_gate is None:
                return False
            prior_kv = prior_kv.detach().reshape(-1, head_dim)
            prior_gate = prior_gate.detach().reshape(-1, head_dim)
            if prior_kv.shape[0] != ratio or prior_gate.shape[0] != ratio:
                return False
        buf_kv = st["buf_kv"]
        buf_gate = st["buf_gate"]
        buf_start = st["buf_start"]
        buf_len = 0 if buf_kv is None else buf_kv.shape[0]
        if buf_len > 0 and buf_start + buf_len != P:
            return False

        def write(pos_t, chan_vals):
            if pos_t.numel() == 0:
                return
            wblk = (pos_t // sbs).to(torch.int32)
            woff = (pos_t % sbs).to(torch.int64)
            blk = sbt_row.index_select(0, wblk).to(torch.int64)
            slots = blk * sbs + woff
            for c, vals in chan_vals:
                idx = (slots * (2 * coff) + c).to(torch.int32)
                state_flat[idx] = vals.to(device=dev, dtype=torch.float32)

        if ratio == 4:
            # Older window group [B-7..B-4]: Ca only (gate already biased).
            if prior_kv is not None:
                B = ((P + ratio) // ratio) * ratio - 1
                first = B - 2 * ratio + 1
                start = max(0, -first)
                n_keep = ratio - start
                if n_keep > 0:
                    pos_t = (
                        torch.arange(n_keep, dtype=torch.int32, device=dev)
                        + (first + start)
                    )
                    write(
                        pos_t,
                        [
                            (0, prior_kv[start:]),
                            (2, prior_gate[start:]),
                        ],
                    )
            if buf_len > 0:
                if buf_kv.shape[1] != 2 * head_dim:
                    return False
                pos_t = (
                    torch.arange(buf_len, dtype=torch.int32, device=dev)
                    + buf_start
                )
                ape_r = ape_d.index_select(0, (pos_t % ratio).to(torch.int32))
                gate_ca = buf_gate[:, :head_dim].float() + ape_r[:, :head_dim]
                gate_cb = buf_gate[:, head_dim:].float() + ape_r[:, head_dim:]
                write(
                    pos_t,
                    [
                        (0, buf_kv[:, :head_dim]),
                        (1, buf_kv[:, head_dim:]),
                        (2, gate_ca),
                        (3, gate_cb),
                    ],
                )
        else:
            if buf_len > 0:
                if buf_kv.shape[1] != head_dim:
                    return False
                pos_t = (
                    torch.arange(buf_len, dtype=torch.int32, device=dev)
                    + buf_start
                )
                ape_r = ape_d.index_select(0, (pos_t % ratio).to(torch.int32))
                gate = buf_gate.float() + ape_r
                write(
                    pos_t,
                    [
                        (0, buf_kv),
                        (1, gate),
                    ],
                )
        return True

    def _try_compress_decode_fused(
        self,
        compressor,
        x: torch.Tensor,
        forward_batch,
        meta: dict,
        layer_id: int,
        name: str,
    ) -> bool:
        """One-launch compressor_decode_fused for pure decode steps."""
        if not forward_batch.forward_mode.is_decode():
            return False
        if not hasattr(torch.ops, "my_ops") or not hasattr(
            torch.ops.my_ops, "compressor_decode_fused"
        ):
            return False
        dev = x.device
        if x.dtype != torch.bfloat16 or dev.type not in _DEV_TYPES:
            return False
        segments = meta["segments"]
        batch = len(segments)
        if batch == 0 or x.shape[0] != batch:
            return False
        ratio = compressor.ratio
        overlap = bool(compressor.overlap)
        coff = 1 + int(overlap)
        head_dim = compressor.head_dim
        if ratio not in (4, 128) or coff not in (1, 2) or head_dim not in (512, 128):
            return False
        page_size = self.page_size
        if page_size % ratio != 0:
            return False
        req_to_token = self.req_to_token_pool.req_to_token
        cols = req_to_token.shape[1]
        req_slots = []
        positions = []
        for seg in segments:
            rows = seg["rows"]
            seg_pos = seg["positions"]
            if len(rows) != 1 or len(seg_pos) != 1:
                return False
            p = int(seg_pos[0])
            if p < 0 or p >= cols:
                return False
            req_slots.append(int(seg["req_slot"]))
            positions.append(p)
        if name == "indexer":
            out_pool = self.token_to_kv_pool.get_index_k_buffer_tpu(layer_id)
        else:
            out_pool = self.token_to_kv_pool.get_extra_key_buffer_tpu(layer_id)
        if (
            out_pool is None
            or out_pool.shape[1] != head_dim
            or out_pool.dtype != torch.bfloat16
            or out_pool.device != dev
            or out_pool.shape[0] < 2
        ):
            return False
        wargs = self._fused_comp_weights(compressor, ratio, coff, head_dim, dev)
        if wargs is None:
            return False
        key = (layer_id, name)
        fstate = self._fused_comp.get(key)
        if fstate is not None:
            if (
                fstate["ratio"] != ratio
                or fstate["coff"] != coff
                or fstate["head_dim"] != head_dim
                or fstate["state"].device != dev
            ):
                fstate = None
        if fstate is None:
            window = ratio * coff
            window_blocks = max(1, (window + _FUSED_COMP_SBS - 1) // _FUSED_COMP_SBS + 1)
            fstate = dict(
                ratio=ratio,
                coff=coff,
                head_dim=head_dim,
                window=window,
                sbs=_FUSED_COMP_SBS,
                window_blocks=window_blocks,
                capacity=0,
                state=torch.zeros(0, 0, dtype=torch.float32, device=dev),
                scratch_idx=torch.zeros(0, 1, dtype=torch.int32, device=dev),
                scratch_len=torch.zeros(0, dtype=torch.int32, device=dev),
                group_of_slot={},
                slot_next_pos={},
                sbt_cache=None,
            )
            self._fused_comp[key] = fstate

        # Validate host state before mutating anything.
        slot_next = fstate["slot_next_pos"]
        seeds = []
        for i, (req_slot, p) in enumerate(zip(req_slots, positions)):
            tracked = slot_next.get(req_slot)
            if tracked is not None:
                if tracked != p:
                    return False
                continue
            st = self._comp_state.get((layer_id, req_slot, name))
            if st is None or st["next_pos"] != p:
                return False
            seeds.append((i, req_slot, p, st))
        for _, req_slot, _, _ in seeds:
            if req_slot not in fstate["group_of_slot"]:
                fstate["group_of_slot"][req_slot] = len(fstate["group_of_slot"])
        need = len(fstate["group_of_slot"])
        self._fused_ensure_capacity(fstate, need, dev)
        sbs = fstate["sbs"]
        window_blocks = fstate["window_blocks"]
        fmeta = self._fused_step_inputs(meta, forward_batch, segments, dev)
        max_sb = fmeta["max_sb"]
        sbt_key = (tuple(req_slots), max_sb)
        if fstate["sbt_cache"] is not None and fstate["sbt_cache"][0] == sbt_key:
            sbt_d = fstate["sbt_cache"][1]
        else:
            groups = torch.tensor(
                [fstate["group_of_slot"][s] for s in req_slots],
                dtype=torch.int32,
                device=dev,
            )
            j = torch.arange(max_sb, dtype=torch.int32, device=dev)
            sbt_d = (
                groups[:, None] * window_blocks + (j[None, :] % window_blocks)
            ).to(torch.int32).contiguous()
            fstate["sbt_cache"] = (sbt_key, sbt_d)
        ape_d = wargs[2]
        for i, req_slot, p, st in seeds:
            if not self._fused_seed_slot(fstate, i, req_slot, p, st, sbt_d, ape_d):
                return False
            slot_next[req_slot] = p

        pos32 = fmeta["pos32"]
        blk = sbt_d.reshape(-1)[fmeta["blk_sel"]].to(torch.int32)
        ssm = (blk * sbs + fmeta["woff"]).to(torch.int32).contiguous()
        sin_t, cos_t = self._fused_rope_tables(fmeta, compressor, ratio, dev)
        max_dst_blocks = fmeta["max_dst_blocks"]
        storage_block = page_size // ratio
        dummy_slot = out_pool.shape[0] - 1
        wkv_w, wgate_w, _, gamma_d = wargs
        x_d = x.contiguous()
        torch.ops.my_ops.compressor_decode_fused(
            x_d,
            sin_t,
            cos_t,
            pos32,
            fmeta["ones"],
            wkv_w,
            wgate_w,
            ape_d,
            gamma_d,
            fstate["state"],
            out_pool,
            ssm,
            sbt_d,
            fmeta["dbt"],
            None, None, None, None, None, None, None, None, None,
            fstate["scratch_idx"][:batch],
            fstate["scratch_len"][:batch],
            batch,
            batch,
            x_d.shape[1],
            64,
            ratio,
            coff,
            sbs,
            storage_block,
            head_dim,
            0,
            max_dst_blocks,
            0,
            max_sb,
            0,
            dummy_slot,
            0,
            1,
        )
        for req_slot, p in zip(req_slots, positions):
            slot_next[req_slot] = p + 1
        return True

    def _fused_release_host(
        self,
        compressor,
        layer_id: int,
        req_slot: int,
        name: str,
        first_pos: int,
    ) -> None:
        """Called before the host path consumes a request's compressor state.

        If the fused kernel advanced this request's state, rebuild the host
        state from the device state rows; otherwise just drop the tracking."""
        fstate = self._fused_comp.get((layer_id, name))
        if fstate is None:
            return
        tracked = fstate["slot_next_pos"].pop(req_slot, None)
        if tracked is None or tracked != first_pos:
            return
        self._fused_resync_host_state(fstate, compressor, layer_id, req_slot, name, first_pos)

    def _fused_resync_host_state(
        self, fstate, compressor, layer_id: int, req_slot: int, name: str, P: int
    ) -> None:
        ratio = fstate["ratio"]
        coff = fstate["coff"]
        head_dim = fstate["head_dim"]
        sbs = fstate["sbs"]
        window_blocks = fstate["window_blocks"]
        dev = fstate["state"].device
        wargs = self._fused_comp_weights(compressor, ratio, coff, head_dim, dev)
        st = self._state(layer_id, req_slot, name)
        if wargs is None:
            st.update(next_pos=None, buf_kv=None, buf_gate=None,
                      prior_kv=None, prior_gate=None, entry_count=0)
            return
        ape_cpu = wargs[2].cpu()
        window = ratio * coff
        lo = max(0, P - window)
        g = fstate["group_of_slot"].get(req_slot)
        if lo >= P or g is None:
            st.update(next_pos=P, buf_kv=None, buf_gate=None, buf_start=P,
                      prior_kv=None, prior_gate=None,
                      entry_count=st.get("entry_count", 0))
            return
        cols = self.req_to_token_pool.req_to_token.shape[1]
        max_sb = (cols + sbs - 1) // sbs
        j = torch.arange(max_sb, dtype=torch.int32, device=dev)
        sbt_row = (g * window_blocks + (j % window_blocks)).to(torch.int32)
        pos = torch.arange(lo, P, dtype=torch.int32, device=dev)
        wblk = (pos // sbs).to(torch.int32)
        woff = (pos % sbs).to(torch.int32)
        blk = sbt_row.index_select(0, wblk).to(torch.int64)
        slots = (blk * sbs + woff.to(torch.int64)).to(torch.int64)
        state_flat = fstate["state"].view(-1, head_dim)
        c2 = 2 * coff
        base = slots * c2
        n_chan = 4 if ratio == 4 else 2
        rows = torch.stack(
            [state_flat[base + c] for c in range(n_chan)], dim=1
        ).cpu()
        last_b = ((P - 1) // ratio) * ratio + (ratio - 1)
        if last_b > P - 1:
            last_b -= ratio
        if ratio == 4:
            win_op = (
                head_dim in (512, 128)
                and hasattr(torch.ops, "my_ops")
                and hasattr(torch.ops.my_ops, "dsv4_win_build")
                and self._win_build_args(compressor, ratio, head_dim, dev) is not None
            )
            target = torch.bfloat16 if win_op else torch.float32
            prior_kv = prior_gate = None
            if last_b >= ratio - 1:
                i0 = last_b - ratio + 1 - lo
                i1 = last_b - lo + 1
                prior_kv = rows[i0:i1, 0, :].contiguous().to(dev)
                prior_gate = rows[i0:i1, 2, :].contiguous().to(dev)
            buf_kv = buf_gate = None
            buf_start = last_b + 1
            if buf_start < P:
                p = torch.arange(buf_start, P, dtype=torch.long)
                r = rows[buf_start - lo : P - lo]
                ape_r = ape_cpu[p % ratio]
                kv_all = torch.cat([r[:, 0, :], r[:, 1, :]], dim=-1)
                gate_ca = r[:, 2, :] - ape_r[:, :head_dim]
                gate_cb = r[:, 3, :] - ape_r[:, head_dim : 2 * head_dim]
                gate_all = torch.cat([gate_ca, gate_cb], dim=-1)
                buf_kv = kv_all.to(target).contiguous().to(dev)
                buf_gate = gate_all.to(target).contiguous().to(dev)
            st.update(next_pos=P, buf_kv=buf_kv, buf_gate=buf_gate,
                      buf_start=buf_start, prior_kv=prior_kv,
                      prior_gate=prior_gate, entry_count=st.get("entry_count", 0))
        else:
            buf_kv = buf_gate = None
            buf_start = last_b + 1
            if buf_start < P:
                p = torch.arange(buf_start, P, dtype=torch.long)
                r = rows[buf_start - lo : P - lo]
                ape_r = ape_cpu[p % ratio]
                buf_kv = r[:, 0, :].contiguous().to(dev)
                buf_gate = (r[:, 1, :] - ape_r).contiguous().to(dev)
            st.update(next_pos=P, buf_kv=buf_kv, buf_gate=buf_gate,
                      buf_start=buf_start, prior_kv=None, prior_gate=None,
                      entry_count=st.get("entry_count", 0))

    def _compress_windows(
        self,
        compressor,
        kv_score: torch.Tensor,
        forward_batch,
        segments,
        layer_id: int,
        name: str,
    ) -> None:
        """Apply the CSA/HCA window compression and store entries in the pool.

        kv_score: [T, 2 * coff * head_dim] projections (kv in the first half,
        gate in the second) for every row of the batch.
        """
        ratio = compressor.ratio
        head_dim = compressor.head_dim
        overlap = bool(compressor.overlap)
        dev = kv_score.device
        req_to_token = self.req_to_token_pool.req_to_token
        if name == "indexer":
            out_pool = self.token_to_kv_pool.get_index_k_buffer_tpu(layer_id)
        else:
            out_pool = self.token_to_kv_pool.get_extra_key_buffer_tpu(layer_id)
        norm_w = compressor.norm.weight
        norm_eps = compressor.norm.variance_epsilon
        # APE: checkpoints store [ratio, coff * head_dim]. Upstream the
        # "hotfix" rearranges it (split the head_dim halves, stack 2*ratio
        # rows) and the kernel reads [coff * ratio, head_dim] slots. Here the
        # raw layout is consumed directly: Ca slots come from the first
        # head_dim half, Cb slots from the second.
        ape = compressor.ape.detach().to(dev).float()
        af = ape.view(ratio, -1)
        converted = getattr(compressor, "ape_converted", False)
        if overlap:
            if converted:
                # hotfix layout: [2*ratio, head_dim] viewed row-major
                b2 = ape.view(-1, head_dim)
                bias_ca = b2[:ratio]
                bias_cb = b2[ratio : 2 * ratio]
            else:
                bias_ca = af[:, :head_dim]  # [ratio, head_dim]
                bias_cb = af[:, head_dim : 2 * head_dim]
        else:
            bias_ca = None
            bias_cb = (
                ape.view(-1, head_dim)[:ratio]
                if converted
                else af[:, :head_dim]
            )

        for seg in segments:
            rows = seg["rows"]
            n = len(rows)
            seg_pos = seg["positions"]
            req_slot = seg["req_slot"]
            first_pos = int(seg_pos[0])
            self._fused_release_host(compressor, layer_id, req_slot, name, first_pos)
            st = self._state(layer_id, req_slot, name)
            if st["next_pos"] is not None and st["next_pos"] != first_pos:
                st.update(next_pos=None, buf_kv=None, buf_gate=None,
                          prior_kv=None, prior_gate=None, entry_count=0)
            if st["next_pos"] is None:
                st["next_pos"] = first_pos
            kv = kv_score[rows]
            win_op = (
                overlap
                and ratio == 4
                and head_dim in (512, 128)
                and hasattr(torch.ops, "my_ops")
                and hasattr(torch.ops.my_ops, "dsv4_win_build")
            )
            if win_op:
                wb_args = self._win_build_args(compressor, ratio, head_dim, dev)
                if wb_args is None:
                    win_op = False
            kv_dtype = torch.bfloat16 if win_op else torch.float32
            kv_main = kv[:, : head_dim * (2 if overlap else 1)].to(kv_dtype)
            gate_main = kv[:, head_dim * (2 if overlap else 1) :].to(kv_dtype)
            if st["buf_kv"] is not None:
                kv_main = torch.cat([st["buf_kv"], kv_main], dim=0)
                gate_main = torch.cat([st["buf_gate"], gate_main], dim=0)
                buf_start = st["buf_start"]
            else:
                buf_start = first_pos
            # A window closes on the last token of a global ratio-block:
            # positions [k*ratio, (k+1)*ratio), closing at (k+1)*ratio - 1.
            pad = (-buf_start) % ratio
            usable = ((kv_main.shape[0] - pad) // ratio) * ratio
            if usable < 0:
                usable = 0
            if usable == 0:
                st["buf_kv"] = kv_main
                st["buf_gate"] = gate_main
                st["buf_start"] = buf_start
                st["next_pos"] += n
                continue
            chunk_kv = kv_main[pad : pad + usable]
            chunk_gate = gate_main[pad : pad + usable]
            # Keep any mid-window prefix plus the leftover tail buffered for
            # the next call (pad is 0 for request-local buffers starting at a
            # ratio boundary, which is the normal case).
            if pad > 0:
                rest_kv = torch.cat([kv_main[:pad], kv_main[pad + usable :]], dim=0)
                rest_gate = torch.cat(
                    [gate_main[:pad], gate_main[pad + usable :]], dim=0
                )
                st["buf_kv"] = rest_kv
                st["buf_gate"] = rest_gate
                st["buf_start"] = buf_start
            else:
                rest_kv = kv_main[pad + usable :]
                rest_gate = gate_main[pad + usable :]
                st["buf_kv"] = rest_kv if rest_kv.shape[0] else None
                st["buf_gate"] = rest_gate if rest_gate.shape[0] else None
                st["buf_start"] = buf_start + pad + usable
            n_windows = usable // ratio
            window_start = buf_start + pad
            if win_op:
                tables = self._win_build_tables(
                    compressor, window_start + usable + 1, dev
                )
                if tables is not None:
                    bias, gamma = wb_args
                    prior_kv = st["prior_kv"]
                    prior_gate = st["prior_gate"]
                    if prior_kv is not None:
                        prior_kv = (
                            prior_kv.reshape(1, ratio, head_dim)
                            .to(torch.bfloat16)
                            .contiguous()
                        )
                        prior_gate = (
                            prior_gate.reshape(1, ratio, head_dim)
                            .to(torch.bfloat16)
                            .contiguous()
                        )
                    out, ov_kv, ov_gate = torch.ops.my_ops.dsv4_win_build(
                        chunk_kv.reshape(1, usable, 2 * head_dim).contiguous(),
                        chunk_gate.reshape(1, usable, 2 * head_dim).contiguous(),
                        bias,
                        prior_kv,
                        prior_gate,
                        gamma,
                        tables[0],
                        tables[1],
                        int(window_start),
                        float(norm_eps),
                    )
                    compressed = out.reshape(n_windows, head_dim)
                    st["prior_kv"] = ov_kv
                    st["prior_gate"] = ov_gate
                    w_pos = (
                        torch.arange(n_windows, dtype=torch.int32, device=dev) * ratio
                        + window_start
                    )
                    last_positions = (
                        torch.arange(n_windows, dtype=torch.int32, device=dev) * ratio
                        + window_start
                        + ratio
                        - 1
                    )
                    full_loc = req_to_token[req_slot, last_positions].long()
                    slots = full_loc // ratio
                    out_pool[slots.to(torch.int32)] = compressed
                    st["entry_count"] += n_windows
                    st["next_pos"] += n
                    continue
            if overlap:
                ckv = chunk_kv.view(n_windows, ratio, 2 * head_dim)
                cgate = chunk_gate.view(n_windows, ratio, 2 * head_dim)
                new_kv = ckv.new_zeros(n_windows, 2 * ratio, head_dim)
                new_gate = cgate.new_full((n_windows, 2 * ratio, head_dim), float("-inf"))
                # Current window's Cb series goes to the second half.
                new_kv[:, ratio:] = ckv[..., head_dim:]
                new_gate[:, ratio:] = cgate[..., head_dim:] + bias_cb.unsqueeze(0)
                # Previous window's Ca series goes to the first half.
                if n_windows > 1:
                    new_kv[1:, :ratio] = ckv[:-1, :, :head_dim]
                    new_gate[1:, :ratio] = cgate[:-1, :, :head_dim] + bias_ca.unsqueeze(0)
                if st["prior_kv"] is not None:
                    new_kv[0, :ratio] = st["prior_kv"].to(new_kv.dtype)
                    new_gate[0, :ratio] = st["prior_gate"].to(new_gate.dtype)
                st["prior_kv"] = ckv[-1, :, :head_dim].clone()
                st["prior_gate"] = (cgate[-1, :, :head_dim] + bias_ca).clone()
                # softmax over the 2*ratio slots per head dim
                g = torch.softmax(new_gate, dim=1)
                compressed = (new_kv * g).sum(dim=1)
            else:
                ckv = chunk_kv.view(n_windows, ratio, head_dim)
                cgate = chunk_gate.view(n_windows, ratio, head_dim)
                cgate = cgate + bias_cb.unsqueeze(0)
                g = torch.softmax(cgate, dim=1)
                compressed = (ckv * g).sum(dim=1)
            compressed = tpu_ops.rms_norm(compressed, norm_w, norm_eps)
            w_pos = torch.arange(n_windows, dtype=torch.int32, device=dev) * ratio + window_start
            rope_dim = 64
            fast = None
            if compressed.dtype == torch.bfloat16:
                fast = tpu_ops.rope_interleaved_positions(
                    compressed.unsqueeze(1), compressor.freqs_cis, w_pos, rope_dim
                )
            if fast is not None:
                compressed = fast.squeeze(1)
            else:
                cos, sin = self._window_rope_tables(compressor, w_pos)
                compressed = tpu_ops.apply_rope_tail(
                    compressed, cos, sin, cos.shape[-1] * 2, inplace=False
                ).to(torch.bfloat16)
            last_positions = (
                torch.arange(n_windows, dtype=torch.int32, device=dev) * ratio
                + window_start
                + ratio
                - 1
            )
            full_loc = req_to_token[req_slot, last_positions].long()
            slots = full_loc // ratio
            out_pool[slots.to(torch.int32)] = compressed
            st["entry_count"] += n_windows
            st["next_pos"] += n

    def _window_rope_tables(self, compressor, positions: torch.Tensor):
        return tpu_ops.rope_tables_for_positions(
            compressor.freqs_cis, positions, self.device
        )

    def forward_core_compressor(
        self, x: torch.Tensor, forward_batch, layer_id: int, compressor
    ) -> None:
        if forward_batch.forward_mode.is_idle() or x.shape[0] == 0:
            return
        meta = self.forward_metadata or self._build_rows(forward_batch)
        t0 = profile.start()
        if self._try_compress_decode_fused(
            compressor, x, forward_batch, meta, layer_id, "compressor"
        ):
            profile.mark("comp_windows", t0)
            return
        kv_score = compressor.compute_kv_score(x, forward_batch)
        t0 = profile.mark("comp_score", t0)
        self._compress_windows(compressor, kv_score, forward_batch, meta["segments"], layer_id, "compressor")
        profile.mark("comp_windows", t0)

    def forward_indexer_compressor(
        self, x: torch.Tensor, forward_batch, layer_id: int, compressor
    ) -> None:
        if forward_batch.forward_mode.is_idle() or x.shape[0] == 0:
            return
        meta = self.forward_metadata or self._build_rows(forward_batch)
        t0 = profile.start()
        if self._try_compress_decode_fused(
            compressor, x, forward_batch, meta, layer_id, "indexer"
        ):
            profile.mark("comp_index_windows", t0)
            return
        kv_score = compressor.compute_kv_score(x, forward_batch)
        t0 = profile.mark("comp_index_score", t0)
        self._compress_windows(compressor, kv_score, forward_batch, meta["segments"], layer_id, "indexer")
        profile.mark("comp_index_windows", t0)

    # ---- C4 indexer ----

    def forward_c4_indexer(
        self,
        *,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        forward_batch,
        c4_indexer,
        alt_streams=None,
        enable_multi_stream: bool = False,
        q_lora_ready=None,
        skip_compressor: bool = False,
        q_lora_quant=None,
    ) -> None:
        if forward_batch.forward_mode.is_idle() or x.shape[0] == 0:
            return
        meta = self.forward_metadata or self._build_rows(forward_batch)
        segments = meta["segments"]
        layer_id = c4_indexer.layer_id
        ratio = c4_indexer.compressor.ratio
        index_topk = c4_indexer.index_topk
        meta_rows = meta["rows"]
        selection: List[Optional[torch.Tensor]] = [None] * x.shape[0]
        empty = torch.empty(0, dtype=torch.int32, device=self.device)
        needs_scores = any(
            max(((p + 1) // ratio for p in seg["positions"]), default=0) > index_topk
            for seg in segments
        )
        # Compressor writes into the persistent indexer pool, which later steps
        # read once selection truncates; only skip when the whole model context
        # fits in index_topk blocks so truncation can never happen.
        if not skip_compressor and not (
            not needs_scores and self.max_context_len // ratio <= index_topk
        ):
            self.forward_indexer_compressor(
                x, forward_batch, layer_id, c4_indexer.compressor
            )
        if not needs_scores:
            # Causal: every closed block is selected, so neither the scores
            # nor the indexer query projection are needed at all.
            for seg in segments:
                for i, r in enumerate(seg["rows"]):
                    thr = (seg["positions"][i] + 1) // ratio
                    if thr <= 0:
                        selection[r] = empty
                    elif ratio == 4:
                        selection[r] = meta_rows[r]["csa_slots"][:thr]
                    else:
                        selection[r] = empty
            self._c4_selection[layer_id] = selection
            return
        positions = forward_batch.positions
        if positions is None:
            pos_list = []
            for seg in segments:
                pos_list.extend(seg["positions"])
            positions = torch.tensor(pos_list, dtype=torch.int64).to(self.device)
        # q: [T, n_heads, index_head_dim] roped (trailing 64), weights scaled.
        q_t = q_lora
        if q_lora_quant is not None:
            q_t = q_lora_quant[0] if isinstance(q_lora_quant, tuple) else q_lora_quant
        weights = c4_indexer.compute_weights(x, skip_scale=True)  # [T, n_heads]
        q, weights = c4_indexer.compute_q(q_t, positions, weights)
        if isinstance(q, tuple):
            q = q[0]
        q = q.to(torch.bfloat16)
        n_heads = q.shape[1]
        index_pool = self.token_to_kv_pool.get_index_k_buffer_tpu(layer_id)
        req_to_token = self.req_to_token_pool.req_to_token
        # Dense [T, K] selection (physical slot ids, -1 padded) consumed by the
        # fused prefill/decode ops; also the per-row fallback source.
        K = index_topk
        T_total = x.shape[0]
        dense_cpu = torch.full((T_total, K), -1, dtype=torch.int32)
        lens_cpu = torch.zeros(T_total, dtype=torch.int32)
        score_chunk = 512
        for seg in segments:
            rows = seg["rows"]
            seg_pos = seg["positions"]
            req_slot = seg["req_slot"]
            thresholds = [(p + 1) // ratio for p in seg_pos]
            max_w = max(thresholds) if thresholds else 0
            if max_w <= 0:
                continue
            thr_t = torch.tensor(thresholds, dtype=torch.int64)
            lens_row = torch.clamp(thr_t, max=K).to(torch.int32)
            rows_t = torch.tensor(rows, dtype=torch.long)
            lens_cpu[rows_t] = lens_row
            last_positions = (
                torch.arange(max_w, dtype=torch.int64) * ratio + (ratio - 1)
            )
            last_positions = last_positions.to(self.device)
            full_loc = req_to_token[req_slot, last_positions].to(torch.int64)
            slots = full_loc // ratio  # [max_w]
            slots_cpu = tpu_ops.to_host(slots.to(torch.int32)).to(torch.int64)
            n_rows = len(rows)
            need = thr_t > index_topk
            if bool(need.any()):
                need_idx = [i for i in range(n_rows) if bool(need[i])]
                need_rows = [rows[i] for i in need_idx]
                keys_t = index_pool.index_select(0, slots).t()  # [D, max_w]
                q_need = q[need_rows]  # [n_need, H, D]
                w_need = weights[need_rows].float().squeeze(-1)  # [n_need, H]
                n_need = len(need_rows)
                parts = []
                for c0 in range(0, n_need, score_chunk):
                    c1 = min(c0 + score_chunk, n_need)
                    q_c = q_need[c0:c1].contiguous().reshape(
                        (c1 - c0) * n_heads, -1
                    )
                    # weight_scale (softmax_scale * n_heads**-0.5) is already
                    # folded into `weights` by the indexer Q path.
                    s = torch.matmul(q_c, keys_t).float().view(
                        c1 - c0, n_heads, max_w
                    )
                    sc = (F.relu(s) * w_need[c0:c1].unsqueeze(-1)).sum(dim=1)
                    parts.append(sc)
                scores_dev = parts[0] if len(parts) == 1 else torch.cat(parts, 0)
                scores_h = tpu_ops.to_host(scores_dev)  # CPU [n_need, max_w]
                thr_need = thr_t[need]
                jw = torch.arange(max_w, dtype=torch.int64)
                masked = scores_h.masked_fill(
                    jw[None, :] >= thr_need[:, None], float("-inf")
                )
                kk = min(K, max_w)
                idx = torch.topk(masked, kk, dim=-1, sorted=False).indices
                valid = idx < thr_need[:, None]
                phys = slots_cpu[idx.clamp(max=max_w - 1)]
                phys = torch.where(
                    valid, phys, torch.full_like(phys, -1)
                ).to(torch.int32)
                seg_dense = torch.full((n_need, K), -1, dtype=torch.int32)
                seg_dense[:, :kk] = phys
                dense_cpu[torch.tensor(need_rows, dtype=torch.long)] = seg_dense
            causal = ~need
            if bool(causal.any()):
                causal_rows = [rows[i] for i in range(n_rows) if bool(causal[i])]
                m = min(K, max_w)
                sl = torch.full((K,), -1, dtype=torch.int64)
                sl[:m] = slots_cpu[:m]
                thr_c = thr_t[causal]
                js = torch.arange(K, dtype=torch.int64)
                block = torch.where(
                    js[None, :] < thr_c[:, None],
                    sl[None, :].expand(thr_c.numel(), -1),
                    torch.full((thr_c.numel(), K), -1, dtype=torch.int64),
                ).to(torch.int32)
                dense_cpu[torch.tensor(causal_rows, dtype=torch.long)] = block
        self._c4_dense[layer_id] = dense_cpu.to(self.device)
        self._c4_dense_lens[layer_id] = lens_cpu
        self._c4_selection[layer_id] = None

    # ---- attention ----

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        compress_ratio: int = 0,
        save_kv_cache: bool = False,
        attn_sink: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_idle():
            return q.new_empty(q.shape[0], q.shape[1], layer.v_head_dim)
        meta = self.forward_metadata or self._build_rows(forward_batch)
        segments = meta["segments"]
        meta_rows = meta["rows"]
        t0 = profile.start()
        layer_id = layer.layer_id
        q = q.to(torch.bfloat16)
        T, H, D = q.shape
        sink = attn_sink if attn_sink is not None else self._default_sink(H)
        sink = sink.float()
        swa_buf = self.token_to_kv_pool.get_swa_raw_buffer(layer_id)
        out = torch.zeros_like(q)
        sel_all = self._c4_selection.get(layer_id) if compress_ratio == 4 else None
        dense_all = self._c4_dense.get(layer_id) if compress_ratio == 4 else None
        dense_lens = self._c4_dense_lens.get(layer_id) if compress_ratio == 4 else None
        for seg in segments:
            rows = seg["rows"]
            c_pool = (
                self.token_to_kv_pool.get_extra_key_buffer_tpu(layer_id)
                if compress_ratio in (4, 128)
                else None
            )
            for r in rows:
                rm = meta_rows[r]
                swa_loc = rm["swa_loc"]
                swa_valid = rm.get("swa_valid")
                if swa_valid is not None and swa_valid < swa_loc.numel():
                    swa_loc = swa_loc[:swa_valid]
                k_swa = swa_buf.index_select(0, swa_loc)  # [w, D]
                keys_list = [k_swa]
                if compress_ratio == 128:
                    hca_slots = rm["hca_slots"]
                    if hca_slots is not None and hca_slots.numel() > 0:
                        keys_list.append(c_pool.index_select(0, hca_slots))
                elif compress_ratio == 4 and (
                    sel_all is not None or dense_all is not None
                ):
                    if sel_all is not None:
                        sel = sel_all[r]
                    else:
                        l = int(dense_lens[r])
                        sel = dense_all[r, :l] if l > 0 else None
                    if sel is not None and sel.numel() > 0:
                        keys_list.append(c_pool.index_select(0, sel))
                keys = torch.cat(keys_list, dim=0)  # [K, D]
                keys_t = keys.t()
                # All H heads in one 2-D matmul (the device shim runs bf16
                # 2-D matmuls natively); sink is one extra softmax column.
                scores = torch.matmul(q[r], keys_t).float() * layer.scaling
                s = torch.cat([scores, sink.view(H, 1)], dim=1)
                s = s - torch.max(s, dim=1, keepdim=True).values
                p = torch.softmax(s, dim=1)[:, :-1].to(torch.bfloat16)
                out[r] = torch.matmul(p, keys).to(torch.bfloat16)
        profile.mark("attn_core", t0)
        return out

    def _default_sink(self, H: int) -> torch.Tensor:
        return torch.zeros(H, dtype=torch.float32, device=self.device)

    def forward_extend(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward_decode(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
