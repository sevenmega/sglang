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
        self._forward_rows: Optional[dict] = None
        # (id(freqs_cis), version, device) -> (rows, cos_tab, sin_tab) bf16 dup tables
        self._win_tables: Dict[tuple, tuple] = {}
        # (layer_id, name) -> fused decode-compressor device state
        self._fused_comp: Dict[tuple, dict] = {}

    # ---- attention backend interface ----

    def init_forward_metadata(self, forward_batch) -> None:
        self.forward_metadata = self._build_rows(forward_batch)
        self._c4_selection = {}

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
        if csa_w > 512 or hca_w > 512:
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

        csa_idx = tier_idx(4, csa_w)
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
        if compress_ratio == 4 and self._c4_needs_scores(forward_batch):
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
        has no notion of a cached prefix), and batch <= 8 (kernel fixed-size
        scalar arrays).
        """
        if not meta.get("segments"):
            return None
        segments = meta["segments"]
        if len(segments) > 8:
            return None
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
        """Run one fused `dsv4_mqa_prefill` launch for a fresh extend batch.

        q is the pre-rope head-normalized query [T, H, 512] bf16 and kv the
        pre-rope normed key [T, 512] bf16. The op applies RoPE to both, scatters
        the roped keys into the SWA cache, attends over the causal 128-band +
        compressed tier with sinks, and applies the inverse output RoPE.
        """
        meta = self.forward_metadata or self._build_rows(forward_batch)
        segments = self._prefill_plan(meta, compress_ratio)
        if segments is None:
            return None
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
        swa_loc = self.get_swa_out_cache_loc(forward_batch)
        if swa_loc.numel() != T:
            return None
        swa_host = tpu_ops.to_host(swa_loc).to(torch.int64).tolist()
        if len(swa_host) != T:
            return None
        req_to_token = self.req_to_token_pool.req_to_token
        blocks_per = []
        rows_ok = True
        max_blocks = 0
        for seg in segments:
            n = len(seg["positions"])
            max_blocks = max(max_blocks, (n + 63) // 64)
            blocks_per.append((seg, n))
        block_table = [[0] * max_blocks for _ in range(len(segments))]
        extra_width = 0
        if compress_ratio in (4, 128):
            ratio = compress_ratio
            for seg, n in blocks_per:
                extra_width = max(extra_width, ((n - 1) + 1) // ratio)
            if extra_width > 512:
                return None
        extra_rows = [[-1] * extra_width for _ in range(T)] if extra_width else None
        row_off = 0
        for ri, (seg, n) in enumerate(blocks_per):
            row_slots = swa_host[row_off : row_off + n]
            # blocks must be 64-slot aligned groups in the SWA pool
            for b in range((n + 63) // 64):
                base = row_slots[b * 64]
                if base % 64 != 0:
                    rows_ok = False
                    break
                for p in range(b * 64, min((b + 1) * 64, n)):
                    if row_slots[p] != base + (p - b * 64):
                        rows_ok = False
                        break
                if not rows_ok:
                    break
                block_table[ri][b] = base // 64
            if not rows_ok:
                break
            for b in range((n + 63) // 64, max_blocks):
                block_table[ri][b] = block_table[ri][(n - 1) // 64]
            if extra_width:
                req_slot = seg["req_slot"]
                row = tpu_ops.to_host(
                    req_to_token[req_slot, :n].to(torch.int64)
                ).tolist()
                for i in range(n):
                    thr = (i + 1) // compress_ratio
                    if thr > extra_width:
                        thr = extra_width
                    if compress_ratio == 4:
                        vals = [row[min(4 * j + 3, n - 1)] // 4 for j in range(thr)]
                    else:
                        vals = [row[min(128 * j + 127, n - 1)] // 128 for j in range(thr)]
                    extra_rows[row_off + i][:thr] = vals
            row_off += n
        if not rows_ok:
            return None
        input_lengths = torch.tensor(
            [n for _, n in blocks_per], dtype=torch.int32, device=dev
        )
        cache_lengths = torch.zeros(
            len(segments), dtype=torch.int32, device=dev
        )
        block_table_t = torch.tensor(block_table, dtype=torch.int32, device=dev)
        save_slots = torch.tensor(swa_host, dtype=torch.int32, device=dev)
        cos, sin = tpu_ops.tiled_rope_tables_for_positions(
            freqs_cis, positions, dev, torch.float32
        )
        q_fp32 = q.float().contiguous()
        swa_buf = self.token_to_kv_pool.get_swa_raw_buffer(layer_id)
        sink = attn_sink.float().contiguous()
        e_args = (None, None, None)
        if extra_width:
            e_idx = torch.tensor(extra_rows, dtype=torch.int32, device=dev)
            pos_host = tpu_ops.to_host(positions).to(torch.int64).tolist()
            e_lens = torch.tensor(
                [(int(p) + 1) // compress_ratio for p in pos_host],
                dtype=torch.int32,
                device=dev,
            )
            e_pool = self.token_to_kv_pool.get_extra_key_buffer_tpu(layer_id)
            e_args = (e_idx, e_lens, e_pool)
        out, _, _ = torch.ops.my_ops.dsv4_mqa_prefill(
            q_fp32,
            kv,
            cos,
            sin,
            input_lengths,
            cache_lengths,
            save_slots,
            block_table_t,
            swa_buf,
            sink,
            e_args[0],
            e_args[1],
            e_args[2],
            128,
            extra_width,
            float(scale),
        )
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
        at position P from its host compressor state."""
        ratio = fstate["ratio"]
        coff = fstate["coff"]
        head_dim = fstate["head_dim"]
        sbs = fstate["sbs"]
        max_sb = sbt_d.shape[1]
        dev = fstate["state"].device
        state_flat = fstate["state"].view(-1, head_dim)
        sbt_row = sbt_d[row]
        # Host state lives on the device; bring the pieces to the CPU for the
        # per-token arithmetic and move only the final rows back.
        prior_kv = st["prior_kv"]
        prior_gate = st["prior_gate"]
        if prior_kv is not None:
            if prior_gate is None:
                return False
            prior_kv = prior_kv.detach().cpu().reshape(-1, head_dim)
            prior_gate = prior_gate.detach().cpu().reshape(-1, head_dim)
            if prior_kv.shape[0] != ratio or prior_gate.shape[0] != ratio:
                return False
        buf_kv = st["buf_kv"]
        buf_gate = st["buf_gate"]
        if buf_kv is not None:
            buf_kv = buf_kv.detach().cpu()
            buf_gate = buf_gate.detach().cpu()
        buf_start = st["buf_start"]
        buf_len = 0 if buf_kv is None else buf_kv.shape[0]
        if buf_len > 0 and buf_start + buf_len != P:
            return False
        ape_cpu = ape_d.cpu()

        def state_slots(positions):
            pos_t = torch.tensor(positions, dtype=torch.int32, device=dev)
            wblk = (pos_t // sbs).to(torch.int32)
            woff = (pos_t % sbs).to(torch.int32)
            blk = sbt_row.index_select(0, wblk).to(torch.int64)
            return (blk * sbs + woff.to(torch.int64)).to(torch.int64)

        def write(positions, chan_vals):
            if not positions:
                return
            slots = state_slots(positions)
            for c, vals in chan_vals:
                idx = (slots * (2 * coff) + c).to(torch.int32)
                state_flat[idx] = vals.to(device=dev, dtype=torch.float32)

        if ratio == 4:
            # Older window group [B-7..B-4]: Ca only (gate already biased).
            if prior_kv is not None:
                # Older window group of the next closing window at boundary B.
                B = ((P + ratio) // ratio) * ratio - 1
                prior_pos = [B - 2 * ratio + 1 + i for i in range(ratio)]
                keep = [i for i, p in enumerate(prior_pos) if p >= 0]
                if keep:
                    write(
                        [prior_pos[i] for i in keep],
                        [
                            (0, prior_kv[keep]),
                            (2, prior_gate[keep]),
                        ],
                    )
            if buf_len > 0:
                pos_list = list(range(buf_start, P))
                if buf_kv.shape[1] != 2 * head_dim:
                    return False
                p_t = torch.tensor(pos_list, dtype=torch.long)
                ape_r = ape_cpu[p_t % ratio]
                gate_ca = buf_gate[:, :head_dim].float() + ape_r[:, :head_dim]
                gate_cb = buf_gate[:, head_dim:].float() + ape_r[:, head_dim:]
                write(
                    pos_list,
                    [
                        (0, buf_kv[:, :head_dim]),
                        (1, buf_kv[:, head_dim:]),
                        (2, gate_ca),
                        (3, gate_cb),
                    ],
                )
        else:
            if buf_len > 0:
                pos_list = list(range(buf_start, P))
                if buf_kv.shape[1] != head_dim:
                    return False
                p_t = torch.tensor(pos_list, dtype=torch.long)
                ape_r = ape_cpu[p_t % ratio]
                gate = buf_gate.float() + ape_r
                write(
                    pos_list,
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
        for seg in segments:
            rows = seg["rows"]
            seg_pos = seg["positions"]
            req_slot = seg["req_slot"]
            thresholds = [(p + 1) // ratio for p in seg_pos]
            max_w = max(thresholds) if thresholds else 0
            if max_w <= 0:
                for r in rows:
                    selection[r] = empty
                continue
            if ratio == 4 and max_w <= index_topk:
                for i, r in enumerate(rows):
                    selection[r] = meta_rows[r]["csa_slots"][: thresholds[i]]
                continue
            last_positions = torch.arange(max_w, dtype=torch.int64) * ratio + (ratio - 1)
            last_positions = last_positions.to(self.device)
            full_loc = req_to_token[req_slot, last_positions].to(torch.int64)
            slots = full_loc // ratio
            keys = index_pool.index_select(0, slots)  # [max_w, 128] bf16
            keys_t = keys.t()
            w_seg = weights[rows].float().squeeze(-1)  # [n, H]
            n_rows = len(rows)
            q_flat = q[rows].reshape(n_rows * n_heads, -1).bfloat16()
            s = torch.matmul(q_flat, keys_t).float().view(n_rows, n_heads, max_w)
            # weight_scale (softmax_scale * n_heads**-0.5) is already folded
            # into `weights` by the indexer Q path.
            scores = (F.relu(s) * w_seg.unsqueeze(-1)).sum(dim=1)
            # Host top-k only for long contexts where the causal set exceeds
            # the index_topk budget.
            scores_h = tpu_ops.to_host(scores)
            slots_h = tpu_ops.to_host(slots).tolist()
            for i, r in enumerate(rows):
                thr = thresholds[i]
                row_scores = scores_h[i, :thr].clone()
                if thr <= index_topk:
                    sel = torch.arange(thr, dtype=torch.int64)
                else:
                    _, idx = torch.topk(row_scores, index_topk, dim=-1, sorted=False)
                    sel = idx.to(torch.int64)
                selection[r] = torch.tensor(
                    [slots_h[int(j)] for j in sel.tolist()],
                    dtype=torch.int32,
                    device=self.device,
                )
        self._c4_selection[layer_id] = selection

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
        for seg in segments:
            rows = seg["rows"]
            c_pool = (
                self.token_to_kv_pool.get_extra_key_buffer_tpu(layer_id)
                if compress_ratio in (4, 128)
                else None
            )
            for r in rows:
                rm = meta_rows[r]
                k_swa = swa_buf.index_select(0, rm["swa_loc"])  # [w, D]
                keys_list = [k_swa]
                if compress_ratio == 128:
                    hca_slots = rm["hca_slots"]
                    if hca_slots is not None and hca_slots.numel() > 0:
                        keys_list.append(c_pool.index_select(0, hca_slots))
                elif compress_ratio == 4 and sel_all is not None:
                    sel = sel_all[r]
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
