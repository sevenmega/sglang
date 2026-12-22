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
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

logger = logging.getLogger(__name__)

_DEV_TYPES = ("tpu", "privateuseone")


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
        return dict(segments=segments)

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
            st = self._state(layer_id, req_slot, name)
            if st["next_pos"] is not None and st["next_pos"] != first_pos:
                st.update(next_pos=None, buf_kv=None, buf_gate=None,
                          prior_kv=None, prior_gate=None, entry_count=0)
            if st["next_pos"] is None:
                st["next_pos"] = first_pos
            kv = kv_score[rows]
            kv_main = kv[:, : head_dim * (2 if overlap else 1)].float()
            gate_main = kv[:, head_dim * (2 if overlap else 1) :].float()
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
            w_pos = torch.arange(n_windows, dtype=torch.int64) * ratio + window_start
            w_pos = w_pos.to(dev)
            cos, sin = self._window_rope_tables(compressor, w_pos)
            compressed = tpu_ops.apply_rope_tail(
                compressed, cos, sin, cos.shape[-1] * 2, inplace=False
            ).to(torch.bfloat16)
            last_positions = (
                torch.arange(n_windows, dtype=torch.int64) * ratio
                + window_start
                + ratio
                - 1
            ).to(dev)
            full_loc = req_to_token[req_slot, last_positions].long()
            slots = full_loc // ratio
            out_pool[slots.to(torch.int32)] = compressed
            st["entry_count"] += n_windows
            st["next_pos"] += n

    def _window_rope_tables(self, compressor, positions: torch.Tensor):
        freqs = compressor.freqs_cis
        cos_h, sin_h = tpu_ops.host_cos_sin(freqs)
        pos_h = tpu_ops.to_host(positions).to(torch.int64)
        return cos_h.index_select(0, pos_h).to(self.device), sin_h.index_select(0, pos_h).to(self.device)

    def forward_core_compressor(
        self, x: torch.Tensor, forward_batch, layer_id: int, compressor
    ) -> None:
        if forward_batch.forward_mode.is_idle() or x.shape[0] == 0:
            return
        meta = self.forward_metadata or self._build_rows(forward_batch)
        kv_score = compressor.compute_kv_score(x, forward_batch)
        self._compress_windows(compressor, kv_score, forward_batch, meta["segments"], layer_id, "compressor")

    def forward_indexer_compressor(
        self, x: torch.Tensor, forward_batch, layer_id: int, compressor
    ) -> None:
        if forward_batch.forward_mode.is_idle() or x.shape[0] == 0:
            return
        meta = self.forward_metadata or self._build_rows(forward_batch)
        kv_score = compressor.compute_kv_score(x, forward_batch)
        self._compress_windows(compressor, kv_score, forward_batch, meta["segments"], layer_id, "indexer")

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
        if not skip_compressor:
            self.forward_indexer_compressor(
                x, forward_batch, layer_id, c4_indexer.compressor
            )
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
        ratio = c4_indexer.compressor.ratio
        index_topk = c4_indexer.index_topk
        selection: List[Optional[torch.Tensor]] = [None] * q.shape[0]
        for seg in segments:
            rows = seg["rows"]
            seg_pos = seg["positions"]
            req_slot = seg["req_slot"]
            thresholds = [(p + 1) // ratio for p in seg_pos]
            max_w = max(thresholds) if thresholds else 0
            if max_w <= 0:
                for r in rows:
                    selection[r] = torch.empty(0, dtype=torch.int64)
                continue
            last_positions = torch.arange(max_w, dtype=torch.int64) * ratio + (ratio - 1)
            last_positions = last_positions.to(self.device)
            full_loc = req_to_token[req_slot, last_positions].to(torch.int64)
            slots = full_loc // ratio
            keys = index_pool.index_select(0, slots).float()  # [max_w, 128]
            q_seg = q[rows].float()  # [n, H, 128]
            w_seg = weights[rows].float().squeeze(-1)  # [n, H]
            n_rows = len(rows)
            scores = torch.zeros(n_rows, max_w, dtype=torch.float32, device=self.device)
            for h in range(n_heads):
                # 2-D bf16 matmul via the device shim
                s = torch.matmul(
                    q_seg[:, h, :].bfloat16(), keys.bfloat16().t().contiguous()
                ).float()
                # weight_scale (softmax_scale * n_heads**-0.5) is already
                # folded into `weights` by the indexer Q path.
                s = F.relu(s)
                scores = scores + s * w_seg[:, h : h + 1]
            # Causal mask and host top-k (small tensors; matches the adapter).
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
                    [slots_h[int(j)] for j in sel.tolist()], dtype=torch.int64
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
        layer_id = layer.layer_id
        q = q.to(torch.bfloat16)
        T, H, D = q.shape
        sink = attn_sink if attn_sink is not None else self._default_sink(H)
        sink = sink.float()
        swa_buf = self.token_to_kv_pool.get_swa_raw_buffer(layer_id)
        mapping = self.token_to_kv_pool.full_to_swa_index_mapping
        req_to_token = self.req_to_token_pool.req_to_token
        sw = self.sliding_window
        out = torch.zeros_like(q)
        sel_all = self._c4_selection.get(layer_id) if compress_ratio == 4 else None
        for seg in segments:
            rows = seg["rows"]
            seg_pos = seg["positions"]
            req_slot = seg["req_slot"]
            c_pool = (
                self.token_to_kv_pool.get_extra_key_buffer_tpu(layer_id)
                if compress_ratio in (4, 128)
                else None
            )
            for i, r in enumerate(rows):
                pos = int(seg_pos[i])
                q_row = q[r]  # [H, D]
                # SWA window keys, newest positions first.
                kpos = torch.arange(pos, max(pos - sw + 1, 0) - 1, -1, dtype=torch.int64)
                kpos_dev = kpos.to(self.device)
                full_loc = req_to_token[req_slot, kpos_dev].long()
                if mapping is not None:
                    swa_loc = mapping[full_loc].long()
                else:
                    swa_loc = full_loc
                k_swa = swa_buf.index_select(0, swa_loc.to(torch.int32))  # [w, D]
                keys_list = [k_swa]
                if compress_ratio == 128:
                    thr = (pos + 1) // 128
                    if thr > 0:
                        last_positions = (
                            torch.arange(thr, dtype=torch.int64) * 128 + 127
                        ).to(self.device)
                        cloc = (
                            req_to_token[req_slot, last_positions].long() // 128
                        )
                        k_comp = c_pool.index_select(0, cloc.to(torch.int32))
                        keys_list.append(k_comp)
                elif compress_ratio == 4 and sel_all is not None:
                    sel = sel_all[r]
                    if sel is not None and sel.numel() > 0:
                        k_comp = c_pool.index_select(
                            0, sel.to(self.device).to(torch.int32)
                        )
                        keys_list.append(k_comp)
                keys = torch.cat(keys_list, dim=0)  # [K, D]
                K = keys.shape[0]
                keys_t = keys.t().contiguous()
                outs = []
                for h in range(H):
                    qh = q_row[h : h + 1]  # [1, D]
                    s = torch.matmul(qh, keys_t).float()  # [1, K]
                    s = s.view(K) * layer.scaling
                    s = torch.cat(
                        [s, sink[h].float().view(1)], dim=0
                    )
                    s = s - s.max()
                    p = torch.softmax(s, dim=-1)[:-1].to(torch.bfloat16)
                    oh = torch.matmul(p.unsqueeze(0), keys).to(torch.bfloat16)
                    outs.append(oh)
                out[r] = torch.cat(outs, dim=0)
        return out

    def _default_sink(self, H: int) -> torch.Tensor:
        return torch.zeros(H, dtype=torch.float32, device=self.device)

    def forward_extend(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward_decode(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
