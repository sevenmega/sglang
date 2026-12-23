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
        return dict(segments=segments, rows=rows_meta)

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
        if not skip_compressor:
            self.forward_indexer_compressor(
                x, forward_batch, layer_id, c4_indexer.compressor
            )
        ratio = c4_indexer.compressor.ratio
        index_topk = c4_indexer.index_topk
        meta_rows = meta["rows"]
        selection: List[Optional[torch.Tensor]] = [None] * x.shape[0]
        empty = torch.empty(0, dtype=torch.int32, device=self.device)
        needs_scores = any(
            max(((p + 1) // ratio for p in seg["positions"]), default=0) > index_topk
            for seg in segments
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
