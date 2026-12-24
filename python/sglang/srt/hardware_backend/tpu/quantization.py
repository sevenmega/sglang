"""FP8 quantization methods for the SG2260E TPU.

The device has no FP8 matmul, so dense FP8 linears are dequantized (128x128
blocks, the V4 checkpoint layout) to bfloat16 once after loading, and the MoE
keeps its native FP8 weights and runs the routed experts through the PPL
``fused_moe_w8a8_ep`` kernel when shapes allow, or a bf16 torch reference
otherwise.

Weight loading itself is unchanged from the CUDA ``Fp8LinearMethod`` /
``Fp8MoEMethod`` (same parameters and scales, so every model weight loader
keeps working); only ``process_weights_after_loading`` and ``apply`` differ.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
)
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod, Fp8MoEMethod

QUANT_BLOCK = 128
_MOE_BUFS = {}


def _dequant_block_fp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[N, K] fp8 + [N/128, K/128] fp32 block scales -> [N, K] bf16.

    Runs on the CPU over the checkpoint tensor (the load path hands the
    parameters already placed on the device; the block dequant is done before
    the move by the loader, see ``_stage_fp8_param``).
    """
    if weight.dtype != torch.float8_e4m3fn:
        return weight
    bn = weight.shape[0] // scale.shape[0] if scale.shape[0] else QUANT_BLOCK
    bk = weight.shape[1] // scale.shape[1] if scale.shape[1] else QUANT_BLOCK
    w = weight.float()
    n_pad = scale.shape[0] * bn - weight.shape[0]
    k_pad = scale.shape[1] * bk - weight.shape[1]
    if n_pad or k_pad:
        w = F.pad(w, (0, k_pad, 0, n_pad))
    s = scale.float().repeat_interleave(bn, dim=0).repeat_interleave(bk, dim=1)
    s = s[: weight.shape[0], : weight.shape[1]]
    return (w * s).to(torch.bfloat16)


def _dequant_on_device(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Same dequant, but from device-resident fp8 + scales (no CPU roundtrip)."""
    if weight.dtype != torch.float8_e4m3fn:
        return weight
    # weight: [N, K]; scale: [N/block_n, K/block_k] (the checkpoint grid,
    # possibly coarser than 128 when the intermediate size is tiny).
    if scale.dim() == 2:
        # weight is [N, K]
        n, k = weight.shape
        bn = n // scale.shape[0]
        bk = k // scale.shape[1]
        w = weight.float()
        s = scale.float().repeat_interleave(bn, dim=0).repeat_interleave(bk, dim=1)
        return (w * s[:n, :k]).to(torch.bfloat16)
    return weight


class TpuFp8LinearMethod(LinearMethodBase):
    """Block-FP8 linear: create/load like CUDA fp8, dequant to bf16 at load."""

    def __init__(self, fp8_method: Fp8LinearMethod):
        self.fp8 = fp8_method
        self.quant_config = fp8_method.quant_config
        self.block_quant = fp8_method.block_quant
        self.weight_block_size = fp8_method.weight_block_size
        self.use_mxfp8 = getattr(fp8_method, "use_mxfp8", False)

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        skip_block_quant_check: bool = False,
        **extra_weight_attrs,
    ):
        self.fp8.create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            skip_block_quant_check=skip_block_quant_check,
            **extra_weight_attrs,
        )

    def _process_fp8_mlp_weight(
        self, layer: torch.nn.Module, weight: torch.Tensor, scale: torch.Tensor
    ) -> bool:
        """Transpose a shared-expert linear's fp8 weight + block scales into
        the layout `mlp_w8a8` reads (``[K, N]`` weight, ``[K/128, N/128]``
        scale), or return False when the shapes are not block-128."""
        kind = layer._tpu_fp8_mlp
        if (
            weight.dim() != 2
            or weight.shape[0] % QUANT_BLOCK
            or weight.shape[1] % QUANT_BLOCK
            or scale.shape
            != (weight.shape[0] // QUANT_BLOCK, weight.shape[1] // QUANT_BLOCK)
        ):
            return False
        n, k = weight.shape
        if kind == "gate_up" and n % (2 * QUANT_BLOCK):
            return False
        if weight.device.type in ("tpu", "privateuseone"):
            torch.tpu.synchronize()
        if kind == "gate_up":
            inter = n // 2
            sb = inter // QUANT_BLOCK
            layer.register_buffer(
                "_tpu_mlp_gate_w", weight[:inter].transpose(0, 1).contiguous(), persistent=False
            )
            layer.register_buffer(
                "_tpu_mlp_up_w", weight[inter:].transpose(0, 1).contiguous(), persistent=False
            )
            layer.register_buffer(
                "_tpu_mlp_gate_s", scale[:sb].transpose(0, 1).contiguous().float(), persistent=False
            )
            layer.register_buffer(
                "_tpu_mlp_up_s", scale[sb:].transpose(0, 1).contiguous().float(), persistent=False
            )
        else:
            layer.register_buffer(
                "_tpu_mlp_down_w", weight.transpose(0, 1).contiguous(), persistent=False
            )
            layer.register_buffer(
                "_tpu_mlp_down_s", scale.transpose(0, 1).contiguous().float(), persistent=False
            )
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight
        scale = getattr(layer, "weight_scale_inv", None)
        if getattr(layer, "_tpu_fp8_mlp", None) is not None:
            if (
                weight.dtype == torch.float8_e4m3fn
                and scale is not None
                and self.block_quant
                and tuple(self.weight_block_size) == (QUANT_BLOCK, QUANT_BLOCK)
                and self._process_fp8_mlp_weight(layer, weight.data, scale.data)
            ):
                # Drop the checkpoint-layout copy; `mlp_w8a8` reads the
                # transposed fp8 buffers directly.
                weight.data = torch.empty(0, dtype=weight.dtype, device=weight.device)
                for attr in ("weight_scale_inv", "weight_scale", "input_scale"):
                    if hasattr(layer, attr):
                        try:
                            setattr(layer, attr, None)
                        except Exception:
                            pass
                return
        if weight.dtype == torch.float8_e4m3fn:
            if scale is not None:
                if getattr(layer, "_tpu_keep_fp8", False):
                    # Retain the fp8 operand + block scales for TPU fused kernels
                    # (e.g. fused_wqa_wqb_wkv_norm_forward) that consume them directly.
                    layer._tpu_fp8_weight = weight.data.detach()
                    layer._tpu_fp8_scale = scale.data.detach()
                w_bf16 = _dequant_block_fp8(weight.data, scale.data)
            else:
                w_bf16 = weight.data.to(torch.bfloat16)
        else:
            w_bf16 = weight.data
        layer.weight = Parameter(w_bf16.contiguous(), requires_grad=False)
        for attr in ("weight_scale_inv", "weight_scale", "input_scale"):
            if hasattr(layer, attr):
                try:
                    setattr(layer, attr, None)
                except Exception:
                    pass

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if isinstance(x, tuple):
            x = x[0]
        out = F.linear(x, layer.weight)
        if bias is not None:
            out = out + bias
        return out


class TpuFp8MoEMethod(FusedMoEMethodBase):
    """Block-FP8 MoE for TPU.

    Weights are created by the CUDA ``Fp8MoEMethod`` so the checkpoint loaders
    are unchanged. After loading, each local expert is dequantized to bf16 and
    the routed experts run as a per-expert reference loop over the routed rows
    (expert-parallel: each rank owns ``num_local_experts`` of the global set,
    and the caller sums the ranks). The shared expert is a plain dense MLP that
    goes through ``TpuFp8LinearMethod``.
    """

    def __init__(self, quant_config):
        self.quant_config = quant_config
        self.fp8 = Fp8MoEMethod(quant_config)
        self.block_quant = self.fp8.block_quant
        self.weight_block_size = quant_config.weight_block_size or [QUANT_BLOCK, QUANT_BLOCK]
        self.moe_runner_config = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self.fp8.create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )

    def create_moe_runner(self, layer: torch.nn.Module, moe_runner_config) -> None:
        self.moe_runner_config = moe_runner_config
        # No runner backend: `FusedMoE.get_moe_runner_backend` returns None,
        # which declares "direct kernel consuming Standard TopK with local
        # expert ids".
        self.runner = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Keep fp8 weights + scales on the device and transpose them once into
        # the layout `fused_moe_w8a8_ep` reads ([E, K, N]); the checkpoint
        # layout is [E, N, K].
        w13 = layer.w13_weight
        w2 = layer.w2_weight
        s13 = getattr(layer, "w13_weight_scale_inv", None)
        s2 = getattr(layer, "w2_weight_scale_inv", None)
        if (
            w13.dtype != torch.float8_e4m3fn
            or w2.dtype != torch.float8_e4m3fn
            or s13 is None
            or s2 is None
        ):
            return
        n_local, w13_up, hidden = w13.shape
        inter = w13_up // 2
        if (
            w13_up % 2
            or inter % QUANT_BLOCK
            or hidden % QUANT_BLOCK
            or s13.shape != (n_local, w13_up // QUANT_BLOCK, hidden // QUANT_BLOCK)
            or s2.shape != (n_local, hidden // QUANT_BLOCK, inter // QUANT_BLOCK)
        ):
            return
        dev = w13.device
        if dev.type in ("tpu", "privateuseone"):
            torch.tpu.synchronize()
        ib = inter // QUANT_BLOCK
        gate_w = w13[:, :inter, :].transpose(1, 2).contiguous()
        up_w = w13[:, inter:, :].transpose(1, 2).contiguous()
        down_w = w2.transpose(1, 2).contiguous()
        gate_s = s13[:, :ib, :].transpose(1, 2).contiguous().float()
        up_s = s13[:, ib:, :].transpose(1, 2).contiguous().float()
        down_s = s2.transpose(1, 2).contiguous().float()
        layer.register_buffer("_tpu_gate_w", gate_w, persistent=False)
        layer.register_buffer("_tpu_up_w", up_w, persistent=False)
        layer.register_buffer("_tpu_down_w", down_w, persistent=False)
        layer.register_buffer("_tpu_gate_s", gate_s, persistent=False)
        layer.register_buffer("_tpu_up_s", up_s, persistent=False)
        layer.register_buffer("_tpu_down_s", down_s, persistent=False)
        layer.register_buffer(
            "_tpu_expert_ids",
            torch.arange(n_local, dtype=torch.int32, device=dev),
            persistent=False,
        )
        layer._tpu_fp8_ep = True
        # Drop the checkpoint-layout copies; only one representation fits.
        for name in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale_inv",
            "w2_weight_scale_inv",
        ):
            p = getattr(layer, name, None)
            if p is not None:
                p.data = torch.empty(0, dtype=p.dtype, device=p.device)

    def apply(self, layer: torch.nn.Module, dispatch_output) -> "CombineInput":
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        topk_weights, topk_ids, _ = topk_output
        cfg = self.moe_runner_config
        swiglu_limit = getattr(cfg, "swiglu_limit", None)
        if swiglu_limit is None:
            swiglu_limit = getattr(layer, "swiglu_limit", None)

        if getattr(layer, "_tpu_fp8_ep", False):
            pre_quant = (
                dispatch_output.hidden_states_pre_quant
                if dispatch_output.format.is_standard()
                else None
            )
            out = _moe_experts_fused(
                x, topk_ids, topk_weights, layer, swiglu_limit, pre_quant=pre_quant
            )
            return StandardCombineInput(hidden_states=out)

        w13 = layer.w13_weight
        w2 = layer.w2_weight
        s13 = getattr(layer, "w13_weight_scale_inv", None)
        s2 = getattr(layer, "w2_weight_scale_inv", None)

        out = _moe_experts_torch(
            x, topk_ids, topk_weights, w13, w2, s13, s2, swiglu_limit
        )
        return StandardCombineInput(hidden_states=out)


def _moe_bufs(batch: int, topk: int, n_local: int, device):
    key = (batch, topk, n_local, str(device))
    bufs = _MOE_BUFS.get(key)
    if bufs is None:
        bufs = (
            torch.empty(n_local, batch, dtype=torch.int32, device=device),
            torch.empty(topk, batch, dtype=torch.bfloat16, device=device),
            torch.empty(n_local, batch, dtype=torch.int8, device=device),
            torch.empty(n_local, batch, topk, dtype=torch.int8, device=device),
        )
        _MOE_BUFS[key] = bufs
    return bufs


def _moe_experts_fused(x, topk_ids, topk_weights, layer, swiglu_limit, pre_quant=None):
    """Routed experts in one `fused_moe_w8a8_ep` launch over this rank's fp8
    weights. `topk_ids` are local ids with -1 for experts on other ranks; the
    kernel matches them against `expert_ids` = 0..n_local-1 and ignores -1.
    `pre_quant` is the caller's shared `(q, scale)` of `x`, reused instead of
    quantizing again."""
    from sglang.srt.hardware_backend.tpu.dsv4 import profile as _prof

    t0 = _prof.start()
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    dev = flat.device
    if pre_quant is None:
        x_q, x_s = torch.ops.my_ops.fp8_quant(flat, -1, QUANT_BLOCK, None, None)
    else:
        x_q, x_s = pre_quant
    idx = topk_ids.reshape(flat.shape[0], -1).to(torch.int32).contiguous()
    wts = topk_weights.reshape(flat.shape[0], -1).to(torch.bfloat16).contiguous()
    n_local = layer._tpu_gate_w.shape[0]
    sel_mid, w_mid, gather, mask = _moe_bufs(
        flat.shape[0], idx.shape[1], n_local, dev
    )
    out = torch.zeros(
        flat.shape[0], flat.shape[1], dtype=torch.bfloat16, device=dev
    )
    limit = None if swiglu_limit is None else float(swiglu_limit)
    torch.ops.my_ops.fused_moe_w8a8_ep(
        out,
        x_q,
        x_s,
        None,
        None,
        layer._tpu_gate_w,
        layer._tpu_up_w,
        layer._tpu_down_w,
        layer._tpu_gate_s,
        layer._tpu_up_s,
        layer._tpu_down_s,
        idx,
        wts,
        layer._tpu_expert_ids,
        None,
        sel_mid,
        w_mid,
        gather,
        mask,
        QUANT_BLOCK,
        n_local,
        idx.shape[1],
        True,
        8,
        4,
        None,
        None,
        None,
        False,
        limit,
    )
    _prof.mark("moe_experts", t0)
    return out.view_as(x)


def _expert_bf16(w, s, e):
    we = w[e]
    if we.dtype == torch.float8_e4m3fn:
        return _dequant_on_device(we, s[e])
    return we


def _moe_experts_torch(x, topk_ids, topk_weights, w13, w2, s13, s2, swiglu_limit):
    """Reference MoE over this rank's local experts.

    ``topk_ids`` are local ids (the StandardDispatcher maps global ids to local
    ones and uses -1 for experts owned by other ranks; the MoE block's
    all-reduce sums the ranks).
    """
    n_local = w13.shape[0]
    top_k = topk_ids.shape[1]
    out = torch.zeros_like(x)
    # Note: with moe_tp_size > 1 and ep_size == 1, w13/w2 hold the local
    # intermediate shard and every expert is local; the caller all-reduces.
    # Routing table to host (tiny: [T, k]); the device has no nonzero-loop that
    # is cheap, and each expert's rows are gathered on device.
    dev = x.device
    if dev.type in ("tpu", "privateuseone"):
        # Device-to-host reads are not ordered against the compute stream;
        # wait for the router's topk before reading the routing table (the
        # adapter saw allocator poison as expert ids without it).
        torch.tpu.synchronize()
    idx_host = topk_ids.detach().to("cpu", dtype=torch.int64).tolist()
    wts_host = topk_weights.detach().float().to("cpu")
    per_expert: dict = {}
    for t, row in enumerate(idx_host):
        for slot, e in enumerate(row):
            if 0 <= e < n_local:
                per_expert.setdefault(int(e), []).append((t, slot))
    for e, pairs in per_expert.items():
        tok_h = torch.tensor([p[0] for p in pairs], dtype=torch.int64)
        slot_h = torch.tensor([p[1] for p in pairs], dtype=torch.int64)
        tok = tok_h.to(dev)
        rows = x.index_select(0, tok)
        w13e = _expert_bf16(w13, s13, e)
        w2e = _expert_bf16(w2, s2, e)
        gu = F.linear(rows, w13e)
        gate, up = gu.chunk(2, dim=-1)
        if swiglu_limit is not None:
            gate = gate.clamp(max=float(swiglu_limit))
            up = up.clamp(min=-float(swiglu_limit), max=float(swiglu_limit))
        act = F.silu(gate) * up
        cur = F.linear(act, w2e)
        scale = wts_host.index_select(0, tok_h).gather(1, slot_h.unsqueeze(1)).to(dev).to(cur.dtype)
        cur = cur * scale
        out.index_add_(0, tok, cur.to(out.dtype))
    return out
