"""Device-side reference ops for the TPU DeepSeek-V4 attention path.

Every function here is plain torch running on the TPU through the shims in
``sglang.srt.hardware_backend.tpu.device_ops`` (2-D bf16 matmul, last-axis
softmax, promoted mixed dtypes).  They reproduce the math of the CUDA kernels
they stand in for, in the same order:

* interleaved RoPE on the trailing ``rope_head_dim`` of a head layout, computed
  in fp32 from the host-precomputed ``freqs_cis`` table (real/imag split on the
  host: complex tensors cannot be indexed on this device);
* the RMSNorms (weighted and weightless);
* the CSA (ratio 4, overlapping windows) and HCA (ratio 128, disjoint windows)
  compressors and the C4 lightning indexer.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

_ROPE_TABLE_CACHE: dict = {}
_DEV_ROPE_TABLE_CACHE: dict = {}
_DEV_TYPES = ("tpu", "privateuseone")


def to_host(t: torch.Tensor) -> torch.Tensor:
    """Copy a device tensor to the CPU after waiting for the kernel stream.

    Device-to-host reads are not ordered against the compute stream on this
    backend; an unsynchronized read returns allocator poison or stale data
    (the adapter saw 0x08080808 as positions and expert ids without the wait).
    """
    if isinstance(t, torch.Tensor) and t.device.type in _DEV_TYPES:
        torch.tpu.synchronize()
    return t.detach().to("cpu")


def _host_cos_sin(freqs_cis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin) fp32 [max_pos, dim//2] for a complex64 freqs_cis table.

    Complex tensors cannot be copied to or indexed on the TPU device; this runs
    on the CPU once per table and caches the result keyed by the table's
    identity and content version.
    """
    key = (id(freqs_cis), freqs_cis._version, freqs_cis.shape)
    got = _ROPE_TABLE_CACHE.get(key)
    if got is not None:
        return got
    if freqs_cis.device.type != "cpu":
        freqs_cis = freqs_cis.cpu()
    real = torch.view_as_real(freqs_cis)
    cos = real[..., 0].float().contiguous()
    sin = real[..., 1].float().contiguous()
    # Keep the source alive so its address cannot be recycled under the key.
    _ROPE_TABLE_CACHE[key] = (cos, sin, freqs_cis)
    if len(_ROPE_TABLE_CACHE) > 8:
        for k in list(_ROPE_TABLE_CACHE)[:-4]:
            _ROPE_TABLE_CACHE.pop(k, None)
    return cos, sin


def host_cos_sin(freqs_cis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    return _host_cos_sin(freqs_cis)[:2]


def _device_cos_sin(
    freqs_cis: torch.Tensor, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (id(freqs_cis), freqs_cis._version, freqs_cis.shape, str(device))
    got = _DEV_ROPE_TABLE_CACHE.get(key)
    if got is None:
        cos_h, sin_h = _host_cos_sin(freqs_cis)[:2]
        got = (cos_h.to(device), sin_h.to(device))
        _DEV_ROPE_TABLE_CACHE[key] = got
        if len(_DEV_ROPE_TABLE_CACHE) > 64:
            for k in list(_DEV_ROPE_TABLE_CACHE)[:32]:
                _DEV_ROPE_TABLE_CACHE.pop(k, None)
    return got


def rope_tables_for_positions(
    freqs_cis: torch.Tensor, positions: torch.Tensor, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather (cos, sin) fp32 [T, dim//2] for ``positions``, on ``device``.

    The tables are cached on the device and indexed there, so this does not
    drain the stream to read positions back to the host.
    """
    cos_d, sin_d = _device_cos_sin(freqs_cis, device)
    pos = positions.to(torch.int32).reshape(-1)
    return cos_d.index_select(0, pos), sin_d.index_select(0, pos)


def apply_rope_tail(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rope_dim: int = 64,
    inverse: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    """Interleaved RoPE on the trailing ``rope_dim`` of the last axis.

    x: [..., D] with D >= rope_dim; cos/sin: [T, rope_dim//2] (one row per
    leading token) or broadcastable to x[..., -rope_dim:]. ``inverse`` uses the
    conjugate rotation (cos, -sin). Computes in fp32 and returns the input
    dtype.
    """
    dtype = x.dtype
    nope_dim = x.shape[-1] - rope_dim
    nope, rope = x[..., :nope_dim], x[..., nope_dim:]
    # [..., T, rope_dim//2]
    lead = rope.shape[:-1]
    c = cos.to(torch.float32)
    s = sin.to(torch.float32)
    while c.dim() < rope.dim():
        c = c.unsqueeze(-2)
        s = s.unsqueeze(-2)
    c = c.expand(*lead, -1)
    s = s.expand(*lead, -1)
    if inverse:
        s = -s
    r = rope.float()
    x_real = r[..., 0::2]
    x_imag = r[..., 1::2]
    out_real = x_real * c - x_imag * s
    out_imag = x_real * s + x_imag * c
    out = torch.stack((out_real, out_imag), dim=-1).flatten(-2).to(dtype)
    if inplace:
        x[..., nope_dim:] = out
        return x
    if nope_dim == 0:
        return out
    return torch.cat([nope, out], dim=-1)


_DUP_ROPE_TABLE_CACHE: dict = {}


def _dup_rope_tables(
    freqs_cis: torch.Tensor, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """bf16 [max_pos, 2*(dim//2)] tables with each cos/sin entry duplicated
    in place ([c0, c0, c1, c1, ...]), the layout `my_ops.rope_interleaved`
    reads. Shared by all layers using the same (lru-cached) freqs_cis table."""
    key = (id(freqs_cis), freqs_cis._version, freqs_cis.shape, str(device))
    got = _DUP_ROPE_TABLE_CACHE.get(key)
    if got is None:
        cos_h, sin_h = _host_cos_sin(freqs_cis)[:2]
        c = (
            cos_h.repeat_interleave(2, dim=-1)
            .to(torch.bfloat16)
            .contiguous()
            .to(device)
        )
        s = (
            sin_h.repeat_interleave(2, dim=-1)
            .to(torch.bfloat16)
            .contiguous()
            .to(device)
        )
        got = (c, s)
        _DUP_ROPE_TABLE_CACHE[key] = got
        if len(_DUP_ROPE_TABLE_CACHE) > 16:
            for k in list(_DUP_ROPE_TABLE_CACHE)[:8]:
                _DUP_ROPE_TABLE_CACHE.pop(k, None)
    return got


_TILED_ROPE_TABLE_CACHE: dict = {}


def _tiled_rope_tables(
    freqs_cis: torch.Tensor, device: torch.device, dtype: torch.dtype = torch.bfloat16
) -> Tuple[torch.Tensor, torch.Tensor]:
    """[max_pos, 2*rope_half] tables with both halves identical
    ([c0..c31, c0..c31]); the layout mqa_single_attention / dsv4_mqa_prefill
    read, which take the leading rope_half entries as the pair angles."""
    key = (id(freqs_cis), freqs_cis._version, freqs_cis.shape, str(device), dtype)
    got = _TILED_ROPE_TABLE_CACHE.get(key)
    if got is None:
        cos_h, sin_h = _host_cos_sin(freqs_cis)[:2]
        c = (
            torch.cat([cos_h, cos_h], dim=-1)
            .to(dtype)
            .contiguous()
            .to(device)
        )
        s = (
            torch.cat([sin_h, sin_h], dim=-1)
            .to(dtype)
            .contiguous()
            .to(device)
        )
        got = (c, s)
        _TILED_ROPE_TABLE_CACHE[key] = got
        if len(_TILED_ROPE_TABLE_CACHE) > 32:
            for k in list(_TILED_ROPE_TABLE_CACHE)[:16]:
                _TILED_ROPE_TABLE_CACHE.pop(k, None)
    return got


def tiled_rope_tables_for_positions(
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather the tiled (both halves equal) cos/sin rows [T, 64] for
    `positions`, contiguous, in `dtype`."""
    c_tab, s_tab = _tiled_rope_tables(freqs_cis, device, dtype)
    pos = positions.to(torch.int32).reshape(-1)
    return (
        c_tab.index_select(0, pos).contiguous(),
        s_tab.index_select(0, pos).contiguous(),
    )


def rope_interleaved_positions(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    rope_dim: int = 64,
) -> Optional[torch.Tensor]:
    """In-place interleaved RoPE on the trailing ``rope_dim`` of 3-D bf16 x
    through ``my_ops.rope_interleaved``; returns x or None to fall back."""
    if not (
        hasattr(torch.ops, "my_ops")
        and hasattr(torch.ops.my_ops, "rope_interleaved")
    ):
        return None
    if (
        x.dtype != torch.bfloat16
        or x.dim() != 3
        or not x.is_contiguous()
        or x.device.type not in _DEV_TYPES
    ):
        return None
    c_tab, s_tab = _dup_rope_tables(freqs_cis, x.device)
    if c_tab.shape[1] != rope_dim:
        return None
    pos = positions.to(torch.int32).reshape(-1)
    if pos.numel() != x.shape[0]:
        return None
    cos = c_tab.index_select(0, pos).contiguous()
    sin = s_tab.index_select(0, pos).contiguous()
    torch.ops.my_ops.rope_interleaved(x, x, cos, sin)
    return x


def rms_norm(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float) -> torch.Tensor:
    """Weighted RMSNorm (T5 style): fp32 variance, weight applied in input dtype."""
    dtype = x.dtype
    xf = x.float()
    rsqrt = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    if weight is None:
        return (xf * rsqrt).to(dtype)
    return (xf * rsqrt * weight.float()).to(dtype)


def rms_norm_unweighted(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Weightless RMSNorm in the input dtype (DSV4 query-head norm)."""
    xf = x.float()
    rsqrt = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * rsqrt).to(x.dtype)


def softmax_last(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return torch.softmax(x.float() if dtype == torch.float32 else x, dim=-1)
