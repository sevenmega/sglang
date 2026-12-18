"""Numerical workarounds for device ops the SG2260E backend executes wrongly.

Installed once by ``TpuSRTPlatform.init_backend`` for the whole process, like
the arange / blocking-copy shims in ``sglang.srt.platforms.tpu``. Each fix
replaces only the lowering, keeping the reference math. Measured on the boards
(2026-12-17/18, USE_PPL=0 unless noted):

* ``matmul`` with ndim >= 3 returns garbage (any batch shape, either operand
  order), and an fp32 2-D matmul asserts under USE_PPL=0 / returns NaN under
  USE_PPL=1. 2-D bf16 matmuls match the host to rounding, so every matmul is
  reduced to a bf16 2-D one (batched ones loop over the batch and reuse the
  shared right operand when it has no batch axis -- MQA attention).
* Mixing dtypes in add/sub/mul/div reads the operands as if they shared a
  dtype and returns garbage; the pair is promoted first, which is what
  PyTorch's own type rules do.
* ``softmax(x, dim=k)`` ignores ``k`` and normalizes the LAST axis; move the
  requested axis last, call the exact dim=-1 path and move it back.
* ``F.softplus`` is unimplemented; ``clamp_min(x, 0) + log1p(exp(-|x|))`` is
  the same function computed stably from ops the device has.
"""

from __future__ import annotations

import contextlib
import os

import torch
import torch.nn.functional as F

_DEV_TYPES = ("tpu", "privateuseone")
_installed = False


def _on_device(x, y=None) -> bool:
    if not isinstance(x, torch.Tensor) or x.device.type not in _DEV_TYPES:
        return False
    if y is not None and (
        not isinstance(y, torch.Tensor) or y.device.type != x.device.type
    ):
        return False
    return True


def _promote(x, y):
    if (
        _on_device(x, y)
        and x.dtype != y.dtype
        and x.is_floating_point()
        and y.is_floating_point()
    ):
        dtype = torch.promote_types(x.dtype, y.dtype)
        if x.dtype != dtype:
            x = x.to(dtype)
        if y.dtype != dtype:
            y = y.to(dtype)
    return x, y


@contextlib.contextmanager
def native_matmul():
    """Run the enclosed matmul on the native (non-PPL) kernel for one call.

    The PPL matmul picks its tiling at runtime and is not bitwise repeatable,
    which makes greedy decode depend on allocator state; the native bf16 path
    is exact (test/manual/tpu/determinism_probe.py). torch_tpu re-reads USE_PPL
    on every call, so toggling it around the op is enough.
    """
    old = os.environ.get("USE_PPL")
    os.environ["USE_PPL"] = "0"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("USE_PPL", None)
        else:
            os.environ["USE_PPL"] = old


def _mm2d(a, b):
    # Every fp32 matmul measured on the board comes back all-NaN (2-D or
    # batched, mm or matmul, F.linear too) while bf16 matches the host to
    # rounding; the operands here were upcast from bf16 activations/weights in
    # the first place, so cast back instead of keeping an fp32 path.
    if a.dtype == torch.float32 or b.dtype == torch.float32:
        a, b = a.bfloat16(), b.bfloat16()
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return _orig["matmul"](a, b)
    with native_matmul():
        return _orig["matmul"](a, b)


def _batch_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    bshape = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    m, k = a.shape[-2], a.shape[-1]
    kb, n = b.shape[-2], b.shape[-1]
    shared = all(s == 1 for s in b.shape[:-2])
    aa = a.expand(*bshape, m, k)
    bb = b.expand(*bshape, kb, n)
    if shared:
        return _mm2d(
            aa.contiguous().reshape(-1, k), bb.contiguous().reshape(kb, n)
        ).reshape(*bshape, m, n)
    av = aa.contiguous().reshape(-1, m, k)
    bv = bb.contiguous().reshape(-1, kb, n)
    # torch.stack of 32+ device tensors returns garbage and 64 crashes; fill a
    # preallocated buffer instead.
    out = torch.empty(*bshape, m, n, dtype=aa.dtype, device=a.device)
    ov = out.reshape(-1, m, n)
    for i in range(av.shape[0]):
        ov[i].copy_(_mm2d(av[i], bv[i]))
    return out


def matmul(a, b, *args, **kwargs):
    if (
        _on_device(a, b)
        and isinstance(a, torch.Tensor)
        and isinstance(b, torch.Tensor)
    ):
        if max(a.dim(), b.dim()) >= 3:
            return _batch_matmul(a, b)
        if a.dim() == 2 and b.dim() == 2 and not args and not kwargs:
            return _mm2d(a, b)
    return _orig["matmul"](a, b, *args, **kwargs)


def linear(input, weight, bias=None):
    if _on_device(input, weight) and weight.dim() == 2 and input.dim() >= 1:
        x = input.reshape(-1, input.shape[-1])
        out = _mm2d(x, weight.t().contiguous())
        if bias is not None:
            out = out + bias.to(out.dtype)
        return out.reshape(*input.shape[:-1], weight.shape[0])
    return _orig["linear"](input, weight, bias)


def softmax(input, dim=None, *args, **kwargs):
    if _on_device(input) and dim is not None:
        ndim = input.dim()
        axis = dim % ndim
        if axis != ndim - 1:
            moved = input.transpose(axis, -1).contiguous()
            out = _orig["softmax"](moved, ndim - 1, *args, **kwargs)
            return out.transpose(axis, -1).contiguous()
    return _orig["softmax"](input, dim, *args, **kwargs)


def _log1pexp(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return torch.clamp_min(xf, 0) + torch.log1p(torch.exp(-xf.abs()))


def softplus(input, beta=1, threshold=20):
    if _on_device(input) and beta == 1:
        return _log1pexp(input).to(input.dtype)
    return _orig["softplus"](input, beta=beta, threshold=threshold)


def sqrt_softplus(x: torch.Tensor) -> torch.Tensor:
    """``sqrt(softplus(x))`` in the device-safe form."""
    return torch.sqrt(_log1pexp(x)).to(x.dtype)


def _fix_binary(name):
    original = getattr(torch.Tensor, name)

    def op(self, other, *args, **kwargs):
        a, b = _promote(self, other)
        return original(a, b, *args, **kwargs)

    return op


_orig: dict = {}


def install() -> None:
    """Install the workarounds (idempotent)."""
    global _installed
    if _installed:
        return
    _orig["matmul"] = torch.matmul
    _orig["linear"] = F.linear
    _orig["softmax"] = torch.Tensor.softmax
    _orig["softplus"] = F.softplus
    torch.matmul = matmul
    torch.Tensor.matmul = matmul
    torch.Tensor.__matmul__ = matmul
    torch.mm = matmul
    torch.bmm = matmul
    F.linear = linear
    torch.softmax = softmax
    torch.Tensor.softmax = softmax
    F.softmax = softmax
    F.softplus = softplus
    for name in (
        "__add__",
        "__sub__",
        "__mul__",
        "__truediv__",
        "__radd__",
        "__rsub__",
        "__rmul__",
        "__rtruediv__",
    ):
        setattr(torch.Tensor, name, _fix_binary(name))
    _installed = True
