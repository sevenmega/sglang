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
* ``x.square()`` / ``x ** 2`` return 0 for negative inputs under USE_PPL=1;
  compute as ``x * x``.
* ``torch.einsum`` returns garbage under USE_PPL=1 (the default on sg2260e);
  the grouped ``tgd,grd->tgr`` contraction is done as per-group 2-D matmuls
  and any other device einsum runs with the native (non-PPL) kernel.
* Mixed-dtype pairs are also wrong for the module-level functions
  (``torch.add``/``sub``/``mul``/``div``/``maximum``/``minimum``/``where``/
  ``clamp``) and the in-place methods (``add_``/``sub_``/``mul_``/``div_``,
  ``+=`` ...); those promote first as well (in-place casts the operand to the
  destination dtype).
* ``sort``/``argsort`` ignore ``descending=False`` (always return descending
  order), and ``topk``/``gather``/``cumsum`` fail in the PPL kernels past
  roughly 8K columns (which aborts and can wedge the board); those run on the
  host when the operated axis is wider than ``_HOST_AXIS_LIMIT``.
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


def _square(input, *args, **kwargs):
    if _on_device(input) and not args and not kwargs:
        return input * input
    return _orig["square"](input, *args, **kwargs)


def _pow(self, exponent, *args, **kwargs):
    if not isinstance(self, torch.Tensor):
        # Scalar base via torch.pow(base, tensor), which the device tensor's
        # __rpow__ routes through (int ** tensor).
        return _orig["torch_pow"](self, exponent, *args, **kwargs)
    if _on_device(self) and not args and not kwargs:
        if isinstance(exponent, (int, float)) and exponent == 2:
            return self * self
        if isinstance(exponent, (int, float)) and exponent == 1:
            return self.clone()
        if isinstance(exponent, (int, float)) and exponent == 0:
            return torch.ones_like(self)
    return _orig["pow"](self, exponent, *args, **kwargs)


def _var(input, dim=None, *args, **kwargs):
    if _on_device(input) and not args and not kwargs and dim is None:
        mean = input.mean()
        return ((input - mean) * (input - mean)).mean()
    return _orig["var"](input, dim, *args, **kwargs)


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


# Device kernels for these fail or abort past ~8K columns; run wider ones on
# the host (and copy the small result back). Returns stay on the input device.
_HOST_AXIS_LIMIT = 8192


def _too_wide(t: torch.Tensor, axis: int, limit: int = _HOST_AXIS_LIMIT) -> bool:
    return t.dim() > 0 and t.shape[axis] > limit


def _host_axis_fallback(t, extra, fn):
    cpu = t.detach().cpu()
    cpu_extra = [
        a.detach().cpu() if isinstance(a, torch.Tensor) else a for a in extra
    ]
    out = fn(cpu, *cpu_extra)
    if isinstance(out, tuple):
        return tuple(
            o.to(t.device) if isinstance(o, torch.Tensor) else o for o in out
        )
    return out.to(t.device) if isinstance(out, torch.Tensor) else out


def _device_sort(self, dim, descending, stable):
    # Device sort ignores descending=False, rejects `stable`, and can hang the
    # board; the tensors sorted here are small (one row per request), so it
    # always runs on the host and the result is copied back.
    cpu = self.detach().cpu()
    vals, idx = _orig["sort"](
        cpu, dim=dim, descending=descending, stable=stable
    )
    return vals.to(self.device), idx.to(self.device)


def _device_argsort(self, dim, descending, stable):
    cpu = self.detach().cpu()
    idx = _orig["argsort"](cpu, dim=dim, descending=descending, stable=stable)
    return idx.to(self.device)


def _fix_sort(name):
    original = getattr(torch.Tensor, name)

    def op(self, dim=-1, descending=False, *args, **kwargs):
        stable = kwargs.get("stable", False)
        if name == "sort":
            if _on_device(self):
                return _device_sort(self, dim, descending, stable)
            return original(self, dim=dim, descending=descending, stable=stable)
        if _on_device(self):
            return _device_argsort(self, dim, descending, stable)
        return original(self, dim=dim, descending=descending, stable=stable)

    return op


def _torch_sort(input, dim=-1, descending=False, stable=False):
    if _on_device(input):
        return _device_sort(input, dim, descending, stable)
    return _orig["torch_sort"](input, dim=dim, descending=descending, stable=stable)


def _torch_argsort(input, dim=-1, descending=False, stable=False):
    if _on_device(input):
        return _device_argsort(input, dim, descending, stable)
    return _orig["torch_argsort"](input, dim=dim, descending=descending, stable=stable)


def _topk_impl(original, self, k, dim, largest, sorted_):
    if _on_device(self) and _too_wide(self, dim % self.dim()):
        return _host_axis_fallback(
            self,
            (),
            lambda c: original(c, k=k, dim=dim, largest=largest, sorted=sorted_),
        )
    return original(self, k=k, dim=dim, largest=largest, sorted=sorted_)


def _fix_topk(name):
    original = getattr(torch.Tensor, name)

    def op(self, k, dim=-1, largest=True, sorted=True, **kwargs):
        return _topk_impl(original, self, k, dim, largest, sorted)

    return op


def _fix_gather(name):
    original = getattr(torch.Tensor, name)

    def op(self, dim, index, *args, **kwargs):
        if _on_device(self, index) and _too_wide(self, dim % self.dim()):
            return _host_axis_fallback(
                self,
                (index,),
                lambda c, idx: original(c, dim, idx.long()),
            )
        return original(self, dim, index, *args, **kwargs)

    return op


def _fix_cumsum(name):
    original = getattr(torch.Tensor, name)

    def op(self, dim, *args, **kwargs):
        if _on_device(self) and _too_wide(self, dim % self.dim()):
            return _host_axis_fallback(
                self, (), lambda c: original(c, dim, *args, **kwargs)
            )
        return original(self, dim, *args, **kwargs)

    return op


def _torch_topk(input, k, dim=-1, largest=True, sorted=True, out=None):
    if _on_device(input):
        return _topk_impl(_orig["topk"], input, k, dim, largest, sorted)
    return _orig["torch_topk"](input, k, dim=dim, largest=largest, sorted=sorted, out=out)


def _torch_gather(input, dim, index, *args, **kwargs):
    if _on_device(input, index) and _too_wide(input, dim % input.dim()):
        return _host_axis_fallback(
            input,
            (index,),
            lambda c, idx: _orig["torch_gather"](
                c, dim, idx.long(), *args, **kwargs
            ),
        )
    return _orig["torch_gather"](input, dim, index, *args, **kwargs)


def _torch_cumsum(input, dim, *args, **kwargs):
    if _on_device(input) and _too_wide(input, dim % input.dim()):
        return _host_axis_fallback(
            input, (), lambda c: _orig["torch_cumsum"](c, dim, *args, **kwargs)
        )
    return _orig["torch_cumsum"](input, dim, *args, **kwargs)


def _bin_elementwise(name):
    """Module-level torch.add/sub/mul/div/maximum/minimum."""
    original = getattr(torch, name)

    def op(input, other, *args, **kwargs):
        input, other = _promote(input, other)
        return original(input, other, *args, **kwargs)

    return op


def _where(condition, input=None, other=None, **kwargs):
    if input is None and other is None:
        return _orig["where"](condition, **kwargs)
    if _on_device(input, other):
        input, other = _promote(input, other)
    elif _on_device(input) and not isinstance(other, torch.Tensor):
        other = torch.full_like(input, other)
    elif _on_device(other) and not isinstance(input, torch.Tensor):
        input = torch.full_like(other, input)
    elif _on_device(input) and _on_device(other) and input.dtype != other.dtype:
        # e.g. int scalar tensor vs int32 tensor
        dtype = torch.promote_types(input.dtype, other.dtype)
        input, other = input.to(dtype), other.to(dtype)
    return _orig["where"](condition, input, other, **kwargs)


def _clamp(self, min=None, max=None, **kwargs):
    if _on_device(self):
        if isinstance(min, torch.Tensor) and min.device.type == self.device.type:
            _, min = _promote(self, min)
        if isinstance(max, torch.Tensor) and max.device.type == self.device.type:
            _, max = _promote(self, max)
    return _orig["clamp"](self, min, max, **kwargs)


def _torch_clamp(input, min=None, max=None, **kwargs):
    if _on_device(input):
        if isinstance(min, torch.Tensor) and min.device.type == input.device.type:
            _, min = _promote(input, min)
        if isinstance(max, torch.Tensor) and max.device.type == input.device.type:
            _, max = _promote(input, max)
    return _orig["torch_clamp"](input, min=min, max=max, **kwargs)


def _fix_inplace(name):
    original = getattr(torch.Tensor, name)

    def op(self, other, *args, **kwargs):
        if (
            _on_device(self, other)
            and self.dtype != other.dtype
            and self.is_floating_point()
            and other.is_floating_point()
        ):
            other = other.to(self.dtype)
        return original(self, other, *args, **kwargs)

    return op


def _rms_norm(input, normalized_shape, weight=None, eps=None):
    if _on_device(input):
        # The device kernel ignores eps/gamma scaling; compute the reference.
        if eps is None:
            eps = torch.finfo(input.dtype).eps
        xf = input.float()
        var = xf.square().mean(dim=-1, keepdim=True)
        out = xf * torch.rsqrt(var + eps)
        if weight is not None:
            out = out * weight.float()
        return out.to(input.dtype)
    return _orig["rms_norm"](input, normalized_shape, weight, eps)


def _einsum(equation, *operands):
    if not any(_on_device(o) for o in operands):
        return _orig["einsum"](equation, *operands)
    # The PPL einsum lowering returns garbage; the native (non-PPL) kernel is
    # exact to bf16 rounding.
    with native_matmul():
        return _orig["einsum"](equation, *operands)


def _mm_method(self, other, *args, **kwargs):
    if (
        _on_device(self, other)
        and self.dim() == 2
        and other.dim() == 2
        and not args
        and not kwargs
    ):
        return _mm2d(self, other)
    return _orig["mm_method"](self, other, *args, **kwargs)


def _bmm_method(self, other, *args, **kwargs):
    if _on_device(self, other) and not args and not kwargs:
        return _batch_matmul(self, other)
    return _orig["bmm_method"](self, other, *args, **kwargs)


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
    _orig["square"] = torch.square
    _orig["pow"] = torch.Tensor.pow
    _orig["torch_pow"] = torch.pow
    _orig["var"] = torch.Tensor.var
    _orig["einsum"] = torch.einsum
    _orig["mm_method"] = torch.Tensor.mm
    _orig["bmm_method"] = torch.Tensor.bmm
    _orig["where"] = torch.where
    _orig["clamp"] = torch.Tensor.clamp
    _orig["torch_clamp"] = torch.clamp
    _orig["rms_norm"] = F.rms_norm
    _orig["sort"] = torch.Tensor.sort
    _orig["argsort"] = torch.Tensor.argsort
    _orig["topk"] = torch.Tensor.topk
    _orig["torch_topk"] = torch.topk
    _orig["torch_gather"] = torch.gather
    _orig["torch_cumsum"] = torch.cumsum
    _orig["torch_sort"] = torch.sort
    _orig["torch_argsort"] = torch.argsort
    torch.square = _square
    torch.Tensor.square = _square
    torch.Tensor.pow = _pow
    torch.Tensor.__pow__ = _pow
    torch.pow = _pow
    torch.Tensor.var = _var
    torch.matmul = matmul
    torch.Tensor.matmul = matmul
    torch.Tensor.__matmul__ = matmul
    torch.mm = matmul
    torch.bmm = matmul
    torch.Tensor.mm = _mm_method
    torch.Tensor.bmm = _bmm_method
    torch.einsum = _einsum
    F.linear = linear
    torch.softmax = softmax
    torch.Tensor.softmax = softmax
    F.softmax = softmax
    F.softplus = softplus
    F.rms_norm = _rms_norm
    torch.where = _where
    torch.Tensor.clamp = _clamp
    torch.clamp = _torch_clamp
    torch.topk = _torch_topk
    torch.gather = _torch_gather
    torch.cumsum = _torch_cumsum
    torch.sort = _torch_sort
    torch.argsort = _torch_argsort
    for name in ("add", "sub", "mul", "div", "maximum", "minimum"):
        setattr(torch, name, _bin_elementwise(name))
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
    for name in (
        "add_",
        "sub_",
        "mul_",
        "div_",
        "true_divide_",
        "__iadd__",
        "__isub__",
        "__imul__",
        "__itruediv__",
    ):
        if hasattr(torch.Tensor, name):
            setattr(torch.Tensor, name, _fix_inplace(name))
    torch.Tensor.sort = _fix_sort("sort")
    torch.Tensor.argsort = _fix_sort("argsort")
    torch.Tensor.topk = _fix_topk("topk")
    torch.Tensor.gather = _fix_gather("gather")
    torch.Tensor.cumsum = _fix_cumsum("cumsum")
    _installed = True
