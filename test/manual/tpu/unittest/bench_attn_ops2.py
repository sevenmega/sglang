"""Why does the eager attention block cost 7.7 ms when its ops are cheap?

Times each op of the HF block both bare and in the block, plus the two suspects
that show up in every chain here: `torch.cat` and fp32/fp32-mask promotion.

    USE_PPL=1 python3 unittest/bench_attn_ops2.py
"""

import sys
import time

import torch
import torch.nn.functional as F
import torch_tpu  # noqa: F401

DEV = "tpu:0"
H, D, T = 8, 512, 129


def _t(shape, dtype=torch.bfloat16):
    return torch.randn(*shape, dtype=dtype).to(DEV)


def _bench(name, fn, iters=20):
    for _ in range(3):
        fn()
    torch.tpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.tpu.synchronize()
    print(f"  {name:40s} {(time.perf_counter() - t0) / iters * 1000:7.3f} ms")


class _Stub(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_key_value_groups = H
        self.sinks = torch.nn.Parameter(_t((H,), torch.float32))
        self.scaling = D ** -0.5
        self.sliding_window = 128
        self.training = False


def _repeat_kv(x, n_rep):
    b, n_kv, s, hd = x.shape
    return x[:, :, None].expand(b, n_kv, n_rep, s, hd).reshape(b, n_kv * n_rep, s, hd)


def _eager(mod, q, kv, mask):
    k = _repeat_kv(kv, mod.num_key_value_groups)
    v = _repeat_kv(kv, mod.num_key_value_groups)
    w = torch.matmul(q, k.transpose(2, 3)) * mod.scaling
    if mask is not None:
        w = w + mask
    sinks = mod.sinks.reshape(1, -1, 1, 1).expand(q.shape[0], -1, q.shape[-2], -1)
    w = torch.cat([w, sinks], dim=-1)
    w = w - w.max(dim=-1, keepdim=True).values
    probs = F.softmax(w, dim=-1, dtype=w.dtype)
    w = probs[..., :-1]
    w = nn_drop(w)
    o = torch.matmul(w, v)
    return o.transpose(1, 2).contiguous()


def nn_drop(x):
    return F.dropout(x, p=0.0, training=False)


def main():
    q = _t((1, H, 1, D))
    kv = _t((1, 1, T, D))
    mask32 = _t((1, 1, 1, T), torch.float32)
    mask16 = _t((1, 1, 1, T), torch.bfloat16)
    mod = _Stub()
    a = _t((1, 1, 1, 64))
    b = _t((1, 1, 1, 64))
    big1 = _t((1, 8, 128, 512))
    big2 = _t((1, 8, 1, 512))

    print("cat / copy")
    _bench("cat [1,1,1,64] x2 (last dim)", lambda: torch.cat([a, b], -1))
    _bench("cat [1,1,1,512] x2 (last dim)", lambda: torch.cat([big2, big2], -1))
    _bench("cat [1,8,128,512]+[1,8,128,512] d2", lambda: torch.cat([big1, big1], 2))
    _bench("stack [1,1,1,64] x2", lambda: torch.stack([a, b], -1))
    _bench("copy_ slice of preallocated", lambda: big1[:, :, :1].copy_(big2.transpose(1, 2)))
    # Device int64 is not supported (index_copy needs it), so no row-scatter test.

    print("eager block")
    _bench("repeat_kv", lambda: _repeat_kv(kv, H))
    _bench("eager, mask fp32 (as in layer)", lambda: _eager(mod, q, kv, mask32))
    _bench("eager, mask bf16", lambda: _eager(mod, q, kv, mask16))
    _bench("eager, no mask", lambda: _eager(mod, q, kv, None))
    _bench("eager, no cat-sinks/no max", lambda: torch.matmul(
        F.softmax(torch.matmul(q, _repeat_kv(kv, H).transpose(2, 3).contiguous()) * mod.scaling + mask32, -1)[..., :T],
        _repeat_kv(kv, H)))

    print("promotion")
    w16 = _t((1, H, 1, T))
    _bench("bf16 + fp32 mask", lambda: w16 + mask32)
    _bench("bf16 * 0.5", lambda: w16 * 0.5)
    _bench("bf16 + bf16", lambda: w16 + mask16)
    return 0


if __name__ == "__main__":
    sys.exit(main())
