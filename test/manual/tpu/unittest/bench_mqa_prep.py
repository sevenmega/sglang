"""Where the decode-attention millisecond actually goes.

`bench_mqa_scale.py` puts the fused op at 0.16 ms for all eight rows, so the
~1.8 ms per row-layer that `a.eager` charges is torch-side prep around it.
This times each prep step of `_mqa_decode` at the real DSV4 decode shape, then
the assembled call, so the gap between the two is dispatch overhead on its own.

    USE_PPL=1 python3 unittest/bench_mqa_prep.py
"""

import sys
import time

import torch
import torch_tpu  # noqa: F401

DEV = "tpu:0"
H, D, ROPE = 64, 512, 64
ITERS = 200


def _bench(label, fn):
    for _ in range(5):
        fn()
    torch.tpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(ITERS):
        fn()
    torch.tpu.synchronize()
    us = (time.perf_counter() - t0) * 1e6 / ITERS
    print(f"  {label:34s} {us:8.1f} us", flush=True)
    return us


def main():
    g = torch.Generator().manual_seed(3)
    q_raw = (torch.randn(1, H, 1, D, generator=g) * 0.1).to(torch.bfloat16).to(DEV)
    kv_raw = (torch.randn(1, 1, D, generator=g) * 0.1).to(torch.bfloat16).to(DEV)
    cos = torch.randn(1, 1, ROPE, generator=g).to(torch.bfloat16).to(DEV)
    sin = torch.randn(1, 1, ROPE, generator=g).to(torch.bfloat16).to(DEV)
    sinks = (torch.randn(H, generator=g) * 0.5).to(torch.bfloat16)
    win = torch.randn(128, D, generator=g).to(torch.bfloat16).to(DEV)
    pool = torch.randn(64, D, generator=g).to(torch.bfloat16).to(DEV)
    idx = torch.arange(128, dtype=torch.int32, device=DEV).reshape(1, -1)
    lens = torch.tensor([128], dtype=torch.int32, device=DEV)
    save = torch.tensor([0], dtype=torch.int32, device=DEV)
    total = torch.tensor([1], dtype=torch.int32, device=DEV)
    ei = torch.arange(64, dtype=torch.int32, device=DEV).reshape(1, -1)
    el = torch.tensor([64], dtype=torch.int32, device=DEV)
    out = torch.empty(1, H, D, dtype=torch.bfloat16, device=DEV)
    sinks_f32 = sinks.float().contiguous()
    cos2_c = torch.cat([cos, cos], dim=-1).reshape(-1, ROPE * 2).contiguous()
    sin2_c = torch.cat([sin, sin], dim=-1).reshape(-1, ROPE * 2).contiguous()

    print("prep steps", flush=True)
    t_q = _bench("q_raw.transpose.reshape.contiguous", lambda: q_raw.transpose(1, 2).reshape(-1, H, D).contiguous())
    t_kv = _bench("kv_raw.reshape.contiguous", lambda: kv_raw.reshape(-1, D).contiguous())
    t_cat = _bench("cat+reshape+contiguous (cos)", lambda: torch.cat([cos, cos], dim=-1).reshape(-1, ROPE * 2).contiguous())
    t_snk = _bench("sinks.float().contiguous", lambda: sinks.float().contiguous())
    t_pool = _bench("pool.reshape.contiguous", lambda: pool.reshape(-1, D).contiguous())
    t_emp = _bench("torch.empty(1,H,D)", lambda: torch.empty(1, H, D, dtype=torch.bfloat16, device=DEV))
    t_re = _bench("out.reshape.transpose (result)", lambda: out.reshape(1, 1, H, D).transpose(1, 2))

    def op():
        torch.ops.my_ops.mqa_single_attention(
            out, q_raw.transpose(1, 2).reshape(-1, H, D).contiguous(),
            kv_raw.reshape(-1, D).contiguous(), cos2_c, sin2_c, idx, lens, save,
            total, sinks_f32, win, ei, el, pool, D ** -0.5,
        )

    _bench("op alone (prepared args)", lambda: torch.ops.my_ops.mqa_single_attention(
        out, q_raw.transpose(1, 2).reshape(-1, H, D).contiguous(),
        kv_raw.reshape(-1, D).contiguous(), cos2_c, sin2_c, idx, lens, save,
        total, sinks_f32, win, ei, el, pool, D ** -0.5))

    def full():
        q3 = q_raw.transpose(1, 2).reshape(-1, H, D).contiguous()
        kv3 = kv_raw.reshape(-1, D).contiguous()
        c2 = torch.cat([cos, cos], dim=-1).reshape(-1, ROPE * 2).contiguous()
        s2 = torch.cat([sin, sin], dim=-1).reshape(-1, ROPE * 2).contiguous()
        p = pool.reshape(-1, D).contiguous()
        o = torch.empty(1, H, D, dtype=torch.bfloat16, device=DEV)
        torch.ops.my_ops.mqa_single_attention(
            o, q3, kv3, c2, s2, idx, lens, save, total,
            sinks.float().contiguous(), win, ei, el, p, D ** -0.5,
        )
        return o.reshape(1, 1, H, D).transpose(1, 2)

    print("\nassembled", flush=True)
    full_us = _bench("full _mqa_decode body", full)
    op()
    prep_sum = t_q + t_kv + 2 * t_cat + t_snk + t_pool + t_emp + t_re
    print(f"\n  sum of measures {prep_sum:8.1f} us | full {full_us:.1f} us"
          f" | unaccounted {full_us - prep_sum:+.1f} us", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
