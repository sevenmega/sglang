"""Systematic probe of `mqa_single_attention`'s multi-row contract.

Same two requests' state, once as two T=1 calls (reference) and once as a
single T=2 call, varying the two things the signature leaves ambiguous: the
`input_lengths` vector and whether slot ids are absolute in one pooled cache
or per-request. Prints a per-row cosine for each variant, and records what the
kernel wrote back into its cache.

    USE_PPL=1 python3 unittest/probe_mqa_rows2.py
"""

import sys

import torch
import torch_tpu  # noqa: F401

DEV = "tpu:0"
H, D, WIN, ROPE = 8, 512, 128, 64


def _tables(pos):
    inv = torch.pow(torch.tensor(10000.0), -torch.arange(0, ROPE // 2, dtype=torch.float32) / ROPE)
    ang = pos.to(torch.float32).unsqueeze(1) * inv.unsqueeze(0)
    c = torch.cat([torch.cos(ang)] * 2, dim=-1).to(torch.bfloat16)
    s = torch.cat([torch.sin(ang)] * 2, dim=-1).to(torch.bfloat16)
    return c.to(DEV), s.to(DEV)


def _call(q, kv, cos, sin, idx, lens, save, total, cache, ei, el, pool, sink):
    out = torch.empty(q.shape[0], H, D, dtype=torch.bfloat16, device=DEV)
    torch.ops.my_ops.mqa_single_attention(
        out, q, kv, cos, sin, idx, lens, save, total, sink, cache,
        ei, el, pool, D ** -0.5,
    )
    return out


def main():
    g = torch.Generator().manual_seed(11)
    # Two requests: one full window with 4 compressed entries, one short window
    # with none. Slots hold plain noise; only the indices decide what is read.
    win = torch.randn(2, WIN, D, generator=g).to(torch.bfloat16)
    keep = [WIN, 40]
    n = [200, 39]
    pools = [torch.randn(4, D, generator=g).to(torch.bfloat16),
             torch.empty(0, D, dtype=torch.bfloat16)]
    q = (torch.randn(2, H, D, generator=g) * 0.1).to(torch.bfloat16).to(DEV)
    kv = (torch.randn(2, D, generator=g) * 0.1).to(torch.bfloat16).to(DEV)
    cos, sin = _tables(torch.tensor(n) + 1)
    sink = (torch.randn(H, generator=g) * 0.5).to(DEV)

    def slots_for(r, base=0):
        k = min(keep[r], WIN)
        return [(n[r] - k + 1 + i) % WIN + base for i in range(k)]

    # --- references: one call per request ---
    refs = []
    for r in range(2):
        s = slots_for(r)
        idx = torch.full((1, WIN), -1, dtype=torch.int32, device=DEV)
        idx[0, WIN - len(s):] = torch.tensor(s, dtype=torch.int32, device=DEV)
        p = pools[r].to(DEV)
        ei = el = None
        if p.shape[0]:
            ei = torch.arange(p.shape[0], dtype=torch.int32, device=DEV).reshape(1, -1)
            el = torch.tensor([p.shape[0]], dtype=torch.int32, device=DEV)
        refs.append(_call(
            q[r:r + 1].contiguous(), kv[r:r + 1].contiguous(),
            cos[r:r + 1].contiguous(), sin[r:r + 1].contiguous(), idx,
            torch.tensor([len(s)], dtype=torch.int32, device=DEV),
            torch.tensor([n[r] % WIN], dtype=torch.int32, device=DEV),
            torch.tensor([1], dtype=torch.int32, device=DEV),
            win[r].to(DEV), ei, el, p if p.shape[0] else None, sink))
    torch.tpu.synchronize()

    def variant(name, total_mode, offset):
        try:
            if offset:
                cache = torch.cat([win[r].to(DEV) for r in range(2)], 0)
            else:
                cache = win[0].to(DEV)  # rows share one 128-slot bank
            idx = torch.full((2, WIN), -1, dtype=torch.int32, device=DEV)
            save = torch.empty(2, dtype=torch.int32, device=DEV)
            lens = torch.empty(2, dtype=torch.int32, device=DEV)
            for r in range(2):
                s = slots_for(r, r * WIN if offset else 0)
                idx[r, WIN - len(s):] = torch.tensor(s, dtype=torch.int32, device=DEV)
                save[r] = n[r] % WIN + (r * WIN if offset else 0)
                lens[r] = len(s)
            parts = [p.to(DEV) for p in pools if p.shape[0]]
            pool = torch.cat(parts, 0) if parts else None
            ei = el = None
            if pool is not None:
                ei = torch.full((2, pool.shape[0]), -1, dtype=torch.int32, device=DEV)
                el = torch.zeros(2, dtype=torch.int32, device=DEV)
                off = 0
                for r in range(2):
                    k = pools[r].shape[0]
                    if k:
                        ei[r, pool.shape[0] - k:] = torch.arange(
                            off, off + k, dtype=torch.int32, device=DEV)
                        el[r] = k
                        off += k
            total = {"pair": [1, 1], "count": [2], "one": [1]}[total_mode]
            out = _call(q, kv, cos, sin, idx, lens, save,
                        torch.tensor(total, dtype=torch.int32, device=DEV),
                        cache, ei, el, pool, sink)
            torch.tpu.synchronize()
            line = []
            for r in range(2):
                a, b = refs[r].reshape(-1).float(), out[r].reshape(-1).float()
                line.append(torch.nn.functional.cosine_similarity(a, b, dim=0).item())
            print(f"  {name:26s} row cos: {line[0]:.6f} {line[1]:.6f}", flush=True)
        except Exception as exc:  # noqa: BLE001 - probe
            print(f"  {name:26s} FAILED: {str(exc)[:90]}", flush=True)

    for total_mode in ("pair", "count", "one"):
        for offset in (True, False):
            variant(f"total={total_mode} offset={int(offset)}", total_mode, offset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
