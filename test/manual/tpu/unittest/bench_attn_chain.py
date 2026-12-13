"""Cost of each op in the decode attention core, and the broadcast-MQA probe.

The fused MQA kernel is the eventual target; before committing to it, this
measures what the current HF eager-attention block costs per op and whether a
[1,H,1,D] @ [1,1,D,T] matmul (single KV head broadcast over heads) even runs.

    USE_PPL=1 python3 unittest/bench_attn_chain.py
"""

import sys
import time

import torch
import torch_tpu  # noqa: F401
import torch.nn.functional as F

DEV = "tpu:0"
H, D, T = 8, 512, 129  # one rank of TP=8, window 128 + new token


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
    print(f"  {name:34s} {(time.perf_counter() - t0) / iters * 1000:7.3f} ms")


def main():
    q = _t((1, H, 1, D))
    kv = _t((1, 1, T, D))
    mask = _t((1, 1, 1, T))
    sinks = _t((H,), torch.float32)
    kt = kv.transpose(2, 3).contiguous()
    kt_nc = kv.transpose(2, 3)
    krep = kv.expand(1, H, T, D)
    scores = _t((1, H, 1, T))

    print("single ops")
    _bench("matmul q@kt (batch broadcast)", lambda: torch.matmul(q, kt_nc))
    _bench("matmul q@kt (contig kt)", lambda: torch.matmul(q, kt))
    _bench("matmul q@krep^T (expanded)", lambda: torch.matmul(q, krep.transpose(2, 3)))
    _bench("matmul scores@v (expanded)", lambda: torch.matmul(scores, krep))
    _bench("matmul q@kt fp32", lambda: torch.matmul(q.float(), kt.float()))
    _bench("transpose(2,3)", lambda: kv.transpose(2, 3))
    _bench("contiguous after transpose", lambda: kv.transpose(2, 3).contiguous())
    _bench("add mask", lambda: scores + mask)
    _bench("softmax bf16", lambda: torch.softmax(scores, dim=-1))
    _bench("softmax fp32", lambda: torch.softmax(scores.float(), dim=-1))
    _bench("cat sinks", lambda: torch.cat([scores, sinks.reshape(1, -1, 1, 1).expand(1, -1, 1, -1)], -1))
    _bench("max(-1)+sub", lambda: scores - scores.max(dim=-1, keepdim=True).values)
    _bench("slice [..., :-1]", lambda: scores[..., :-1])
    _bench("F.linear 512->1024", lambda: F.linear(_t((1, 512)), _t((1024, 512))))
    el = _t((H, D))

    def _chain():
        s = torch.matmul(q, kt) * (D ** -0.5)
        s = s + mask
        s = torch.cat([s, sinks.reshape(1, -1, 1, 1).expand(1, -1, 1, -1)], -1)
        s = s - s.max(dim=-1, keepdim=True).values
        p = torch.softmax(s, dim=-1)[..., :-1]
        o = torch.matmul(p, krep)
        return o.transpose(1, 2).contiguous()

    print("chains")
    _bench("eager core, expanded kv (9 ops)", _chain)
    for _ in range(3):
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
