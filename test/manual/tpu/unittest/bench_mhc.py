"""Measure the mHC block: HF op chain vs the fused my_ops kernel.

The decode breakdown puts ~47 ms of every 77 ms layer outside attn and mlp.
This probe attributes part of that to the hyper-connection block and measures
what the fused ``mhc_pre_with_norm`` costs on the same inputs.

    USE_PPL=1 python3 unittest/bench_mhc.py --n 1
"""

import argparse
import statistics
import sys
import time

import torch
import torch_tpu  # noqa: F401

sys.path.insert(0, "/workspace/sglang/test/manual/tpu")
import dsv4_tpu.patches as patches  # noqa: E402

HC = 4
HID = 4096
MIX = HC * (2 + HC)
SK = 20
P = dict(rms_eps=1e-6, hc_eps=1e-6, post_mult=2.0, norm_eps=1e-6, block=128)


def _now():
    return time.perf_counter() * 1e3


def _time(fn, reps=5, warmup=2):
    for _ in range(warmup):
        fn()
    torch.tpu.synchronize()
    ts = []
    for _ in range(reps):
        t0 = _now()
        fn()
        torch.tpu.synchronize()
        ts.append(_now() - t0)
    return statistics.median(ts)


def sinkhorn(comb, eps, iters):
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return comb


def chain(x, fn, scale, base, nw, sink_iters, p=P):
    """DeepseekV4HyperConnection.forward, with the stream axis second.

    The mix GEMM materializes the transposed fp32 weight: the tpudnn fp32 path
    asserts on a transposed operand (`_hc_forward` in dsv4_tpu/patches.py).
    """
    hc = HC
    flat = x.flatten(start_dim=1).float()
    flat = flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + p["rms_eps"])
    pre_w, post_w, comb_w = (flat @ fn.float().t().contiguous()).split(
        [hc, hc, hc * hc], dim=-1
    )
    pre_b, post_b, comb_b = base.split([hc, hc, hc * hc])
    pre_s, post_s, comb_s = scale.unbind(0)
    pre = torch.sigmoid(pre_w * pre_s + pre_b) + p["hc_eps"]
    post = p["post_mult"] * torch.sigmoid(post_w * post_s + post_b)
    cl = comb_w.view(*comb_w.shape[:-1], hc, hc) * comb_s + comb_b.view(hc, hc)
    comb = torch.softmax(cl, dim=-1) + p["hc_eps"]
    comb = sinkhorn(comb, p["hc_eps"], sink_iters)
    # The fused op folds the sublayer's weighted RMSNorm into its output, so
    # the reference does the same: collapse, round through bf16, then norm.
    raw = (pre.unsqueeze(-1) * x).sum(dim=1).to(x.dtype).float()
    raw = raw * torch.rsqrt(raw.pow(2).mean(-1, keepdim=True) + p["norm_eps"])
    layer = raw * nw.float().unsqueeze(0)
    return post, comb, layer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    patches.apply()
    dev = f"tpu:{args.device}"
    n = args.n

    torch.manual_seed(0)
    # Smaller weights than unit scale: unit-scale fp32 mixes saturate every
    # sigmoid, which makes the comparison uninformative.
    x = torch.randn(n, HC, HID, dtype=torch.bfloat16)
    fn = (torch.randn(MIX, HC * HID) * 0.01).to(torch.bfloat16)
    scale = torch.randn(3, dtype=torch.float32)
    base = torch.randn(MIX, dtype=torch.float32)
    nw = torch.rand(HID, dtype=torch.bfloat16)

    # CPU reference: the same chain in fp32.
    post_r, comb_r, coll_r = chain(x.float(), fn, scale, base, nw, SK)

    x_d, fn_d = x.to(dev), fn.to(dev)
    scale_d, base_d, nw_d = scale.to(dev), base.to(dev), nw.to(dev)
    post_buf = torch.empty(n, HC, dtype=torch.float32, device=dev)
    comb_buf = torch.empty(n, HC, HC, dtype=torch.float32, device=dev)
    lay_bf = torch.empty(n, HID, dtype=torch.bfloat16, device=dev)
    lay_q = torch.empty(n, HID, dtype=torch.float8_e4m3fn, device=dev)
    nblk = (HID + P["block"] - 1) // P["block"]
    lay_s = torch.empty(n, nblk, dtype=torch.float32, device=dev)

    fused = torch.ops.my_ops.mhc_pre_with_norm

    def run_fused():
        return fused(
            post_buf, comb_buf, lay_bf, lay_q, lay_s,
            x_d, fn_d, scale_d, base_d, nw_d,
            P["rms_eps"], P["hc_eps"], P["post_mult"],
            P["norm_eps"], SK, P["block"],
        )

    run_fused()
    torch.tpu.synchronize()
    post_err = (post_buf.cpu().float() - post_r.float()).abs().max().item()
    comb_err = (comb_buf.cpu().float() - comb_r.float()).abs().max().item()
    coll_err = (lay_bf.cpu().float() - coll_r.float()).abs().max().item()
    print(
        f"n={n} fused-vs-CPU-chain max abs err: "
        f"post {post_err:.2e} comb {comb_err:.2e} collapsed {coll_err:.2e}"
    )

    t_chain = _time(lambda: chain(x_d, fn_d, scale_d, base_d, nw_d, SK))
    t_nosink = _time(lambda: chain(x_d, fn_d, scale_d, base_d, nw_d, 1))
    t_fused = _time(run_fused)
    print(f"n={n} hf chain (sinkhorn={SK}): {t_chain:7.2f} ms")
    print(
        f"n={n} hf chain (sinkhorn=1)  : {t_nosink:7.2f} ms"
        f"   -> sinkhorn {t_chain - t_nosink:5.2f} ms"
    )
    print(f"n={n} fused mhc_pre_with_norm: {t_fused:7.2f} ms")


if __name__ == "__main__":
    main()
