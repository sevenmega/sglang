"""Cmodel check of the retiled `moe_mlp_w8a8_ep` at the DSV4 decode shape.

The stock kernel declared the full expert weight matrices as local tensors
(3 x 128 KB > the 256 KB LMEM budget), so `check_mem` failed and the launch
was a silent no-op at hidden 4096 / intermediate 2048. The retile keeps only
the fp32 scales resident and streams each [128, n] weight K-tile from GMEM
inside `mm_nn_w8a8_m1_tiled`.

This builds random fp8 weights and compares one token's routed+shared output
against a dequantized CPU reference, at the real shape (batch 1, E=32 local,
k=6, with shared) and one small shape the stock kernel already handled.

    PATH=/workspace/ppl/install/bin:$PATH PYTHONPATH=/workspace/ppl/python \\
    PPL_INSTALL_PATH=/workspace/ppl PPL_PROJECT_ROOT=/workspace/ppl \\
    PPL_RUNTIME_PATH=/workspace/ppl/deps \\
    python3 /workspace/ppl/python/tool/ppl_compile.py \\
      --src /workspace/ppl_operator/cpp/llm/moe_mlp_w8a8_ep/moe_mlp_w8a8_ep.pl \\
      --chip sg2260e --mode cmodel --gen_py --out /tmp/test_moe_mlp_ep

    python3 unittest/dsv4_moe_mlp_ep_cmodel.py [/tmp/test_moe_mlp_ep]
"""

import importlib.util
import sys

import torch

BUILD_DIR = sys.argv[1] if len(sys.argv) > 1 else "/tmp/test_moe_mlp_ep"
BS = 128


def _load(build_dir):
    spec = importlib.util.spec_from_file_location(
        "mm_init", f"{build_dir}/moe_mlp_w8a8_ep_init.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    op = m.TpuOp()
    op.init()
    return op


def deq(w, s):
    # w [K,N] fp8 (row-major), s [K/BS, N/BS] fp32
    K, N = w.shape
    out = w.float().clone()
    for k in range(K // BS):
        for n in range(N // BS):
            out[k*BS:(k+1)*BS, n*BS:(n+1)*BS] *= s[k, n]
    return out


def mlp_ref(xdeq, gw, gs, uw, us, dw, ds, limit):
    g = deq(gw, gs).T @ xdeq
    u = deq(uw, us).T @ xdeq
    g = g.clamp(max=limit)
    u = u.clamp(min=-limit, max=limit)
    a = torch.nn.functional.silu(g) * u
    return deq(dw, ds).T @ a


def run(op, H, M, E, K, has_shared=True, routed_scale=1.0, limit=10.0, seed=0):
    torch.manual_seed(seed)
    x = (torch.randn(1, H) * 0.5).to(torch.bfloat16)
    xq = x.to(torch.float8_e4m3fn).to(torch.float8_e4m3fn)  # host fp8
    xs = (torch.rand(1, H // BS) * 0.02 + 0.01).float()
    gw = (torch.randn(E, H, M) * 0.05).to(torch.float8_e4m3fn)
    uw = (torch.randn(E, H, M) * 0.05).to(torch.float8_e4m3fn)
    dw = (torch.randn(E, M, H) * 0.05).to(torch.float8_e4m3fn)
    gs = (torch.rand(E, H // BS, M // BS) * 0.02 + 0.01).float()
    us = (torch.rand(E, H // BS, M // BS) * 0.02 + 0.01).float()
    ds = (torch.rand(E, M // BS, H // BS) * 0.02 + 0.01).float()
    if has_shared:
        sgw = (torch.randn(H, M) * 0.05).to(torch.float8_e4m3fn)
        suw = (torch.randn(H, M) * 0.05).to(torch.float8_e4m3fn)
        sdw = (torch.randn(M, H) * 0.05).to(torch.float8_e4m3fn)
        sgs = (torch.rand(H // BS, M // BS) * 0.02 + 0.01).float()
        sus = (torch.rand(H // BS, M // BS) * 0.02 + 0.01).float()
        sds = (torch.rand(M // BS, H // BS) * 0.02 + 0.01).float()
    else:
        sgw = suw = sdw = sgs = sus = sds = None

    # pick k experts out of E
    ids_pick = torch.randperm(E)[:K]
    idx = torch.tensor([ids_pick.tolist()], dtype=torch.int32)
    wts = (torch.rand(1, K) + 0.1).to(torch.bfloat16)

    # CPU reference (single token): shared + sum_k w_k * expert_k, routed scaled
    xdeq = torch.zeros(H)
    xqf = x.to(torch.float8_e4m3fn).float()
    for k in range(H // BS):
        xdeq[k*BS:(k+1)*BS] = xqf[0, k*BS:(k+1)*BS] * xs[0, k]
    ref = torch.zeros(H)
    if has_shared:
        ref += mlp_ref(xdeq, sgw, sgs, suw, sus, sdw, sds, limit)
    for j in range(K):
        e = int(ids_pick[j])
        ref += wts[0, j].float() * routed_scale * mlp_ref(
            xdeq, gw[e], gs[e], uw[e], us[e], dw[e], ds[e], limit)

    dev = op
    bufs = {
        "out": torch.zeros(1, H, dtype=torch.bfloat16),
        "x": xq.view(1, 1, H).to(torch.float8_e4m3fn),
        "xs": xs.view(1, 1, H // BS),
        "gw": gw, "uw": uw, "dw": dw,
        "gs": gs.view(E, H // BS, M // BS), "us": us.view(E, H // BS, M // BS),
        "ds": ds.view(E, M // BS, H // BS),
        "idx": idx.view(1, 1, K), "wts": wts.view(1, 1, K),
        "ids": torch.arange(E, dtype=torch.int32).view(E),
        "sel": torch.zeros(E, 1, dtype=torch.int32),
        "wmid": torch.zeros(K, 1, dtype=torch.int32),
        "gbuf": torch.zeros(E, 1, dtype=torch.int8),
        "mbuf": torch.zeros(E, 1, K, dtype=torch.int8),
    }
    if has_shared:
        bufs.update({"sgw": sgw, "suw": suw, "sdw": sdw,
                     "sgs": sgs.view(H // BS, M // BS),
                     "sus": sus.view(H // BS, M // BS),
                     "sds": sds.view(M // BS, H // BS)})
    addr = {}
    for name, t in bufs.items():
        t = t.contiguous()
        bufs[name] = t
        addr[name] = op.dev_malloc(t.numel() * t.element_size())
        op.memcpy_h2d(addr[name], t)

    # cmodel bridge takes raw addresses; batch 1 selects the retiled path
    sh = [addr["sgw"], addr["suw"], addr["sdw"], addr["sgs"], addr["sus"], addr["sds"]] \
        if has_shared else [0]*6
    # generated sig: handle, out, in, is, gw..ds, select_experts,
    # routing_weights, shared_* (6), gather/scatter/gbuf/mbuf, scalars
    rst = op.py_moe_mlp_w8a8_ep_single_batch(
        op.handle,
        addr["out"], addr["x"], addr["xs"],
        addr["gw"], addr["uw"], addr["dw"], addr["gs"], addr["us"], addr["ds"],
        addr["idx"], addr["wts"],
        *sh,
        addr["sel"], addr["wmid"],  # gather/scatter scratch (unused at batch 1)
        addr["gbuf"], addr["mbuf"],
        BS, E, K, 1, H, M, 1, 1,
        1, limit, -limit,
        addr["ids"], 1 if has_shared else 0, routed_scale)
    if rst not in (0, None):
        print("kernel returned", rst)
        return False
    op.sync()
    op.memcpy_d2h(bufs["out"], addr["out"])
    got = bufs["out"].float().view(H)
    d = (got - ref).abs()
    cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
    rel = d.max().item() / max(1e-9, ref.abs().max().item())
    print(f"  H={H} M={M} E={E} k={K} shared={int(has_shared)} scale={routed_scale}: "
          f"out absmax {got.abs().max():.4g} (ref {ref.abs().max():.4g})  "
          f"rel {rel:.4g}  cos {cos:.8f}")
    for a in addr.values():
        op.dev_free(a)
    return cos > 0.999 and rel < 0.05


def main():
    op = _load(BUILD_DIR)
    ok = True
    for case in [
        dict(H=2048, M=512, E=1, K=1, has_shared=False, routed_scale=1.0),
        dict(H=2048, M=512, E=2, K=2, has_shared=False, routed_scale=1.0),
        dict(H=2048, M=512, E=2, K=1, has_shared=True, routed_scale=1.0),
        dict(H=4096, M=2048, E=32, K=6, has_shared=True, routed_scale=1.5),
        dict(H=4096, M=2048, E=32, K=6, has_shared=True, routed_scale=1.5, seed=1),
        dict(H=4096, M=2048, E=32, K=6, has_shared=False, routed_scale=1.5),
        dict(H=2048, M=512, E=8, K=4, has_shared=True, routed_scale=1.0),
    ]:
        ok = run(op, **case) and ok
    op.release()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
