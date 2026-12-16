"""Numerical check of the DSV4 router kernels on the cmodel.

Builds the kernels as a `--gen_py` cmodel binding straight from the ppl_operator
source and compares both entries against the torch reference:
  - act: scores = sqrt(softplus(logits.float())).to(bf16), sel = scores + bias
  - weights: gather scores by ids, normalize per row, times routed scale

    PATH=/workspace/ppl/install/bin:$PATH PYTHONPATH=/workspace/ppl/python \\
    PPL_INSTALL_PATH=/workspace/ppl PPL_PROJECT_ROOT=/workspace/ppl \\
    PPL_RUNTIME_PATH=/workspace/ppl/deps \\
    python3 /workspace/ppl/python/tool/ppl_compile.py \\
      --src /workspace/ppl_operator/cpp/llm/dsv4_router_weights/dsv4_router_weights.pl \\
      --chip sg2260e --mode cmodel --gen_py --out /tmp/test_dsv4_router_weights

    python3 unittest/dsv4_router_weights_cmodel.py [/tmp/test_dsv4_router_weights]
"""

import importlib.util
import sys

import torch

BUILD_DIR = sys.argv[1] if len(sys.argv) > 1 else "/tmp/test_dsv4_router_weights"


def _load(build_dir):
    spec = importlib.util.spec_from_file_location(
        "rw_init", f"{build_dir}/dsv4_router_weights_init.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    op = m.TpuOp()
    op.init()
    return op


def run(op, n, experts, k, scale, seed=0):
    torch.manual_seed(seed)
    logits = torch.randn(1, n, 1, experts, dtype=torch.bfloat16) * 2.0
    bias = (torch.randn(1, 1, 1, experts) * 0.1).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(experts)[:k] for _ in range(n)]).to(torch.int32)
    ids = ids.view(1, n, 1, k).contiguous()

    # reference chain
    scores_ref = torch.sqrt(torch.nn.functional.softplus(logits.float())) \
        .to(torch.bfloat16)
    sel_ref = scores_ref + bias
    w_ref = torch.gather(scores_ref.float().view(n, experts), 1,
                         ids.view(n, k).long())
    w_ref = w_ref / (w_ref.sum(dim=-1, keepdim=True) + 1e-20) * scale
    w_ref = w_ref.to(torch.bfloat16).view(1, n, 1, k)

    bufs = {"logits": logits, "bias": bias, "ids": ids}
    addr = {}
    for name, t in bufs.items():
        t = t.contiguous()
        bufs[name] = t
        addr[name] = op.dev_malloc(t.numel() * t.element_size())
        op.memcpy_h2d(addr[name], t)
    scores = torch.zeros_like(logits)
    sel = torch.zeros_like(logits)
    weights = torch.zeros(1, n, 1, k, dtype=torch.bfloat16)
    for name, t in (("scores", scores), ("sel", sel), ("weights", weights)):
        addr[name] = op.dev_malloc(t.numel() * t.element_size())
        op.memcpy_h2d(addr[name], t)

    rst = op.py_dsv4_router_act_bf16(op.handle, addr["logits"], addr["bias"],
                                     addr["scores"], addr["sel"], n, experts)
    if rst not in (0, None):
        print("act kernel returned", rst)
        return False
    rst = op.py_dsv4_router_weights_bf16(op.handle, addr["scores"], addr["ids"],
                                         addr["weights"], scale, n, experts, k)
    if rst not in (0, None):
        print("weights kernel returned", rst)
        return False
    op.sync()
    op.memcpy_d2h(scores, addr["scores"])
    op.memcpy_d2h(sel, addr["sel"])
    op.memcpy_d2h(weights, addr["weights"])

    ok = True
    for name, got, exp in (("scores", scores, scores_ref),
                           ("sel", sel, sel_ref),
                           ("weights", weights, w_ref)):
        d = (got.float() - exp.float()).abs()
        cos = torch.nn.functional.cosine_similarity(
            got.float().flatten(), exp.float().flatten(), dim=0).item()
        eq = (got == exp).float().mean().item()
        print(f"  n={n:3d} E={experts:3d} k={k} {name:7s}: "
              f"maxdiff {d.max().item():.4g}  cos {cos:.8f}  exact {eq * 100:.1f}%")
        ok = ok and d.max().item() <= 0.002 and cos > 0.99999
    for a in addr.values():
        op.dev_free(a)
    return ok


def main():
    op = _load(BUILD_DIR)
    ok = True
    for case in [(1, 256, 6, 1.5), (8, 256, 6, 1.5), (64, 256, 6, 1.5),
                 (200, 256, 6, 1.5), (8, 256, 8, 1.0), (3, 512, 6, 2.5),
                 (1, 64, 4, 1.0), (70, 128, 8, 1.5)]:
        ok = run(op, *case) and ok
    op.release()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
