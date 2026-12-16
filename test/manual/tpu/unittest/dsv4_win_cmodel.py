"""Numerical check of the fused window-build PPL kernel on the cmodel.

Builds the kernel as a `--gen_py` cmodel binding straight from the
ppl_operator source (no board needed, no torch_tpu device init), then
compares its outputs against a torch reference of the HF CSA window build
(softmax-gated slot sum, RMSNorm, interleaved RoPE, overlap state) over
several shapes and prior/output combinations.

    PATH=/workspace/ppl/install/bin:$PATH PYTHONPATH=/workspace/ppl/python \\
    PPL_INSTALL_PATH=/workspace/ppl PPL_PROJECT_ROOT=/workspace/ppl \\
    PPL_RUNTIME_PATH=/workspace/ppl/deps \\
    python3 /workspace/ppl/python/tool/ppl_compile.py \\
      --src /workspace/ppl_operator/cpp/llm/dsv4_win_build/dsv4_win_build.pl \\
      --chip sg2260e --mode cmodel --gen_py --out /tmp/test_dsv4_win_build

    python3 unittest/dsv4_win_cmodel.py [/tmp/test_dsv4_win_build]
"""

import importlib.util
import sys

import torch

BUILD_DIR = sys.argv[1] if len(sys.argv) > 1 else "/tmp/test_dsv4_win_build"


def _load(build_dir):
    spec = importlib.util.spec_from_file_location(
        "win_init", f"{build_dir}/dsv4_win_build_init.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    op = m.TpuOp()
    op.init()
    return op


def _ref(chunk_kv, chunk_gate, bias, prior_kv, prior_gate, gamma,
         cos_half, sin_half, first_pos, eps):
    B, T, twoD = chunk_kv.shape
    D = twoD // 2
    ratio = bias.shape[0]
    nw = T // ratio
    ckv = chunk_kv.view(B, nw, ratio, -1)
    cgate = chunk_gate.view(B, nw, ratio, -1) + bias
    new_kv = torch.zeros(B, nw, 2 * ratio, D, dtype=torch.bfloat16)
    new_gate = torch.full((B, nw, 2 * ratio, D), float("-inf"),
                          dtype=torch.bfloat16)
    new_kv[:, :, ratio:] = ckv[..., D:]
    new_gate[:, :, ratio:] = cgate[..., D:]
    if nw > 1:
        new_kv[:, 1:, :ratio] = ckv[:, :-1, :, :D]
        new_gate[:, 1:, :ratio] = cgate[:, :-1, :, :D]
    if prior_kv is not None:
        new_kv[:, 0, :ratio] = prior_kv
        new_gate[:, 0, :ratio] = prior_gate
    ovk = ckv[:, -1, :, :D].clone()
    ovg = cgate[:, -1, :, :D].clone()
    weighted = (new_kv * new_gate.softmax(dim=2, dtype=torch.float32)
                .to(new_kv.dtype)).sum(dim=2)
    x = weighted.float()
    var = x.pow(2).mean(-1, keepdim=True)
    y = (x * torch.rsqrt(var + eps)).to(torch.bfloat16) * gamma
    positions = torch.arange(nw) * ratio + first_pos
    ce = cos_half[positions].repeat_interleave(2, dim=-1).float()
    se = sin_half[positions].repeat_interleave(2, dim=-1).float()
    xf = y.float()
    rd = ce.shape[-1]
    nope, rope = xf[..., :-rd], xf[..., -rd:]
    rh = torch.stack((-rope[..., 1::2], rope[..., 0::2]), dim=-1).flatten(-2)
    rotated = (rope * ce.unsqueeze(0) + rh * se.unsqueeze(0)).to(torch.bfloat16)
    out = torch.cat([nope.to(torch.bfloat16), rotated], dim=-1)
    return out, ovk, ovg


def run(op, D, B, nw, first_pos, has_prior, write_ov, seed=0):
    torch.manual_seed(seed)
    ratio, rope = 4, 64
    T = nw * ratio
    chunk_kv = torch.randn(B, T, 2 * D, dtype=torch.bfloat16)
    chunk_gate = torch.randn(B, T, 2 * D, dtype=torch.bfloat16)
    bias = torch.randn(ratio, 2 * D, dtype=torch.bfloat16) * 0.5
    prior_kv = torch.randn(B, ratio, D, dtype=torch.bfloat16) if has_prior else None
    prior_gate = torch.randn(B, ratio, D, dtype=torch.bfloat16) if has_prior else None
    gamma = (torch.randn(D) * 0.1 + 1.0).to(torch.bfloat16)
    pos = torch.arange(first_pos + nw * ratio + 4, dtype=torch.float32)
    theta = 1.0 / (160000.0 ** (torch.arange(0, rope, 2).float() / rope))
    ang = torch.outer(pos, theta)
    cos_half = torch.cos(ang).to(torch.bfloat16)
    sin_half = torch.sin(ang).to(torch.bfloat16)
    cos_tab = torch.cat([cos_half, cos_half], dim=-1).contiguous()
    sin_tab = torch.cat([sin_half, sin_half], dim=-1).contiguous()
    eps = 1e-6
    out_ref, ovk_ref, ovg_ref = _ref(
        chunk_kv, chunk_gate, bias, prior_kv, prior_gate, gamma,
        cos_half, sin_half, first_pos, eps)

    bufs = {
        "ckv": chunk_kv, "cgate": chunk_gate, "bias": bias, "gamma": gamma,
        "cos": cos_tab, "sin": sin_tab,
        "pk": prior_kv if has_prior else torch.zeros(B, ratio, D, dtype=torch.bfloat16),
        "pg": prior_gate if has_prior else torch.zeros(B, ratio, D, dtype=torch.bfloat16),
        "out": torch.zeros(B, nw, D, dtype=torch.bfloat16),
        "ovk": torch.zeros(B, ratio, D, dtype=torch.bfloat16),
        "ovg": torch.zeros(B, ratio, D, dtype=torch.bfloat16),
    }
    addr = {}
    for k, t in bufs.items():
        t = t.contiguous()
        bufs[k] = t
        addr[k] = op.dev_malloc(t.numel() * t.element_size())
        op.memcpy_h2d(addr[k], t)
    f = (op.py_dsv4_win_build_d512_bf16 if D == 512
         else op.py_dsv4_win_build_d128_bf16)
    rst = f(op.handle, addr["ckv"], addr["cgate"], addr["bias"],
            addr["pk"], addr["pg"], addr["gamma"], addr["cos"], addr["sin"],
            addr["out"], addr["ovk"], addr["ovg"], B, nw, first_pos,
            1 if has_prior else 0, 1 if write_ov else 0, eps)
    if rst not in (0, None):
        print("kernel returned", rst)
        return False
    op.sync()
    op.memcpy_d2h(bufs["out"], addr["out"])
    op.memcpy_d2h(bufs["ovk"], addr["ovk"])
    op.memcpy_d2h(bufs["ovg"], addr["ovg"])

    def cmp(name, got, exp):
        d = (got.float() - exp.float()).abs()
        cos = torch.nn.functional.cosine_similarity(
            got.float().flatten(), exp.float().flatten(), dim=0).item()
        eq = (got == exp).float().mean().item()
        print(f"  {name}: maxdiff {d.max().item():.4g}  cos {cos:.8f}"
              f"  exact {eq * 100:.1f}%")
        return d.max().item() <= 0.03125 and cos > 0.99999

    print(f"D={D} B={B} nw={nw} pos={first_pos} prior={has_prior} ov={write_ov}")
    ok = cmp("out", bufs["out"], out_ref)
    if write_ov:
        ok = cmp("ovk", bufs["ovk"], ovk_ref) and ok
        ok = cmp("ovg", bufs["ovg"], ovg_ref) and ok
    for a in addr.values():
        op.dev_free(a)
    return ok


def main():
    op = _load(BUILD_DIR)
    ok = True
    for case in [
        (512, 1, 1, 4, 1, 1),
        (512, 1, 1, 8, 0, 1),
        (512, 1, 5, 12, 1, 1),
        (512, 2, 3, 0, 0, 1),
        (128, 1, 1, 4, 1, 1),
        (128, 1, 4, 16, 0, 1),
        (128, 2, 2, 8, 1, 0),
    ]:
        ok = run(op, *case) and ok
    op.release()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())