import torch
import torch_tpu  # noqa

DEV = "tpu:0"
torch.tpu.set_device(0)
g = torch.Generator().manual_seed(0)

def cmp(name, a, b):
    d = (a.float() - b.float()).abs()
    rel = (d.norm() / a.float().norm().clamp_min(1e-6)).item()
    cos = torch.nn.functional.cosine_similarity(
        a.float().flatten(), b.float().flatten(), dim=0
    ).item()
    nbad = (d > 1e-2).sum().item()
    print(f"{name:34s} maxabs={d.max().item():9.5f} mean={d.mean().item():9.6f} "
          f"rel={rel:8.3%} cos={cos:.6f} nbad={nbad}/{d.numel()}")

def run(name, fn, *tensors):
    cpu = [t.clone() for t in tensors]
    tpu = [t.to(DEV) for t in tensors]
    with torch.no_grad():
        rc = fn(*cpu)
        rt = fn(*tpu).cpu()
    cmp(name, rc, rt)

x = torch.randn(1, 5, 1024, generator=g).bfloat16()
w = torch.randn(1024, generator=g).bfloat16()

xf = x.float()
run("to(float)", lambda a: a.float(), x)
run("pow2", lambda a: a.float().pow(2), x)
run("mean(-1,keep)", lambda a: a.float().mean(-1, keepdim=True), x)
run("mean(-1)", lambda a: a.float().mean(-1), x)
m = x.float().mean(-1, keepdim=True)
run("add eps", lambda a: a + 1e-6, m)
run("rsqrt", lambda a: torch.rsqrt(a + 1e-6), m)
run("mul scalar", lambda a: a.float() * 0.5, x)
run("mul broadcast", lambda a, b: a.float() * b, x, m)
run("to(bf16)", lambda a: a.float().to(torch.bfloat16), x)
run("weight mul", lambda a, b: a * b, x, w)

# rmsnorm composed (as HF does)
def rmsnorm(a, wt):
    v = a.float()
    v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6)
    return wt * v.to(a.dtype)
run("rmsnorm composed", rmsnorm, x, w)

# matmuls at layer shapes
for (M, K, N) in [(5, 1024, 1024), (5, 1024, 3072), (5, 3072, 1024), (5, 128, 5), (5, 5, 128)]:
    a = torch.randn(M, K, generator=g).bfloat16()
    b = torch.randn(K, N, generator=g).bfloat16()
    run(f"mm {M}x{K}x{N}", lambda a, b: a @ b, a, b)

# attention scores pieces
q = torch.randn(5, 128, generator=g).bfloat16()
k = torch.randn(5, 128, generator=g).bfloat16()
run("q@k.T 5x128x5", lambda a, b: a @ b.t().contiguous(), q, k)
s = torch.randn(5, 5, generator=g).bfloat16()
run("softmax 5x5", lambda a: torch.softmax(a.float(), -1), s)
run("softmax bf16->bf16", lambda a: torch.softmax(a, -1), s)
run("silu", lambda a: torch.nn.functional.silu(a), torch.randn(1, 5, 3072, generator=g).bfloat16())
