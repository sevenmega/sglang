import torch
import torch_tpu  # noqa

DEV = "tpu:0"
torch.tpu.set_device(0)

def show(name, a, b):
    d = (a.float() - b.float()).abs()
    bad = (d > 1e-3).nonzero()
    print(f"\n{name}: shape={tuple(a.shape)} nbad={bad.shape[0]}/{d.numel()} maxabs={d.max().item():.5f}")
    if bad.shape[0]:
        print("  first bad idx:", bad[:8].tolist())
        i = tuple(bad[0].tolist())
        print(f"  at {i}: cpu={a[i].item():.6f} tpu={b[i].item():.6f}")
        flat_a = a.float().flatten()
        flat_b = b.float().flatten()
        idx = bad[:6, -1].tolist() if bad.shape[1] == 1 else None
        if idx is None:
            fi = bad[0, -1].item()
            print("  row tail cpu:", flat_a[fi-3:fi+4].tolist())
            print("  row tail tpu:", flat_b[fi-3:fi+4].tolist())

def cmp(name, fn, *ts):
    cs = [t.clone() for t in ts]
    ds = [t.to(DEV) for t in ts]
    with torch.no_grad():
        rc = fn(*cs)
        rt = fn(*ds).cpu()
    show(name, rc, rt)

for shape in [(1024,), (1, 1024), (5, 1024), (1, 5, 1024), (5120,), (4, 5, 1024), (2, 3, 7, 1024)]:
    x = torch.arange(1, 1 + torch.tensor(shape).prod().item(), dtype=torch.float32).reshape(shape) % 100
    x = x / 10.0
    cmp(f"pow2 {shape}", lambda a: a.pow(2), x)
    cmp(f"mul self {shape}", lambda a: a * a, x)

x = torch.arange(1, 1025, dtype=torch.float32) / 10.0
cmp("rsqrt const", lambda a: torch.rsqrt(a), x)
cmp("sqrt", lambda a: torch.sqrt(a), x)
cmp("exp", lambda a: torch.exp(a), x)
cmp("reciprocal", lambda a: torch.reciprocal(a), x)
cmp("pow 3", lambda a: a.pow(3), x)
cmp("pow 0.5", lambda a: a.pow(0.5), x)
