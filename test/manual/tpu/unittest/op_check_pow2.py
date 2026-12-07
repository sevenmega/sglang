import torch
import torch_tpu  # noqa

DEV = "tpu:0"
torch.tpu.set_device(0)

def cmp(name, a, b):
    d = (a.float() - b.float()).abs()
    nan = torch.isnan(b.float()).sum().item()
    print(f"{name:40s} maxabs={d.max().item():9.5f} nan_tpu={nan}/{b.numel()} "
          f"cpu[:4]={a.float().flatten()[:4].tolist()} tpu[:4]={b.float().flatten()[:4].tolist()}")

def run(name, fn, *ts):
    cs = [t.clone() for t in ts]
    ds = [t.to(DEV) for t in ts]
    with torch.no_grad():
        rc = fn(*cs)
        rt = fn(*ds).cpu()
    cmp(name, rc, rt)

ones = torch.ones(1, 5, 1024, dtype=torch.float32)
run("rsqrt ones f32", lambda a: torch.rsqrt(a), ones)
run("rsqrt ones bf16", lambda a: torch.rsqrt(a), ones.bfloat16())
m = torch.rand(1, 5, 1) + 0.5
run("rsqrt m 1x5x1", lambda a: torch.rsqrt(a), m)
run("rsqrt m 5x1", lambda a: torch.rsqrt(a), m.reshape(5, 1))
run("rsqrt m 5", lambda a: torch.rsqrt(a), m.reshape(5))
run("rsqrt 1024", lambda a: torch.rsqrt(a), torch.rand(1024) + 0.5)
run("rsqrt 1x5x1024", lambda a: torch.rsqrt(a), torch.rand(1, 5, 1024) + 0.5)

x = torch.tensor([[-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0]], dtype=torch.float32)
run("pow2 mixed sign", lambda a: a.pow(2), x)
run("pow2 neg only", lambda a: a.pow(2), -x.abs() - 0.1)
run("mul self mixed", lambda a: a * a, x)
run("pow3 mixed sign", lambda a: a.pow(3), x)

g = torch.Generator().manual_seed(1)
r = torch.randn(1, 5, 1024, generator=g).float()
run("pow2 randn f32", lambda a: a.pow(2), r)
run("mul self randn f32", lambda a: a * a, r)
run("pow2 randn bf16->f32", lambda a: a.bfloat16().float().pow(2), r)
