"""Characterize the backend softmax over a non-last dimension.

`torch.softmax(x, dim=-1)` matches the host; `dim=2` on a 4-D tensor does not,
with or without `-inf` entries. This pins down which form is usable, since the
CSA/HCA compressor softmaxes its gate tensor over dim=2.
"""
import torch
import torch_tpu  # noqa

torch.tpu.set_device(0)
D = "tpu:0"


def cmp(tag, cpu, dev):
    cpu, dev = cpu.float().cpu(), dev.float().cpu()
    print(f"{tag:34s} maxdiff={(cpu-dev).abs().max().item():.3e} "
          f"rowsum_cpu={cpu.sum(-1).flatten()[:3].tolist()} "
          f"rowsum_tpu={dev.sum(-1).flatten()[:3].tolist()}", flush=True)


def run(tag, x, dim):
    x = x.contiguous()
    cmp(tag + " native", torch.softmax(x, dim=dim), torch.softmax(x.to(D), dim=dim))
    cmp(tag + " fp32", torch.softmax(x, dim=dim, dtype=torch.float32),
        torch.softmax(x.to(D), dim=dim, dtype=torch.float32))


torch.manual_seed(0)
x = torch.randn(1, 2, 8, 512)
run("4d dim=2 finite", x, 2)
run("4d dim=2 finite fp32in", x.float(), 2)
xi = x.clone()
xi[..., :4, :] = float("-inf")
run("4d dim=2 -inf", xi, 2)
x3 = torch.randn(1, 8, 512)
xi3 = x3.clone()
xi3[:, :4, :] = float("-inf")
run("3d dim=1 -inf", xi3, 1)
run("3d dim=1 finite", x3, 1)
run("3d dim=-1 finite", x3, -1)

# transpose form: move the softmax axis last
for tag, xin in (("4d finite", x), ("4d -inf", xi)):
    t = xin.transpose(2, 3).contiguous()
    cpu = torch.softmax(xin, dim=2)
    dev = torch.softmax(t.to(D), dim=-1).transpose(2, 3).contiguous()
    cmp(tag + " via transpose", cpu, dev)

# manual form
for tag, xin in (("4d finite", x), ("4d -inf", xi)):
    xd = xin.to(D)
    m = xd.max(dim=2, keepdim=True).values
    e = torch.exp(xd - m)
    dev = e / e.sum(dim=2, keepdim=True)
    cmp(tag + " manual exp/sum", torch.softmax(xin, dim=2), dev)
