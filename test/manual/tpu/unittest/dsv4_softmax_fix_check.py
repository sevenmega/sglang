"""Re-run the dim!=last softmax measurements with `patches.apply()` in effect."""
import torch
import torch_tpu  # noqa

from dsv4_tpu import patches

patches.apply()
torch.tpu.set_device(0)
D = "tpu:0"


def cmp(tag, cpu, dev):
    cpu, dev = cpu.float().cpu(), dev.float().cpu()
    print(f"{tag:34s} maxdiff={(cpu - dev).abs().max().item():.3e}", flush=True)


def run(tag, x, dim):
    x = x.contiguous()
    cmp(tag + " native", torch.softmax(x, dim=dim), torch.softmax(x.to(D), dim=dim))
    cmp(tag + " fp32", torch.softmax(x, dim=dim, dtype=torch.float32),
        torch.softmax(x.to(D), dim=dim, dtype=torch.float32))


torch.manual_seed(0)
x = torch.randn(1, 2, 8, 512)
run("4d dim=2 finite", x, 2)
xi = x.clone()
xi[..., :4, :] = float("-inf")
run("4d dim=2 -inf", xi, 2)
x3 = torch.randn(1, 8, 512)
xi3 = x3.clone()
xi3[:, :4, :] = float("-inf")
run("3d dim=1 -inf", xi3, 1)
run("3d dim=-1 finite", x3, -1)
cmp("method form dim=2", torch.softmax(x, dim=2), x.to(D).softmax(dim=2))
