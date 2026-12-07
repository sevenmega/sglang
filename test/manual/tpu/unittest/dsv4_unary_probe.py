"""One device unary op per process, to find which tpudnn kernel hangs.

    USE_PPL=0 python dsv4_unary_probe.py exp

The op name is printed before the device call, so if the process is killed on
timeout the log still says which op was attempted. A hang here wedges the
board (killing a process stuck in a kernel leaves the driver mutex locked), so
run the ops one at a time and stop at the first timeout.
"""
import sys

import torch
import torch_tpu  # noqa

OPS = {
    "clamp_min": lambda t: torch.clamp_min(t, 0),
    "abs": lambda t: t.abs(),
    "neg": lambda t: -t,
    "exp": lambda t: torch.exp(t),
    "log1p": lambda t: torch.log1p(t),
    "sqrt": lambda t: torch.sqrt(t),
}

name = sys.argv[1]
fn = OPS[name]
torch.tpu.set_device(0)
x = torch.linspace(-12.0, 6.0, 361)
d = x.to("tpu:0")
torch.tpu.synchronize()
print(f"running {name} on device", flush=True)
out = fn(d)
torch.tpu.synchronize()
got = out.float().cpu()
print(f"{name}: maxabs={(got - fn(x)).abs().max().item():.4g} "
      f"nan={int(torch.isnan(got).sum())}", flush=True)
