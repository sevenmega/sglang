"""Repeat the compressor-shaped softmax on the board to see if NaN is intermittent."""
import torch
import torch_tpu  # noqa

from dsv4_tpu import patches

patches.apply()
torch.tpu.set_device(0)
D = "tpu:0"
torch.manual_seed(0)
x = torch.randn(1, 2, 8, 512)
ref = torch.softmax(x, 2).float()
xd = x.to(D)

for i in range(10):
    y = torch.softmax(xd, 2).float().cpu()
    print(f"{i} maxdiff={(y - ref).abs().max().item():.3e} nan={y.isnan().any().item()}", flush=True)

# same shape, with -inf block (compressor gate style, masked future)
xi = x.clone()
xi[..., 4:, :] = float("-inf")
refi = torch.softmax(xi, 2).float()
xid = xi.to(D)
for i in range(6):
    y = torch.softmax(xid, 2).float().cpu()
    print(f"inf {i} maxdiff={(y - refi).abs().max().item():.3e} nan={y.isnan().any().item()}", flush=True)
