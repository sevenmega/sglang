import sys

import torch
import torch_tpu  # noqa

torch.tpu.set_device(0)
D = "tpu:0"
G = torch.Generator().manual_seed(0)
R = lambda *s: torch.randn(*s, generator=G)
S, H, DD = 6, 4, 32
h = R(1, S, H, H).bfloat16()
hs = R(1, S, H, DD).bfloat16()
ref = h.transpose(-1, -2).float() @ hs.float()
mode = sys.argv[1]

if mode == "einsum_f32":
    o = torch.einsum("bsij,bsjd->bsid", h.to(D).transpose(-1, -2).float(), hs.to(D).float())
elif mode == "einsum_bf16":
    o = torch.einsum("bsij,bsjd->bsid", h.to(D).transpose(-1, -2), hs.to(D))
elif mode == "elemwise":
    ht = h.to(D).transpose(-1, -2).float().unsqueeze(-1)
    hd = hs.to(D).float().unsqueeze(-3)
    o = (ht * hd).sum(-3)
elif mode == "elemwise_bf16":
    ht = h.to(D).transpose(-1, -2).unsqueeze(-1)
    hd = hs.to(D).unsqueeze(-3)
    o = (ht * hd).sum(-3)
elif mode == "loop_j":
    ht = h.to(D).transpose(-1, -2).float()
    hd = hs.to(D).float()
    o = ht[..., 0].unsqueeze(-1) * hd[..., 0, :]
    for j in range(1, H):
        o = o + ht[..., j].unsqueeze(-1) * hd[..., j, :]
elif mode == "matmul_sd":
    # out[i,d] = sum_j combT[i,j] hs[j,d]; fold bs to rows: use 4D matmul
    o = h.to(D).transpose(-1, -2) @ hs.to(D)
else:
    raise SystemExit(f"unknown {mode}")

d = (o.cpu().float() - ref).abs().max().item()
print(f"OK {mode} maxabs={d:.6g} refabs={ref.abs().max().item():.4g}")
