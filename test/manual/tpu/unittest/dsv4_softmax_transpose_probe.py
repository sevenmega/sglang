import torch
import torch_tpu  # noqa

torch.tpu.set_device(0)
D = "tpu:0"
torch.manual_seed(0)
x = torch.randn(1, 2, 8, 512).to(D)
cpu = x.cpu()


def cmp(tag, a, ref):
    a, ref = a.float().cpu(), ref.float().cpu()
    print(f"{tag:32s} maxdiff={(a - ref).abs().max().item():.3e} nan={a.isnan().any().item()}", flush=True)


t = x.transpose(2, 3)
cmp("transpose alone", t, cpu.transpose(2, 3))
tc = t.contiguous()
cmp("transpose+contiguous", tc, cpu.transpose(2, 3).contiguous())
s = torch.softmax(tc, -1)
cmp("softmax(dim=-1)", s, torch.softmax(cpu.transpose(2, 3).contiguous(), -1))
back = s.transpose(2, 3)
cmp("result transpose back", back, torch.softmax(cpu, 2))
bc = back.contiguous()
cmp("result contiguous back", bc, torch.softmax(cpu, 2))

# is it the call signature? original(input, dim) vs keyword
s2 = torch.softmax(tc, dim=-1)
cmp("softmax(dim=-1) kw", s2, torch.softmax(cpu.transpose(2, 3).contiguous(), -1))
s3 = torch.softmax(tc, 3)
cmp("softmax(3) pos", s3, torch.softmax(cpu.transpose(2, 3).contiguous(), -1))
