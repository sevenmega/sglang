"""Check the batched-matmul, promotion, pow and softmax rewrites on the board."""
import torch
import torch_tpu  # noqa

from dsv4_tpu import patches

patches.apply()
torch.tpu.set_device(0)
D = "tpu:0"
torch.manual_seed(0)


def chk(tag, dev, ref):
    r = dev.float().cpu() if isinstance(dev, torch.Tensor) else dev
    print(f"{tag:22s} maxdiff={(r - ref.float().cpu()).abs().max().item():.3e}", flush=True)


cases = [
    ("MQA 4-D", torch.randn(1, 64, 16, 512).bfloat16(), torch.randn(1, 1, 512, 32).bfloat16()),
    ("same-batch 4-D", torch.randn(2, 4, 16, 512).bfloat16(), torch.randn(2, 4, 512, 32).bfloat16()),
    ("3-D bcast", torch.randn(8, 16, 512).bfloat16(), torch.randn(1, 512, 32).bfloat16()),
    ("4-D x 2-D", torch.randn(1, 64, 16, 512).bfloat16(), torch.randn(512, 32).bfloat16()),
    ("2-D", torch.randn(1024, 512).bfloat16(), torch.randn(512, 32).bfloat16()),
    ("matmul 4-D", torch.randn(1, 8, 16, 64).bfloat16(), torch.randn(1, 8, 64, 64).bfloat16()),
]
for tag, q, k in cases:
    chk(tag, q.to(D) @ k.to(D), q @ k)

a = torch.randn(1, 8, 16, 64).float()
b = torch.randn(1, 8, 16, 64).bfloat16()
chk("f32*bf16", a.to(D) * b.to(D), a * b)
x = torch.randn(4, 4).float()
chk("pow2", x.to(D).pow(2), x.pow(2))
sm = torch.randn(1, 2, 8, 32)
chk("softmax dim2", torch.softmax(sm.to(D), 2), torch.softmax(sm, 2))
li = torch.randn(1, 2, 8, 32)
chk("softmax -inf dim2", torch.softmax(torch.cat([li[..., :4, :], li[..., 4:, :] * 0 - 1e30], -2).to(D), -2),
    torch.softmax(torch.cat([li[..., :4, :], li[..., 4:, :] * 0 - 1e30], -2), -2))
