"""Probe the torch ops a DeepSeek-V4 layer needs, on one TPU device."""
import torch
import torch_tpu  # noqa

DEV = "tpu:0"
torch.tpu.set_device(0)
ok, bad = [], []


def tryop(name, fn):
    try:
        out = fn()
        if isinstance(out, torch.Tensor):
            out = out.cpu()
        print(f"OK   {name}  {tuple(out.shape) if hasattr(out, 'shape') else out}")
        ok.append(name)
    except Exception as e:
        print(f"FAIL {name}  {type(e).__name__}: {str(e)[:160]}")
        bad.append(name)


g = torch.Generator().manual_seed(0)
S, D, H = 6, 4096, 4


def dev(t):
    return t.to(DEV)


tryop("mm 2d", lambda: dev(torch.randn(S, D, generator=g)) @ dev(torch.randn(D, 1024, generator=g)))
tryop("mm 2d f32", lambda: dev(torch.randn(S, D, generator=g).float()) @ dev(torch.randn(D, 1024, generator=g).float()))
tryop("bmm 3d", lambda: torch.bmm(dev(torch.randn(2, S, D, generator=g)), dev(torch.randn(2, D, 64, generator=g))))
tryop("matmul 4d", lambda: dev(torch.randn(2, 3, S, D, generator=g)) @ dev(torch.randn(2, 3, D, 8, generator=g)))
tryop("matmul 4d broadcast", lambda: dev(torch.randn(1, 1, S, D, generator=g)) @ dev(torch.randn(2, 3, D, 8, generator=g)))
tryop("einsum", lambda: torch.einsum("bshd,bshe->bsde", dev(torch.randn(1, S, H, 8, generator=g)), dev(torch.randn(1, S, H, D, generator=g))))
emb = torch.randn(129280, D, generator=g)
tryop("embedding", lambda: torch.nn.functional.embedding(dev(torch.tensor([1, 5, 19])), dev(emb)))
xs = torch.randn(S, 256, generator=g)
tryop("topk", lambda: torch.topk(dev(xs), 6, dim=-1, sorted=False).indices)
tryop("sort", lambda: torch.sort(dev(xs), dim=-1).indices)
sc = torch.randn(1, 1, S, 12, generator=g)
tryop("scatter_", lambda: torch.zeros(1, 1, S, 13).to(DEV).scatter_(-1, dev(torch.zeros(1, 1, S, 3, dtype=torch.long)), 0.0))
tryop("masked_fill", lambda: dev(sc).masked_fill(dev(sc) > 0, float("-inf")))
tryop("index_add_", lambda: torch.zeros(S, D).to(DEV).index_add_(0, dev(torch.tensor([0, 1, 1, 3])), dev(torch.randn(4, D, generator=g))))
tryop("index_select", lambda: torch.index_select(dev(torch.randn(S, D, generator=g)), 0, dev(torch.tensor([0, 2]))))
tryop("one_hot", lambda: torch.nn.functional.one_hot(dev(torch.tensor([[1, 2], [0, 2]])), 256))
tryop("nonzero", lambda: torch.nonzero(dev(torch.tensor([0.0, 1.0, 0.0, 2.0]))))
tryop("softmax f32", lambda: torch.softmax(dev(torch.randn(S, 64, generator=g).float()), -1))
tryop("cat", lambda: torch.cat([dev(torch.randn(1, S, 4, D, generator=g)), dev(torch.randn(1, S, 4, D, generator=g))], dim=3))
tryop("gather", lambda: torch.gather(dev(xs), 1, dev(torch.zeros(S, 6, dtype=torch.long))))
tryop("arange", lambda: torch.arange(6, device=DEV))
tryop("where", lambda: torch.where(dev(torch.tensor([True, False])), dev(torch.randn(2, generator=g)), dev(torch.randn(2, generator=g))))
tryop("sigmoid", lambda: torch.sigmoid(dev(torch.randn(S, H, generator=g))))
tryop("relu", lambda: torch.relu(dev(torch.randn(S, 64, generator=g))))
tryop("cumsum", lambda: torch.cumsum(dev(torch.randn(S, D, generator=g)), -1))
tryop("transpose+contig", lambda: dev(torch.randn(S, H, D, generator=g)).transpose(0, 1).contiguous())
tryop("view/reshape", lambda: dev(torch.randn(2, S, D, generator=g)).view(-1, S, D))
tryop("expand", lambda: dev(torch.randn(1, S, 1, D, generator=g)).expand(-1, -1, H, -1))
tryop("sum dim", lambda: dev(torch.randn(S, H, D, generator=g)).sum(dim=1))
tryop("chunk", lambda: torch.chunk(dev(torch.randn(S, 4096, generator=g)), 2, dim=-1)[0])
tryop("split", lambda: dev(torch.randn(S, 20, generator=g)).split([4, 4, 12], dim=-1))
tryop("rmsnorm-like", lambda: (lambda x: x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6).to(x.dtype))(dev(torch.randn(S, D, generator=g))))
tryop("matmul [S,H,H]x[S,H,D] 4d", lambda: dev(torch.randn(1, S, H, H, generator=g)) @ dev(torch.randn(1, S, H, 16, generator=g)))
tryop("matmul batched permute last", lambda: dev(torch.randn(1, S, H, H, generator=g)).transpose(-1, -2) @ dev(torch.randn(1, S, H, 16, generator=g)))
print("\nFAILED:", bad)
