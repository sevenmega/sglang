"""One-op-per-process probe for the torch ops a DeepSeek-V4 layer needs.

Usage: python dsv4_opcheck.py <op>   (or no arg: run every op in a child process)
Each op runs in its own process because some failures are hard aborts inside the
device runtime, not Python exceptions.
"""
import subprocess
import sys

import torch
import torch_tpu  # noqa

DEV = "tpu:0"
S, D, H, B = 6, 4096, 4, 2


def dev(t):
    return t.to(DEV)


G = torch.Generator().manual_seed(0)
R = lambda *s: torch.randn(*s, generator=G)


def ops():
    def bmm3():
        return torch.bmm(dev(R(2, S, 64)), dev(R(2, 64, 8)))

    def mat4a():
        return dev(R(B, 3, S, 64)) @ dev(R(B, 3, 64, 8))

    def mat4b():
        return dev(R(1, 1, S, 64)) @ dev(R(B, 3, 64, 8))

    def mm_f32():
        return dev(R(S, D).float()) @ dev(R(D, 256).float())

    def mm_bf16_big():
        return dev(R(S, D).bfloat16()) @ dev(R(D, 2048).bfloat16())

    def mat4_hc():
        a = dev(R(1, S, H, H).bfloat16())
        b = dev(R(1, S, H, 16).bfloat16())
        return a.transpose(-1, -2) @ b

    def emb():
        return torch.nn.functional.embedding(dev(torch.tensor([1, 5, 19])), dev(R(1000, D).bfloat16()))

    def topk():
        return torch.topk(dev(R(S, 256)), 6, dim=-1, sorted=False).indices

    def sort():
        return torch.sort(dev(R(S, 256)), dim=-1).indices

    def scatter_():
        out = torch.full((1, 1, S, 13), float("-inf")).to(DEV)
        return out.scatter_(-1, dev(torch.zeros(1, 1, S, 3, dtype=torch.long)), 0.0)

    def masked_fill():
        x = dev(R(1, 1, S, 12))
        return x.masked_fill(dev(x) > 0, float("-inf")) + 0.0

    def index_add_():
        out = torch.zeros(S, D).to(DEV)
        return out.index_add_(0, dev(torch.tensor([0, 1, 1, 3])), dev(R(4, D)))

    def index_select():
        return torch.index_select(dev(R(S, D)), 0, dev(torch.tensor([0, 2])))

    def one_hot():
        return torch.nn.functional.one_hot(dev(torch.tensor([[1, 2], [0, 2]])), 256)

    def nonzero():
        return torch.nonzero(dev(torch.tensor([0.0, 1.0, 0.0, 2.0])))

    def softmax_f32():
        return torch.softmax(dev(R(S, 64).float()), -1)

    def catdim3():
        return torch.cat([dev(R(1, S, 4, 64)), dev(R(1, S, 4, 64))], dim=3)

    def gather():
        return torch.gather(dev(R(S, 256)), 1, dev(torch.zeros(S, 6, dtype=torch.long)))

    def arange():
        return torch.arange(6, device=DEV)

    def where():
        return torch.where(dev(torch.tensor([True, False])), dev(R(2)), dev(R(2)))

    def sigmoid():
        return torch.sigmoid(dev(R(S, H)))

    def relu():
        return torch.relu(dev(R(S, 64)))

    def sum_mid():
        return dev(R(S, H, D)).sum(dim=1)

    def chunk():
        return torch.chunk(dev(R(S, 4096)), 2, dim=-1)[0]

    def expand_add():
        a = dev(R(1, S, H, 64))
        b = dev(R(S, 64))
        return a + b.unsqueeze(1).unsqueeze(-2)

    def trans_contig():
        return dev(R(S, H, D)).transpose(0, 1).contiguous()

    def mul_broadcast_last():
        a = dev(R(S, H, 64))
        w = dev(R(S, H))
        return a * w.unsqueeze(-1)

    def rope_stack():
        x = dev(R(S, 64))
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    def repeat_interleave():
        return dev(R(S, 32)).repeat_interleave(2, dim=-1)

    def slice_assign():
        out = dev(torch.zeros(1, S, 8, 64))
        src = dev(R(1, S, 4, 64))
        out[:, :, 4:] = src
        return out

    def chunk2_apply():
        gu = dev(R(S, 4096))
        gate, up = gu.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate.clamp(max=10.0)) * up.clamp(-10.0, 10.0)

    def add_assign_():
        out = dev(R(S, D))
        out += dev(R(S, D))
        return out

    def transpose_3d():
        return dev(R(B, S, 64)).transpose(0, 1)

    def logits_mat():
        return dev(R(S, 4096)) @ dev(R(4096, 129280))

    return {k: v for k, v in locals().items() if callable(v) and k not in ("dev", "R", "ops")}


def main():
    table = ops()
    if len(sys.argv) > 1:
        name = sys.argv[1]
        out = table[name]()
        print(f"OK {name} {tuple(out.shape) if isinstance(out, torch.Tensor) else out}")
        return
    for name in table:
        r = subprocess.run(
            [sys.executable, __file__, name], capture_output=True, text=True, timeout=300
        )
        tail = (r.stdout + r.stderr).strip().splitlines()
        tail = [t for t in tail if not t.startswith("2026-") and "Patching torch.distributed" not in t]
        status = "OK  " if r.returncode == 0 else f"RC={r.returncode}"
        print(f"{status:8s} {name:28s} {tail[-1][:110] if tail else ''}")


if __name__ == "__main__":
    main()
