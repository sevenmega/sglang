"""Correctness (not just availability) of candidate DSV4 ops: CPU vs TPU."""
import torch
import torch_tpu  # noqa

DEV = "tpu:0"
torch.tpu.set_device(0)
G = torch.Generator().manual_seed(0)
R = lambda *s: torch.randn(*s, generator=G)
res = []


def chk(name, cf, tf):
    try:
        a = cf()
        b = tf().cpu()
        if not isinstance(a, torch.Tensor):
            a = torch.as_tensor(a)
        if a.dtype != b.dtype and a.is_floating_point():
            a = a.float()
            b = b.float()
        if a.shape != b.shape:
            res.append((name, f"SHAPE {tuple(a.shape)} vs {tuple(b.shape)}"))
        elif a.is_floating_point():
            d = (a.float() - b.float()).abs().max().item()
            res.append((name, f"maxabs={d:.6g}"))
        else:
            eq = (a == b).float().mean().item()
            res.append((name, f"exact={eq:.4f}"))
    except Exception as e:
        res.append((name, f"FAIL {type(e).__name__}: {str(e)[:100]}"))
    print(f"{res[-1][0]:22s} {res[-1][1]}", flush=True)


# matmul shapes used by the model
for shp in [(6, 4096, 1024), (6, 4096, 32768), (6, 1024, 32768), (6, 4096, 2048), (1, 4096, 512)]:
    A, Bm = R(*shp[:2]).bfloat16(), R(shp[1], shp[2]).bfloat16()
    chk(f"mm{shp}", lambda: (A @ Bm).float(), lambda: (A.to(DEV) @ Bm.to(DEV)).float())

A, Bm = R(2, 3, 6, 64).bfloat16(), R(2, 3, 64, 8).bfloat16()
chk("matmul4d", lambda: (A @ Bm).float(), lambda: (A.to(DEV) @ Bm.to(DEV)).float())

# grouped linear (8 groups) via bmm and via per-group mm
x = R(6, 8 * 4096).bfloat16()
w = R(8 * 1024, 4096).bfloat16()


def gl_cpu():
    ww = w.view(8, -1, 4096).transpose(1, 2)
    xx = x.reshape(-1, 8, 4096).transpose(0, 1)
    return torch.bmm(xx, ww).transpose(0, 1).reshape(6, 8, -1).float()


def gl_tpu():
    ww = w.to(DEV).view(8, -1, 4096).transpose(1, 2)
    xx = x.to(DEV).reshape(-1, 8, 4096).transpose(0, 1)
    return torch.bmm(xx, ww).transpose(0, 1).reshape(6, 8, -1).float()


chk("grouped_bmm", gl_cpu, gl_tpu)

# hyper-connection combine: [S,H,H]^T @ [S,H,D]
h = R(1, 6, 4, 4).bfloat16()
hs = R(1, 6, 4, 32).bfloat16()
chk(
    "hc_comb_einsum",
    lambda: torch.einsum("bsij,bsjd->bsid", h.float(), hs.float()),
    lambda: torch.einsum("bsij,bsjd->bsid", h.to(DEV).float(), hs.to(DEV).float()),
)
chk(
    "hc_comb_elemwise",
    lambda: (h.transpose(-1, -2).float().unsqueeze(-1) * hs.float().unsqueeze(-3)).sum(-2),
    lambda: (
        h.to(DEV).transpose(-1, -2).float().unsqueeze(-1) * hs.to(DEV).float().unsqueeze(-3)
    ).sum(-2),
)

# attention core: [1,64,6,512] q @ kv[1,1,6,512].T
q = R(1, 64, 6, 512).bfloat16()
k = R(1, 1, 6, 512).bfloat16()
chk(
    "attn_scores_4d",
    lambda: torch.matmul(q, k.transpose(-1, -2)).float(),
    lambda: torch.matmul(q.to(DEV), k.to(DEV).transpose(-1, -2)).float(),
)
p = torch.softmax(torch.matmul(q, k.transpose(-1, -2)).float(), -1).bfloat16()
v = R(1, 1, 6, 512).bfloat16()
chk(
    "attn_out_4d",
    lambda: torch.matmul(p, v).float(),
    lambda: torch.matmul(p.to(DEV), v.to(DEV)).float(),
)

# topk on [6,256] router scores
sc = R(6, 256).float()
chk(
    "topk_vals",
    lambda: torch.topk(sc, 6, dim=-1, sorted=False).indices.sort(-1).values,
    lambda: torch.topk(sc.to(DEV), 6, dim=-1, sorted=False).indices.sort(-1).values,
)
# indexer topk over ~16 entries
sc2 = R(6, 16).float()
chk(
    "topk_idx",
    lambda: torch.topk(sc2, 4, dim=-1).indices,
    lambda: torch.topk(sc2.to(DEV), 4, dim=-1).indices,
)
chk("sort", lambda: torch.sort(sc, dim=-1).indices, lambda: torch.sort(sc.to(DEV), dim=-1).indices)
chk("gather", lambda: torch.gather(sc, 1, torch.arange(6).view(-1, 1)), lambda: torch.gather(sc.to(DEV), 1, torch.arange(6).view(-1, 1).to(DEV)))
chk("softmax", lambda: torch.softmax(sc, -1), lambda: torch.softmax(sc.to(DEV), -1))
EMB = R(100, 64).bfloat16()
chk("embedding", lambda: torch.nn.functional.embedding(torch.tensor([3, 17]), EMB), lambda: torch.nn.functional.embedding(torch.tensor([3, 17]).to(DEV), EMB.to(DEV)))
chk("nonzero", lambda: torch.nonzero(torch.tensor([0.0, 1.0, 0.0, 2.0])), lambda: torch.nonzero(torch.tensor([0.0, 1.0, 0.0, 2.0]).to(DEV)))
IA = R(4, 32)
chk("index_add", lambda: torch.zeros(6, 32).index_add_(0, torch.tensor([0, 1, 1, 3]), IA), lambda: torch.zeros(6, 32).to(DEV).index_add_(0, torch.tensor([0, 1, 1, 3]).to(DEV), IA.to(DEV)))
SD = R(6, 4, 32)
chk("sum_dim2", lambda: SD.sum(2), lambda: SD.to(DEV).sum(2))
mf_x = R(6, 16)
mf_m = torch.rand(6, 16, generator=G) > 0.5
chk(
    "masked_fill",
    lambda: mf_x.masked_fill(mf_m, float("-inf")),
    lambda: mf_x.to(DEV).masked_fill(mf_m.to(DEV), float("-inf")),
)

for n, r in res:
    print(f"{n:22s} {r}")
