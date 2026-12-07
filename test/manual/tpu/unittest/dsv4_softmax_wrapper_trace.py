import torch
import torch_tpu  # noqa

from dsv4_tpu import patches

patches.apply()
torch.tpu.set_device(0)
D = "tpu:0"
torch.manual_seed(0)
x = torch.randn(1, 2, 8, 512)
xd = x.to(D)
ref = torch.softmax(x, 2).float()


def cmp(tag, a):
    a = a.float().cpu()
    print(f"{tag:36s} maxdiff={(a - ref).abs().max().item():.3e} nan={a.isnan().any().item()}", flush=True)


print("torch.softmax:", torch.softmax, flush=True)
print("Tensor.softmax:", torch.Tensor.softmax, flush=True)

# Replicate the wrapper body by hand using the *original* captured functions
orig_fn = patches._fix_softmax.__globals__.get("__ORIG_FN__")
moved = xd.transpose(2, 3).contiguous()
cmp("hand: fn(moved, 3)", torch.softmax(moved, 3).transpose(2, 3).contiguous())
cmp("api: fn(xd, 2)", torch.softmax(xd, 2))
cmp("api: xd.softmax(2)", xd.softmax(2))
cmp("api: xd.softmax(dim=2)", xd.softmax(dim=2))
cmp("api: F.softmax(xd,2)", torch.nn.functional.softmax(xd, 2))
