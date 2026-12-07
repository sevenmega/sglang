"""Weight upload for the SG2260E backend.

`model.to("tpu:0")` corrupts weights: the copies are asynchronous, the host source
tensors `.to()` drops are freed before the DMA reads them, and a copy is not
ordered against the next compute. Observed as a parameter holding 8e36 after
`.to()` and as forward outputs that drift on every repeat. Upload parameters one
by one against a live host clone and wait for the copies to land before the host
copies go away.
"""
import torch


def upload(module, device):
    moved = []
    for _, p in list(module.named_parameters()) + list(module.named_buffers()):
        host = p.detach().clone()
        moved.append((p, host, host.to(device)))
    torch.tpu.synchronize()
    for p, _host, dev in moved:
        p.data = dev
    torch.tpu.synchronize()
    device = torch.device(device)
    for child in module.children():
        _move_tensors(child, device)


def _move_tensors(module, device):
    # Non-parameter tensors (rotary inverse frequencies and similar) still need
    # to follow the module; they are tiny, so a waited copy is fine. The host
    # clones have to outlive the copy, same as in `upload`.
    keep = []
    for key, value in list(vars(module).items()):
        if isinstance(value, torch.Tensor) and value.device.type == "cpu":
            keep.append((module, key, value.detach().clone()))
    torch.tpu.synchronize()
    for module, key, host in keep:
        setattr(module, key, host.to(device))
    torch.tpu.synchronize()
    del keep
