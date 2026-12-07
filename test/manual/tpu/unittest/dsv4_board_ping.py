import torch, torch_tpu
print("device_count", torch.tpu.device_count(), flush=True)
for d in range(torch.tpu.device_count()):
    try:
        torch.tpu.set_device(d)
        x = torch.ones(2, 2, device=f"tpu:{d}")
        print(d, "ok", x.sum().float().cpu().item(), flush=True)
    except Exception as e:
        print(d, "err", type(e).__name__, e, flush=True)
