"""Which integer formulations of the masked-input map survive this device."""
import torch, torch_tpu  # noqa
torch._dynamo.config.disable = True

torch.tpu.set_device(0); dev = torch.device("tpu:0")
ids = torch.tensor([271, 0, 9707, 5, 151900], dtype=torch.int64)
cpu_mask = (ids >= 0) & (ids < 75968)
cpu_m = cpu_mask * ids
cases = {
  "mul_bool_int64": lambda t: ((t >= 0) & (t < 75968)) * t,
  "where_int64": lambda t: torch.where((t >= 0) & (t < 75968), t, torch.zeros_like(t)),
  "masked_fill_int64": lambda t: t.masked_fill(~((t >= 0) & (t < 75968)), 0),
  "mul_bool_int32": lambda t: (((t >= 0) & (t < 75968)) * t.int()).long(),
  "where_int32": lambda t: torch.where((t >= 0) & (t < 75968), t.int(), torch.zeros_like(t.int())).long(),
}
d = ids.to(dev)
torch.tpu.synchronize()
for name, fn in cases.items():
    try:
        out = fn(d)
        torch.tpu.synchronize()
        h = out.cpu()
        print(f"{name:18s} ok={bool((h==cpu_m).all())} dtype={out.dtype} got={h.tolist()}", flush=True)
    except Exception as e:
        print(f"{name:18s} ERR {type(e).__name__}: {e}", flush=True)
