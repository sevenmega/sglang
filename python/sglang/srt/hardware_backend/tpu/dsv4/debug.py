"""Debug readbacks for the in-tree DSV4 TPU path (SGLANG_DSV4_TPU_DEBUG=1).

Lines use the same ``[tp dbg r<RANK> p<PID>] L<layer>.<name>: nan=... inf=...
min=... max=... sum=...`` format as the adapter's DSV4_TP_DEBUG output so the
two logs can be compared directly. Debug-only: every readback synchronizes.
"""

from __future__ import annotations

import os

import torch

from sglang.srt.environ import envs

_PATH = "/tmp/real_dbg.log"


def dsv4_tpu_debug_enabled() -> bool:
    return envs.SGLANG_DSV4_TPU_DEBUG.get()


def dbg_tensor(name: str, t) -> None:
    if not isinstance(t, torch.Tensor):
        return
    try:
        if t.device.type in ("tpu", "privateuseone"):
            torch.tpu.synchronize()
        h = t.detach().float().cpu()
        line = (
            f"[tp dbg r{os.environ.get('RANK', '?')} p{os.getpid()}] "
            f"{name}: nan={int(torch.isnan(h).sum())} "
            f"inf={int(torch.isinf(h).sum())} min={h.min():.3e} "
            f"max={h.max():.3e} sum={h.double().sum().item():.9e}\n"
        )
        with open(_PATH, "a") as f:
            f.write(line)
    except Exception:
        pass
