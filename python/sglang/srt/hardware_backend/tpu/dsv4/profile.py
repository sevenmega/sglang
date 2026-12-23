"""Device-synced per-section timing for the DSV4 TPU decoder path.

Enabled with ``SGLANG_DSV4_TPU_PROFILE=1``; each ``mark`` drains the stream so
the numbers are device time, and ``dump`` prints the accumulated breakdown.
"""

from __future__ import annotations

import time

import torch

from sglang.srt.environ import envs

_ACC: dict = {}


def enabled() -> bool:
    return envs.SGLANG_DSV4_TPU_PROFILE.get()


def start() -> float:
    return time.perf_counter() if enabled() else 0.0


def mark(name: str, t0: float) -> float:
    if not t0:
        return t0
    torch.tpu.synchronize()
    t1 = time.perf_counter()
    _ACC[name] = _ACC.get(name, 0.0) + (t1 - t0)
    return t1


def dump(prefix: str) -> None:
    if not enabled() or not _ACC:
        return
    parts = " ".join(
        f"{k}={v * 1000:.1f}ms"
        for k, v in sorted(_ACC.items(), key=lambda kv: -kv[1])
    )
    print(f"{prefix} {parts}", flush=True)
    _ACC.clear()
