"""One device round trip: is the TPU stack usable at all?

    python3 test/manual/tpu/basic/health_check.py [--device 0]

Run this first after a board reset, or whenever a run produced no output at
all.  A process killed in the middle of a device call leaves the driver locked;
every later device operation then blocks forever, while imports still succeed.
This script prints ``start`` before touching the device, so a hang after that
line is the wedge and needs a hardware reset, not a retry.
"""

import argparse
import sys

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--device", type=int, default=0)
ap.add_argument("--size", type=int, default=8)
args = ap.parse_args()

import torch_tpu  # noqa: E402  (must follow argparse for a clean usage error)

print(f"start device=tpu:{args.device} size={args.size}", flush=True)
a = torch.ones(args.size, args.size, dtype=torch.bfloat16, device=f"tpu:{args.device}")
torch.tpu.synchronize()
total = float(a.sum())

print(f"sum={total}", flush=True)
if total != args.size * args.size:
    print(f"FAIL expected {args.size * args.size}", flush=True)
    sys.exit(1)
print("OK", flush=True)
