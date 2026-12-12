"""Reproduce the GDMA_MAX_W assert: a linear whose output width exceeds 65535.

    python gdma_wide_probe.py [--ppl 1]

src_W=75968 in the one_batch failure equals vocab/2 at TP=2, i.e. the sharded
lm_head width. The firmware asserts sv_W <= GDMA_MAX_W (65535) inside the
strided-copy path, so any op that materializes a row wider than that aborts.
"""
import argparse
import os

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--ppl", default="0")
ap.add_argument("--n", type=int, default=75968)
args = ap.parse_args()
os.environ["USE_PPL"] = args.ppl

import torch_tpu  # noqa: E402

dev = "tpu:0"
tok = torch.zeros(1, 1, 1024, dtype=torch.bfloat16, device=dev)
w = torch.zeros(args.n, 1024, dtype=torch.bfloat16, device=dev)
print(f"N={args.n} usep_ppl={args.ppl}", flush=True)

for name, fn in [
    ("linear", lambda: F.linear(tok, w)),
    ("matmul_nt", lambda: tok.matmul(w.t())),
    ("wt_materialized", lambda: w.t().contiguous()),
    ("slice_last_dim", lambda: torch.zeros(8, 2 * args.n, dtype=torch.bfloat16, device=dev)[:, : args.n].contiguous()),
]:
    try:
        out = fn()
        torch.tpu.synchronize()
        print(f"{name}: ok {tuple(out.shape)}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"{name}: {type(exc).__name__}: {exc}", flush=True)
