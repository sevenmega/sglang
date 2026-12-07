"""Single-process reproduction of PP stage 7 (layers 38..42) on random input.

Runs exactly `dsv4_pp8.build_stage`/`forward_stage` for the last stage without
`dist`, so a stage-local failure can be debugged without an 8-rank run.
"""
import os

os.environ["RANK"] = "7"
os.environ["WORLD_SIZE"] = "8"
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29641")

import torch
import torch.distributed as dist
import torch_tpu  # noqa

import dsv4_pp8 as pp

torch.tpu.set_device(7)
# Exercise the SCCL broadcast path the PP runner uses, in a one-rank group:
# the PP failure only appears in the distributed run, not in a plain forward.
dist.init_process_group(backend="sccl", rank=0, world_size=1,
                        pg_options=torch_tpu.ProcessGroupSCCLOptions())
stage = pp.build_stage(pp.WORLD - 1, pp.WORLD)
pp.patches.release()

seq = 5
torch.manual_seed(0)
hs = (torch.randn(1, seq, pp.cfg.hc_mult, pp.cfg.hidden_size) * 0.1).bfloat16()
hs = pp.patches._stage(hs, pp.DEV)
ids = pp.patches._stage(torch.arange(seq).unsqueeze(0), pp.DEV)
pos, mask = pp.make_mask(seq, 0)
cache = pp.DynamicCache(config=pp.cfg)

# PP receives the activations through repeated broadcasts into the same buffer
# before the stage runs; mimic that so the device sees the same op sequence.
for _ in range(7):
    dist.broadcast(hs, src=0)
torch.tpu.synchronize()
_h = hs.float().cpu()
print("hs after bcast", f"{_h.min():.3e}", f"{_h.max():.3e}",
      "nan", bool(torch.isnan(_h).any()), flush=True)

from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf

_r = hf.DeepseekV4TopKRouter.forward
_e = hf.DeepseekV4Experts.forward


def _r_dbg(self, hidden_states, input_ids=None):
    out = _r(self, hidden_states, input_ids)
    torch.tpu.synchronize()
    idx = out[2].detach().cpu()
    lg = out[0].detach().float().cpu()
    w = out[1].detach().float().cpu()
    print("router idx", idx.flatten()[:8].tolist(), "range",
          int(idx.min()), int(idx.max()),
          "| logits", f"{lg.min():.3e}", f"{lg.max():.3e}",
          "nan", bool(torch.isnan(lg).any()), "| w", f"{w.min():.3e}", f"{w.max():.3e}",
          flush=True)
    return out


def _e_dbg(self, hidden_states, top_k_index, top_k_weights):
    torch.tpu.synchronize()
    idx = top_k_index.detach().cpu()
    print("experts idx", idx.flatten()[:8].tolist(), "range",
          int(idx.min()), int(idx.max()), tuple(idx.shape), flush=True)
    return _e(self, hidden_states, top_k_index, top_k_weights)


hf.DeepseekV4TopKRouter.forward = _r_dbg
hf.DeepseekV4Experts.forward = _e_dbg

with pp.retain.Guard():
    out = pp.forward_stage(stage, hs, ids, pos, mask, cache)
torch.tpu.synchronize()
print("stage forward ok", tuple(out.shape), "nan", bool(torch.isnan(out).any().item()))
