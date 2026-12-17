"""Device-side (event) attribution of a TP=8 batch-1 decode step.

`DSV4_SGL_SECT=1` times sections by syncing the stream at every mark: a sync
round trip costs ~0.4 ms, which swamps the small sections (and a step has
~850 marks). This records a `torch.tpu.Event` at each mark instead and reads
`elapsed_time` after one sync at the end of the step, so each section is the
device time between two marks with no per-mark host stall.

    USE_PPL=1 LOCAL_WORLD_SIZE=8 torchrun --nproc_per_node 8 --nnodes 1 \
        unittest/tp8_step_events.py [steps]
"""
import os
import sys
import time

import torch
import torch_tpu  # noqa

sys.path.insert(0, "/workspace/sglang/test/manual/tpu")
import dsv4_tp8 as H  # noqa: E402
from dsv4_tpu import patches, retain  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3


class EventMarks:
    """`patches._mark` replacement: records an event per mark, never syncs."""

    def __init__(self):
        self.pairs = []
        self.last = None

    def __call__(self, name, t0):
        e = torch.tpu.Event(enable_timing=True)
        e.record()
        start = t0 if isinstance(t0, torch.tpu.Event) else self.last
        if start is not None:
            self.pairs.append((name, start, e))
        self.last = e
        return e

    def totals(self):
        out = {}
        for name, s, e in self.pairs:
            out[name] = out.get(name, 0.0) + s.elapsed_time(e)
        return out


def main():
    torch.tpu.set_device(H.RANK if H.WORLD > 1 else 0)
    if H.WORLD > 1:
        import torch.distributed as dist
        dist.init_process_group(backend="sccl", rank=H.RANK, world_size=H.WORLD,
                                pg_options=torch_tpu.ProcessGroupSCCLOptions())
    model = H.build_model(H.RANK, H.WORLD)
    patches.release()

    from tokenizers import Tokenizer
    tokr = Tokenizer.from_file(H.TOKENIZER)
    ids = tokr.encode("The capital of France is", add_special_tokens=True).ids
    cache = DynamicCache(config=H.cfg)

    with retain.Guard():
        hs = model["embed"](patches._stage(torch.tensor([ids]), H.DEV))
        hs = hs.unsqueeze(2).expand(-1, -1, H.cfg.hc_mult, -1).contiguous()
        tok = patches._stage(torch.tensor([ids]), H.DEV)
        pos, mask = H.make_mask(len(ids), 0)
        hs = H.forward(model, hs, tok, pos, mask, cache)
        lg = H.logits(model, hs)
        torch.tpu.synchronize()
        nxt = lg[:, -1].argmax(-1, keepdim=True).cpu()

    marks = EventMarks()
    patches._mark = marks
    patches.SECT_ON = True
    past = len(ids)
    for step in range(STEPS):
        marks.pairs.clear()
        marks.last = None
        torch.tpu.synchronize()
        t_step = time.perf_counter()
        with retain.Guard():
            hs = model["embed"](patches._stage(nxt, H.DEV))
            hs = hs.unsqueeze(2).expand(-1, -1, H.cfg.hc_mult, -1).contiguous()
            ids_dev = patches._stage(nxt, H.DEV)
            pos, mask = H.make_mask(1, past)
            mask_dev = patches._stage(mask, H.DEV)
            pe = H.position_embeddings(model["rotary"], hs, pos)
            for layer in model["layers"]:
                hs = layer(hs, input_ids=ids_dev, position_embeddings=pe,
                           position_ids=pos, attention_mask=mask_dev,
                           past_key_values=cache)
            lg = H.logits(model, hs)
            torch.tpu.synchronize()
            nxt = lg[:, -1].argmax(-1, keepdim=True).cpu()
        wall = (time.perf_counter() - t_step) * 1e3
        past += 1
        if H.RANK == 0:
            tot = marks.totals()
            print(f"step {step}: wall {wall:.0f} ms  event span "
                  f"{sum(tot.values()):.0f} ms", flush=True)
            print("  sections ms/step: " + " ".join(
                f"{k} {v:.1f}" for k, v in sorted(tot.items())), flush=True)
    if H.WORLD > 1:
        import torch.distributed as dist
        dist.barrier()


if __name__ == "__main__":
    main()
