"""Where a TP=8 decode step goes, measured inside the real model.

The single-process layer benches measure one layer in isolation; this times the
whole step the harness actually runs (batch 1, all 43 layers, SCCL), with a sync
at each boundary. Syncs add ~60 us per boundary here, which is nothing against a
step over a second, and they are the only way to attribute the wait to a phase.

    USE_PPL=1 LOCAL_WORLD_SIZE=8 torchrun --nproc_per_node 8 --nnodes 1 \
        unittest/tp8_step_profile.py [steps]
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


def _t():
    torch.tpu.synchronize()
    return time.perf_counter()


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
    types = list(H.cfg.layer_types)

    # Prefill exactly as the harness does, then profile decode steps.
    with retain.Guard():
        hs = model["embed"](patches._stage(torch.tensor([ids]), H.DEV))
        hs = hs.unsqueeze(2).expand(-1, -1, H.cfg.hc_mult, -1).contiguous()
        tok = patches._stage(torch.tensor([ids]), H.DEV)
        pos, mask = H.make_mask(len(ids), 0)
        hs = H.forward(model, hs, tok, pos, mask, cache)
        lg = H.logits(model, hs)
        torch.tpu.synchronize()
        nxt = lg[:, -1].argmax(-1, keepdim=True).cpu()

    past = len(ids)
    for step in range(STEPS):
        # Second half runs the fused router op, the first the per-op torch
        # router, so the step delta is the op's end-to-end value.
        os.environ["DSV4_SGL_ROUTER_OP"] = "1" if step >= STEPS // 2 else "0"
        patches.SECT.clear()
        t_step = _t()
        with retain.Guard():
            t0 = _t()
            hs = model["embed"](patches._stage(nxt, H.DEV))
            hs = hs.unsqueeze(2).expand(-1, -1, H.cfg.hc_mult, -1).contiguous()
            ids_dev = patches._stage(nxt, H.DEV)
            t_embed = _t()

            pos, mask = H.make_mask(1, past)
            mask_dev = patches._stage(mask, H.DEV)
            t_mask = _t()

            pe = H.position_embeddings(model["rotary"], hs, pos)
            t_pe = _t()

            per_layer = []
            for i, layer in enumerate(model["layers"]):
                a = _t()
                hs = layer(hs, input_ids=ids_dev, position_embeddings=pe,
                           position_ids=pos, attention_mask=mask_dev,
                           past_key_values=cache)
                per_layer.append(_t() - a)
            t_layers = _t()

            lg = H.logits(model, hs)
            t_logits = _t()
            nxt = lg[:, -1].argmax(-1, keepdim=True).cpu()
            t_argmax = _t()
        past += 1
        if H.RANK == 0:
            by_type = {}
            for i, (ty, dt) in enumerate(zip(types, per_layer)):
                by_type[ty] = by_type.get(ty, 0.0) + dt
            top = sorted(range(len(per_layer)), key=lambda i: -per_layer[i])[:5]
            print(f"step {step}: total {t_step and (t_argmax - t_step) * 1e3:.0f}ms "
                  f"embed {(t_embed - t0) * 1e3:.1f} mask {(t_mask - t_embed) * 1e3:.1f} "
                  f"pe {(t_pe - t_mask) * 1e3:.1f} layers {(t_layers - t_pe) * 1e3:.0f} "
                  f"logits {(t_logits - t_layers) * 1e3:.1f} "
                  f"argmax+cpu {(t_argmax - t_logits) * 1e3:.1f}", flush=True)
            print("  by type: " + " ".join(
                f"{k.replace('_attention', '')} {v * 1e3:.0f}ms/{sum(1 for t in types if t == k)}"
                for k, v in sorted(by_type.items())), flush=True)
            print("  slowest: " + " ".join(
                f"L{i}({types[i].replace('_attention', '')}) {per_layer[i] * 1e3:.1f}"
                for i in top), flush=True)
            if patches.SECT:
                print("  sections ms/step: " + " ".join(
                    f"{k} {v * 1e3:.1f}" for k, v in sorted(patches.SECT.items())),
                    flush=True)
    # Drain policy: the harness holds every tensor for a whole step, the server
    # drains the guard every layer (`DSV4_SGL_FLUSH_LAYERS`). Same forward, so
    # any gap between the policies is allocator cost, not model work.
    for flush_every in (1, 0, 1, 0):
        t = _t()
        with retain.Guard() as g:
            hs = model["embed"](patches._stage(nxt, H.DEV))
            hs = hs.unsqueeze(2).expand(-1, -1, H.cfg.hc_mult, -1).contiguous()
            ids_dev = patches._stage(nxt, H.DEV)
            pos, mask = H.make_mask(1, past)
            mask_dev = patches._stage(mask, H.DEV)
            pe = H.position_embeddings(model["rotary"], hs, pos)
            for i, layer in enumerate(model["layers"]):
                hs = layer(hs, input_ids=ids_dev, position_embeddings=pe,
                           position_ids=pos, attention_mask=mask_dev,
                           past_key_values=cache)
                if flush_every and (i + 1) % flush_every == 0:
                    g.flush()
            lg = H.logits(model, hs)
            torch.tpu.synchronize()
            nxt = lg[:, -1].argmax(-1, keepdim=True).cpu()
        past += 1
        if H.RANK == 0:
            print(f"flush every {flush_every or 'step'}: {(_t() - t) * 1e3:.0f} ms",
                  flush=True)
    if H.WORLD > 1:
        import torch.distributed as dist
        dist.barrier()


if __name__ == "__main__":
    main()
