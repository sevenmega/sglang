"""Real-text gate for the decode toggles, three configs in one model load.

The 8-rank load takes ~20 minutes, so this keeps one model and runs three
independent greedy sequences (one DynamicCache each), toggling the decode
switches per sequence:

  A: DSV4_SGL_ROUTER_OP=0 DSV4_SGL_MIX_OP=0 DSV4_SGL_SHARED_OP=0  (baseline)
  B: DSV4_SGL_ROUTER_OP=0 DSV4_SGL_MIX_OP=0 DSV4_SGL_SHARED_OP=1  (shared op)
  C: defaults (router op, mix op, shared op on)

Prints the greedy token ids and decoded text of each; B must match A, and C
shows whether the router/mix defaults still collapse to token 0.

    USE_PPL=1 LOCAL_WORLD_SIZE=8 torchrun --nproc_per_node 8 --nnodes 1 \
        unittest/tp8_text_ab.py [max_new]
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

MAX_NEW = int(sys.argv[1]) if len(sys.argv) > 1 else 10
CONFIGS = [
    ("A base", {"DSV4_SGL_ROUTER_OP": "0", "DSV4_SGL_MIX_OP": "0", "DSV4_SGL_SHARED_OP": "0"}),
    ("B shared", {"DSV4_SGL_ROUTER_OP": "0", "DSV4_SGL_MIX_OP": "0", "DSV4_SGL_SHARED_OP": "1"}),
    ("R router", {"DSV4_SGL_ROUTER_OP": "1", "DSV4_SGL_MIX_OP": "0", "DSV4_SGL_SHARED_OP": "0"}),
    ("M mix", {"DSV4_SGL_ROUTER_OP": "0", "DSV4_SGL_MIX_OP": "1", "DSV4_SGL_SHARED_OP": "0"}),
    ("C all", {"DSV4_SGL_ROUTER_OP": "1", "DSV4_SGL_MIX_OP": "1", "DSV4_SGL_SHARED_OP": "1"}),
]


def _set(cfg):
    for k in ("DSV4_SGL_ROUTER_OP", "DSV4_SGL_MIX_OP", "DSV4_SGL_SHARED_OP"):
        os.environ.pop(k, None)
    os.environ.update(cfg)


def _prefill(model, ids):
    cache = DynamicCache(config=H.cfg)
    with retain.Guard():
        hs = model["embed"](patches._stage(ids, H.DEV))
        hs = hs.unsqueeze(2).expand(-1, -1, H.cfg.hc_mult, -1).contiguous()
        tok = patches._stage(ids, H.DEV)
        pos, mask = H.make_mask(ids.shape[1], 0)
        hs = H.forward(model, hs, tok, pos, mask, cache)
        lg = H.logits(model, hs)
        torch.tpu.synchronize()
        nxt = lg[:, -1].argmax(-1, keepdim=True).cpu()
    return cache, int(nxt), float(lg[:, -1].detach().cpu().float().abs().max())


def _step(model, cache, tok, past):
    with retain.Guard():
        hs = model["embed"](patches._stage(torch.tensor([[tok]]), H.DEV))
        hs = hs.unsqueeze(2).expand(-1, -1, H.cfg.hc_mult, -1).contiguous()
        ids_dev = patches._stage(torch.tensor([[tok]]), H.DEV)
        pos, mask = H.make_mask(1, past)
        hs = H.forward(model, hs, ids_dev, pos, mask, cache)
        lg = H.logits(model, hs)
        torch.tpu.synchronize()
        nxt = lg[:, -1].argmax(-1, keepdim=True).cpu()
    return int(nxt), float(lg[:, -1].detach().cpu().float().abs().max())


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
    prompt = torch.tensor([ids])

    results = {}
    for name, env in CONFIGS:
        _set(env)
        t0 = time.perf_counter()
        cache, tok, amax = _prefill(model, prompt)
        toks = [tok]
        amaxes = [amax]
        past = len(ids)
        for _ in range(MAX_NEW - 1):
            tok, amax = _step(model, cache, tok, past)
            toks.append(tok)
            amaxes.append(amax)
            past += 1
            if H.RANK == 0:
                print(f"[{name}] step {past} tok {tok} maxabs {amax:.1f}", flush=True)
        dt = time.perf_counter() - t0
        results[name] = toks
        if H.RANK == 0:
            print(f"[{name}] {dt:.1f}s tokens {toks} maxabs "
                  + " ".join(f"{a:.1f}" for a in amaxes), flush=True)
            print(f"[{name}] TEXT: {tokr.decode(toks)!r}", flush=True)

    if H.RANK == 0:
        a = results["A base"]
        b = results["B shared"]
        print(f"shared matches base: {a == b} ({sum(x == y for x, y in zip(a, b))}/{len(a)})",
              flush=True)
    if H.WORLD > 1:
        import torch.distributed as dist
        dist.barrier()


if __name__ == "__main__":
    main()
