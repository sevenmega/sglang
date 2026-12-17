"""TP=8 prefill profile: the fused prefill attention op vs the classic chain.

Same harness as `tp8_step_profile.py` but it times one full prefill of a real
prompt on all 43 layers, once per mode. `DSV4_SGL_MQA_PREFILL=0` restores
`_classic_attention`.

    USE_PPL=1 LOCAL_WORLD_SIZE=8 torchrun --nproc_per_node 8 --nnodes 1 \
        unittest/tp8_prefill_profile.py [reps]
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

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3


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
    prompt = os.environ.get("DSV4_PROMPT",
                            "The capital of France is the city of Paris, which "
                            "has been the country's political center since the "
                            "Middle Ages and is known for the Louvre, the "
                            "Eiffel Tower, and its boulevards along the Seine.")
    ids = tokr.encode(prompt, add_special_tokens=True).ids
    n = len(ids)

    for mode in ("0", "1"):
        os.environ["DSV4_SGL_MQA_PREFILL"] = mode
        times = []
        for rep in range(REPS):
            cache = DynamicCache(config=H.cfg)
            with retain.Guard():
                t0 = _t()
                hs = model["embed"](patches._stage(torch.tensor([ids]), H.DEV))
                hs = hs.unsqueeze(2).expand(-1, -1, H.cfg.hc_mult, -1).contiguous()
                tok = patches._stage(torch.tensor([ids]), H.DEV)
                pos, mask = H.make_mask(n, 0)
                hs = H.forward(model, hs, tok, pos, mask, cache)
                torch.tpu.synchronize()
                times.append(_t() - t0)
        if H.RANK == 0:
            print(f"MQA_PREFILL={mode} n={n}: "
                  + "  ".join(f"{t*1000:.1f} ms" for t in times), flush=True)
    if H.RANK == 0:
        print("done", flush=True)


if __name__ == "__main__":
    main()
