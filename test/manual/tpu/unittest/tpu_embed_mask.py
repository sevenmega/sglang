"""`get_masked_input_and_mask` on device, TP=2 shard layout for Qwen3-0.6B.

    python tpu_f_linear_embed_mask.py

The embedding path is the only TP>1 code that runs integer arithmetic over
ranks (map out-of-shard ids to 0, gather, zero the masked rows). A mismatch
here looks like a subtly wrong embedding rather than a crash.
"""
import sys

import torch
import torch_tpu  # noqa

torch._dynamo.config.disable = True

sys.path.insert(0, "/workspace/sglang/python")
from sglang.srt.layers.vocab_parallel_embedding import get_masked_input_and_mask

VOCAB = 151936
SHARD = VOCAB // 2
IDS = torch.tensor([271, 0, 9707, 12095, 13, 576, 5023, 374, 151900], dtype=torch.int64)

for rank in range(2):
    torch.tpu.set_device(rank)
    dev = torch.device(f"tpu:{rank}")
    start, end = rank * SHARD, (rank + 1) * SHARD
    cpu_m, cpu_mask = get_masked_input_and_mask(IDS, start, end, 0, 0, 0)
    d_ids = IDS.to(dev)
    dev_m, dev_mask = get_masked_input_and_mask(d_ids, start, end, 0, 0, 0)
    torch.tpu.synchronize()
    dm = dev_m.cpu()
    dk = dev_mask.cpu()
    ok_m = bool((dm == cpu_m).all())
    ok_k = bool((dk == cpu_mask).all())
    print(
        f"rank{rank} shard=[{start},{end}) masked_ok={ok_m} mask_ok={ok_k}\n"
        f"  ids   ={IDS.tolist()}\n"
        f"  cpu_m ={cpu_m.tolist()}\n"
        f"  dev_m ={dm.tolist()}\n"
        f"  cpu_k ={cpu_mask.int().tolist()}\n"
        f"  dev_k ={dk.int().tolist()}",
        flush=True,
    )
