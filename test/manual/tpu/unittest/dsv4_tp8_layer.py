"""One real checkpoint layer sharded TP=8 vs the full CPU reference.

    torchrun --nproc_per_node 8 --nnodes 1 dsv4_tp8_layer.py [layer_idx]

Every rank builds its slice of the layer through `tp.load_layer` /
`tp.shard_layer`, runs one forward on identical random input, and rank 0 also
builds the full unsharded layer on the CPU. Prints cos/maxdiff against the CPU
golden and a cross-rank checksum so a split routing table or a missed
all_reduce shows up immediately. Layer 0 = hash-MoE + sliding, 2 = hash-MoE +
CSA, 3 = top-k MoE + HCA.
"""
import os
import sys
import time

import torch
import torch.distributed as dist
import torch_tpu  # noqa

from dsv4_tpu import checkpoint, loader, patches, retain, tp

patches.apply()
from transformers import DeepseekV4Config
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_sliding_window_causal_mask
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf

# The CPU reference must run the unsharded (PP-validated) forwards, not the
# TP ones, so keep them before `tp.apply()` swaps them in.
_HF_ATTN_FWD = hf.DeepseekV4Attention.forward
_HF_EXPERTS_FWD = hf.DeepseekV4Experts.forward
_HF_MOE_FWD = hf.DeepseekV4SparseMoeBlock.forward
tp.apply()

CKPT = "/data/models/DeepSeek-V4-Flash-FP8"
cfg = DeepseekV4Config.from_pretrained(CKPT)
cfg._attn_implementation_internal = "eager"

RANK = int(os.environ["RANK"])
WORLD = int(os.environ["WORLD_SIZE"])
DEV = f"tpu:{RANK}"
SEQ = 16
IDS = torch.arange(1, SEQ + 1).reshape(1, SEQ)


def make_inputs():
    torch.manual_seed(0)
    hs = (torch.randn(1, SEQ, cfg.hc_mult, cfg.hidden_size) * 0.1).bfloat16()
    pos = torch.arange(SEQ).unsqueeze(0)
    mask = create_sliding_window_causal_mask(
        config=cfg, inputs_embeds=torch.zeros(1, SEQ, cfg.hidden_size), attention_mask=None,
        past_key_values=DynamicCache(config=cfg), position_ids=pos,
    )
    return hs, pos, mask


def run(layer, hs, pos, mask, device):
    emb = hf.DeepseekV4RotaryEmbedding(cfg).eval()
    stage = (lambda t: t) if device == "cpu" else (lambda t: patches._stage(t, device))
    pe = {k: (stage(c), stage(s)) for k, (c, s) in
          {k: emb(stage(hs), position_ids=stage(pos), layer_type=k) for k in ("main", "compress")}.items()}
    with torch.no_grad(), retain.Guard():
        out = layer(stage(hs), input_ids=stage(IDS), attention_mask=stage(mask),
                    position_embeddings=pe, position_ids=stage(pos),
                    past_key_values=DynamicCache(config=cfg))
    if device != "cpu":
        torch.tpu.synchronize()
    return out.float().cpu()


def main():
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    torch.tpu.set_device(RANK)
    dist.init_process_group(backend="sccl", rank=RANK, world_size=WORLD,
                            pg_options=torch_tpu.ProcessGroupSCCLOptions())

    ck = checkpoint.Checkpoint(CKPT)
    tic = time.perf_counter()
    layer = hf.DeepseekV4DecoderLayer(cfg, idx).eval().bfloat16()
    tp.load_layer(ck, layer, idx, cfg, RANK, WORLD)
    tp.shard_layer(layer, cfg, RANK, WORLD)
    loader.upload(layer, DEV)
    print(f"[rank {RANK}] sharded layer {idx} ready in {time.perf_counter() - tic:.0f}s",
          flush=True)
    hs, pos, mask = make_inputs()
    out = run(layer, hs, pos, mask, DEV)
    checksum = float(out.double().sum())

    # SCCL collectives want device tensors; compare the checksum with a
    # MIN/MAX all_reduce instead of an all_gather.
    lo = torch.tensor([checksum], dtype=torch.float32).to(DEV)
    hi = lo.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    torch.tpu.synchronize()
    lo, hi = float(lo.cpu()), float(hi.cpu())
    print(f"[rank {RANK}] checksum {checksum:.4f}", flush=True)
    if RANK == 0:
        # Each rank sums different experts locally, so the bf16 all_reduce makes
        # the replicas agree only to rounding; 1e-2 relative is the same bar the
        # PP comparisons used.
        same = abs(hi - lo) <= 1e-2 * max(1.0, abs(hi))
        print(f"cross-rank checksums consistent: {same} (min {lo} max {hi})", flush=True)

        hf.DeepseekV4Attention.forward = _HF_ATTN_FWD
        hf.DeepseekV4Experts.forward = _HF_EXPERTS_FWD
        hf.DeepseekV4SparseMoeBlock.forward = _HF_MOE_FWD

        tic = time.perf_counter()
        ref_ck = checkpoint.Checkpoint(CKPT)
        ref = hf.DeepseekV4DecoderLayer(cfg, idx).eval().bfloat16()
        checkpoint.load_layer(ref_ck, ref, idx)
        print(f"[cpu] full layer loaded in {time.perf_counter() - tic:.0f}s", flush=True)
        tic = time.perf_counter()
        want = run(ref, hs, pos, mask, "cpu")
        print(f"[cpu] forward {time.perf_counter() - tic:.1f}s", flush=True)
        cos = torch.nn.functional.cosine_similarity(
            out.flatten().double(), want.flatten().double(), dim=0)
        maxd = (out - want).abs().max()
        print(f"layer {idx}: cos={cos.item():.6f} maxdiff={maxd.item():.4g}", flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
