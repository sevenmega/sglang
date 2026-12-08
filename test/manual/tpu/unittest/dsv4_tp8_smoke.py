"""Tiny-model TP=8 smoke test: sharded layer vs unsharded CPU layer.

    torchrun --nproc_per_node 8 --nnodes 1 dsv4_tp8_smoke.py [layer_idx]

Builds a small random DeepSeek-V4 decoder layer (no checkpoint I/O, seconds),
keeps an unsharded copy for the CPU reference on rank 0, shards a second copy
through `tp.shard_layer`, and compares one forward. Isolates the TP sharding /
all-reduce mechanics from the checkpoint loader.
"""
import copy
import os
import sys

import torch
import torch.distributed as dist
import torch_tpu  # noqa

from dsv4_tpu import loader, patches, retain, tp

patches.apply()
from transformers import DeepseekV4Config
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_sliding_window_causal_mask
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf

_HF_ATTN_FWD = hf.DeepseekV4Attention.forward
_HF_EXPERTS_FWD = hf.DeepseekV4Experts.forward
_HF_MOE_FWD = hf.DeepseekV4SparseMoeBlock.forward
tp.apply()

SEQ = 8
RANK = int(os.environ["RANK"])
WORLD = int(os.environ["WORLD_SIZE"])
DEV = f"tpu:{RANK}"


def cfg():
    return DeepseekV4Config(
        num_hidden_layers=2,
        hidden_size=128,
        moe_intermediate_size=128,
        intermediate_size=128,
        num_attention_heads=16,
        head_dim=64,
        q_lora_rank=64,
        n_routed_experts=16,
        num_experts_per_tok=2,
        o_groups=8,
        o_lora_rank=32,
        index_n_heads=4,
        index_head_dim=32,
        index_topk=8,
        hc_mult=2,
        hc_sinkhorn_iters=3,
        sliding_window=16,
        vocab_size=1024,
        attention_dropout=0.0,
        layer_types=["compressed_sparse_attention", "heavily_compressed_attention"],
        mlp_layer_types=["hash_moe", "moe"],
    )


def run(layer, c, hs, ids, pos, mask, device):
    emb = hf.DeepseekV4RotaryEmbedding(c).eval()
    stage = (lambda t: t) if device == "cpu" else (lambda t: t if t is None else patches._stage(t, device))
    pe = {k: (stage(c), stage(s)) for k, (c, s) in
          {k: emb(stage(hs), position_ids=stage(pos), layer_type=k) for k in ("main", "compress")}.items()}
    with torch.no_grad(), retain.Guard():
        out = layer(stage(hs), input_ids=stage(ids), attention_mask=stage(mask),
                    position_embeddings=pe, position_ids=stage(pos),
                    past_key_values=DynamicCache(config=c))
    if device != "cpu":
        torch.tpu.synchronize()
    return out.float().cpu()


def main():
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    c = cfg()
    torch.tpu.set_device(RANK)
    dist.init_process_group(backend="sccl", rank=RANK, world_size=WORLD,
                            pg_options=torch_tpu.ProcessGroupSCCLOptions())

    torch.manual_seed(0)
    ref = hf.DeepseekV4DecoderLayer(c, idx).eval().bfloat16()
    # A bare layer allocates with torch.empty and is normally filled from the
    # checkpoint; give every tensor small finite values instead of garbage.
    g = torch.Generator().manual_seed(0)
    for name, p in ref.named_parameters():
        if p.dtype.is_floating_point:
            p.data = (torch.randn(p.shape, generator=g) * 0.05).to(p.dtype)
    for name, b in ref.named_buffers():
        if b.dtype == torch.int64:
            b.copy_(torch.randint(0, c.n_routed_experts, b.shape, generator=g))
    mine = copy.deepcopy(ref)
    tp.shard_layer(mine, c, RANK, WORLD)
    loader.upload(mine, DEV)

    torch.manual_seed(1)
    hs = (torch.randn(1, SEQ, c.hc_mult, c.hidden_size) * 0.1).bfloat16()
    ids = torch.arange(1, SEQ + 1).reshape(1, SEQ)
    pos = torch.arange(SEQ).unsqueeze(0)
    mask = create_sliding_window_causal_mask(
        config=c, inputs_embeds=torch.zeros(1, SEQ, c.hidden_size), attention_mask=None,
        past_key_values=DynamicCache(config=c), position_ids=pos,
    )

    out = run(mine, c, hs, ids, pos, mask, DEV)
    checksum = float(out.double().sum())
    lo = torch.tensor([checksum], dtype=torch.float32).to(DEV)
    hi = lo.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    torch.tpu.synchronize()
    lo, hi = float(lo.cpu()), float(hi.cpu())
    print(f"[rank {RANK}] checksum {checksum:.4f}", flush=True)
    if RANK == 0:
        print(f"cross-rank consistent: {abs(hi - lo) <= 1e-2 * max(1.0, abs(hi))} "
              f"(min {lo} max {hi})", flush=True)
        hf.DeepseekV4Attention.forward = _HF_ATTN_FWD
        hf.DeepseekV4Experts.forward = _HF_EXPERTS_FWD
        hf.DeepseekV4SparseMoeBlock.forward = _HF_MOE_FWD
        want = run(ref, c, hs, ids, pos, mask, "cpu")
        cos = torch.nn.functional.cosine_similarity(
            out.flatten().double(), want.flatten().double(), dim=0)
        print(f"layer {idx}: cos={cos.item():.6f} maxdiff={(out - want).abs().max().item():.4g}",
              flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
