"""Which sub-layer of a sharded real layer drifts: attn, MoE, or the HC mix.

    torchrun --nproc_per_node 8 --nnodes 1 dsv4_tp8_layer_diag.py [layer_idx]

`dsv4_tp8_layer.py` compares only the layer output (layer 2: cos 0.89). This
one re-runs the decoder body by hand so the attention output and the MoE output
can be compared separately against the unsharded CPU reference, plus a
per-position breakdown of the final output to show whether the drift is a
whole-tensor effect or a subset of tokens.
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


def stages(layer, hs, pos, mask, device, split=False):
    """The patched decoder body, with the attention and MoE outputs kept."""
    split_out = None
    emb = hf.DeepseekV4RotaryEmbedding(cfg).eval()
    stage = (lambda t: t) if device == "cpu" else (lambda t: patches._stage(t, device))
    pe = {k: (stage(c), stage(s)) for k, (c, s) in
          {k: emb(stage(hs), position_ids=stage(pos), layer_type=k) for k in ("main", "compress")}.items()}
    kw = dict(position_embeddings=pe, position_ids=stage(pos),
              attention_mask=stage(mask), past_key_values=DynamicCache(config=cfg),
              input_ids=stage(IDS))
    with torch.no_grad(), retain.Guard():
        post, comb, collapsed = layer.attn_hc(stage(hs))
        attn = layer.self_attn(layer.input_layernorm(collapsed), **kw)[0]
        hs1 = post.to(hs.dtype).unsqueeze(-1) * attn.unsqueeze(-2) + patches._mix_streams(comb, stage(hs))
        post, comb, collapsed = layer.ffn_hc(hs1)
        b = layer.post_attention_layernorm(collapsed)
        mlp = layer.mlp(b, input_ids=stage(IDS))
        if split:
            split_out = moe_split(layer, b, stage(IDS), device)
        out = post.to(hs.dtype).unsqueeze(-1) * mlp.unsqueeze(-2) + patches._mix_streams(comb, hs1)
    if device != "cpu":
        torch.tpu.synchronize()
    return attn.float().cpu(), mlp.float().cpu(), out.float().cpu(), split_out


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0).item()


def report(name, got, want):
    if RANK != 0:
        return
    print(f"{name:6s} cos={cos(got, want):.6f} maxdiff={(got - want).abs().max():.4g} "
          f"rms_got={got.pow(2).mean().sqrt():.4g} rms_want={want.pow(2).mean().sqrt():.4g}",
          flush=True)


def moe_split(layer, x, ids, device):
    """Routing table, routed experts and shared expert, kept apart."""
    mlp = layer.mlp
    flat = x.reshape(-1, x.shape[-1])
    if mlp.is_hash:
        _, weights, indices = mlp.gate(flat, ids)
    else:
        _, weights, indices = mlp.gate(flat)
    routed = mlp.experts(flat, indices, weights)
    sh = mlp.shared_experts
    gate = sh.gate_proj(flat).clamp(max=sh.limit)
    up = sh.up_proj(flat).clamp(min=-sh.limit, max=sh.limit)
    shared = sh.down_proj(sh.act_fn(gate) * up)
    if device != "cpu":
        torch.tpu.synchronize()
        n_exp = layer.mlp.experts.gate_up_proj.shape[0]
        per = cfg.n_routed_experts // WORLD
        lo, hi = RANK * per, (RANK + 1) * per
        idx_host = indices.cpu()
        mine = int(((idx_host >= lo) & (idx_host < hi)).sum())
        r_loc = float(routed.float().cpu().pow(2).mean().sqrt())
        # routed and shared are per-rank partials here; the TP block adds them
        # into one all_reduce, so reduce them separately to compare each half.
        dist.all_reduce(routed, op=dist.ReduceOp.SUM)
        torch.tpu.synchronize()
        dist.all_reduce(shared, op=dist.ReduceOp.SUM)
        torch.tpu.synchronize()
        r_red = float(routed.float().cpu().pow(2).mean().sqrt())
        print(f"[rank {RANK}] experts {n_exp} assigned {mine}/{idx_host.numel()} "
              f"routed rms local {r_loc:.5f} reduced {r_red:.5f}", flush=True)
    return (indices.long().cpu(), weights.float().cpu(),
            routed.float().cpu(), shared.float().cpu())


def main():
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    torch.tpu.set_device(RANK)
    dist.init_process_group(backend="sccl", rank=RANK, world_size=WORLD,
                            pg_options=torch_tpu.ProcessGroupSCCLOptions())

    ck = checkpoint.Checkpoint(CKPT)
    layer = hf.DeepseekV4DecoderLayer(cfg, idx).eval().bfloat16()
    tp.load_layer(ck, layer, idx, cfg, RANK, WORLD)
    tp.shard_layer(layer, cfg, RANK, WORLD)
    loader.upload(layer, DEV)
    hs, pos, mask = make_inputs()
    tic = time.perf_counter()
    attn_d, mlp_d, out_d, split_d = stages(layer, hs, pos, mask, DEV, split=True)
    if RANK == 0:
        print(f"[dev] stages in {time.perf_counter() - tic:.1f}s", flush=True)

    hf.DeepseekV4Attention.forward = _HF_ATTN_FWD
    hf.DeepseekV4Experts.forward = _HF_EXPERTS_FWD
    hf.DeepseekV4SparseMoeBlock.forward = _HF_MOE_FWD
    if RANK == 0 and os.environ.get("DSV4_DIAG_SKIP_CPU") != "1":
        ref_ck = checkpoint.Checkpoint(CKPT)
        ref = hf.DeepseekV4DecoderLayer(cfg, idx).eval().bfloat16()
        checkpoint.load_layer(ref_ck, ref, idx)
        attn_c, mlp_c, out_c, split_c = stages(ref, hs, pos, mask, "cpu", split=True)
        report("attn", attn_d, attn_c)
        report("mlp", mlp_d, mlp_c)
        report("layer", out_d, out_c)
        idx_d, w_d, routed_d, shared_d = split_d
        idx_c, w_c, routed_c, shared_c = split_c
        print(f"router indices equal: {bool((idx_d == idx_c).all())} "
              f"(differing rows {int((idx_d != idx_c).any(-1).sum())}/{idx_d.shape[0]})", flush=True)
        print(f"router weights maxdiff: {(w_d - w_c).abs().max():.4g}", flush=True)
        report("routed", routed_d, routed_c)
        report("shared", shared_d, shared_c)
        # [1, SEQ, hc_mult, hidden] -> per position
        per_pos = (out_d - out_c).pow(2).mean(dim=(0, 2, 3)).sqrt()
        denom = out_c.pow(2).mean(dim=(0, 2, 3)).sqrt().clamp_min(1e-6)
        print("per-pos rel rms: " + " ".join(f"{v:.3f}" for v in (per_pos / denom).tolist()),
              flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
