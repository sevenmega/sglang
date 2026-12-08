"""Tensor-parallel inference for DeepSeek-V4-Flash-FP8 on the SG2260E boards.

One process per device, all 43 decoder layers resident on every rank with the
weights sharded (see `dsv4_tpu/tp.py`). Each sub-layer combines the per-rank
partials with a single `all_reduce`, so a step is 43 sequential layer bodies
with two all-reduces each, instead of a pipeline of eight stages.

Launch:
    torchrun --nproc_per_node 8 --nnodes 1 dsv4_tp8.py --prompt "..." --max-new 16

Weights are read straight out of the FP8 checkpoint and dequantized on the
host. Each rank dequantizes only its own slices; the routed experts dominate
the checkpoint, so the per-rank host work is about 1/8 of the full model.
"""
import argparse
import os
import time

import torch
import torch.distributed as dist
import torch_tpu  # noqa

from dsv4_tpu import checkpoint, loader, patches, retain, tp

patches.apply()
tp.apply()
from transformers import DeepseekV4Config
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_sliding_window_causal_mask
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf

CKPT = "/data/models/DeepSeek-V4-Flash-FP8"
TOKENIZER = "/data/models/DeepSeek-V3/tokenizer.json"

cfg = DeepseekV4Config.from_pretrained(CKPT)
cfg._attn_implementation_internal = "eager"

RANK = int(os.environ.get("RANK", 0))
WORLD = int(os.environ.get("WORLD_SIZE", 1))
DEV = f"tpu:{RANK}" if WORLD > 1 else "tpu:0"


class _LenCache(DynamicCache):
    """DynamicCache reporting a fixed length, for mask construction only."""

    def __init__(self, seq_len):
        super().__init__(config=cfg)
        self._len = seq_len

    def get_seq_length(self, layer_idx=0):
        return self._len

    def get_mask_sizes(self, query_length, layer_idx):
        return self._len + query_length, 0


def build_model(rank, world):
    ck = checkpoint.Checkpoint(CKPT)
    model = {}
    tic = time.perf_counter()

    embed = torch.nn.Embedding(cfg.vocab_size, cfg.hidden_size).eval().bfloat16()
    ck.assign(embed, "weight", "embed.weight")
    loader.upload(embed, DEV)
    model["embed"] = embed

    layers = []
    for idx in range(cfg.num_hidden_layers):
        layer = hf.DeepseekV4DecoderLayer(cfg, idx).eval().bfloat16()
        tp.load_layer(ck, layer, idx, cfg, rank, world)
        tp.shard_layer(layer, cfg, rank, world)
        loader.upload(layer, DEV)
        layers.append(layer)
        print(f"[rank {rank}] layer {idx} on board ({time.perf_counter() - tic:.0f}s)",
              flush=True)
    model["layers"] = layers

    rotary = hf.DeepseekV4RotaryEmbedding(cfg).eval()
    norm = hf.DeepseekV4RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).eval().bfloat16()
    ck.assign(norm, "weight", "norm.weight")
    hc_head = hf.DeepseekV4HyperHead(cfg)
    ck.assign(hc_head, "hc_fn", "hc_head_fn")
    ck.assign(hc_head, "hc_base", "hc_head_base")
    ck.assign(hc_head, "hc_scale", "hc_head_scale")
    head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False).eval().bfloat16()
    ck.assign(head, "weight", "head.weight")
    for m in (rotary, norm, hc_head, head):
        loader.upload(m, DEV)
    model.update(rotary=rotary, norm=norm, hc_head=hc_head, head=head)
    print(f"[rank {rank}] model ready in {time.perf_counter() - tic:.0f}s", flush=True)
    return model


def position_embeddings(rotary, x, pos):
    return {k: rotary(x, position_ids=pos, layer_type=k) for k in ("main", "compress")}


def make_mask(seq, past):
    pos = torch.arange(seq).unsqueeze(0) + past
    mask = create_sliding_window_causal_mask(
        config=cfg,
        inputs_embeds=torch.zeros(1, seq, cfg.hidden_size),
        attention_mask=None,
        past_key_values=_LenCache(past),
        position_ids=pos,
    )
    return pos, mask


def forward(model, hs, ids, pos, mask, cache):
    pe = position_embeddings(model["rotary"], hs, pos)
    mask_dev = patches._stage(mask, hs.device)
    for layer in model["layers"]:
        hs = layer(hs, input_ids=ids, position_embeddings=pe, position_ids=pos,
                   attention_mask=mask_dev, past_key_values=cache)
    return hs


def logits(model, hs):
    flat = model["hc_head"](hs)
    return model["head"](model["norm"](flat))


def _report_top(lg, tag):
    """Top-`DSV4_TOPK` next-token logits on rank 0, so a near-tie argmax can
    be told apart from a wrong distribution without a second reference run."""
    k = int(os.environ.get("DSV4_TOPK", "0"))
    if not k or RANK != 0:
        return
    from tokenizers import Tokenizer
    tokr = Tokenizer.from_file(TOKENIZER)
    row = lg[0, -1].float().cpu()
    vals, ids = row.topk(k)
    print(f"[rank 0] {tag} top{k}: " + "  ".join(
        f"{i}={v:.3f} {tokr.decode([i])!r}" for i, v in zip(ids.tolist(), vals.tolist())),
        flush=True)


def generate(model, prompt_ids, max_new, verbose=True):
    cache = DynamicCache(config=cfg)
    with retain.Guard():
        hs = model["embed"](patches._stage(prompt_ids, DEV))
        hs = hs.unsqueeze(2).expand(-1, -1, cfg.hc_mult, -1).contiguous()
        ids = patches._stage(prompt_ids, DEV)
        pos, mask = make_mask(prompt_ids.shape[1], 0)
        hs = forward(model, hs, ids, pos, mask, cache)
        lg = logits(model, hs)
        torch.tpu.synchronize()
        _report_top(lg, "prefill")
        tok = lg[:, -1].argmax(-1, keepdim=True).cpu()
    out = [int(tok)]
    past = prompt_ids.shape[1]
    for _ in range(max_new - 1):
        with retain.Guard():
            hs = model["embed"](patches._stage(tok, DEV))
            hs = hs.unsqueeze(2).expand(-1, -1, cfg.hc_mult, -1).contiguous()
            ids = patches._stage(tok, DEV)
            pos, mask = make_mask(1, past)
            hs = forward(model, hs, ids, pos, mask, cache)
            lg = logits(model, hs)
            torch.tpu.synchronize()
            tok = lg[:, -1].argmax(-1, keepdim=True).cpu()
        past += 1
        out.append(int(tok))
        if verbose:
            print(f"[rank {RANK}] token {past}: {out[-1]}", flush=True)
    return out


def main():
    global CKPT, cfg
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=CKPT)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-new", type=int, default=16)
    args = ap.parse_args()
    CKPT = args.model
    cfg = DeepseekV4Config.from_pretrained(CKPT)
    cfg._attn_implementation_internal = "eager"

    torch.tpu.set_device(RANK if WORLD > 1 else 0)
    if WORLD > 1:
        dist.init_process_group(backend="sccl", rank=RANK, world_size=WORLD,
                               pg_options=torch_tpu.ProcessGroupSCCLOptions())
    model = build_model(RANK, WORLD)
    patches.release()

    from tokenizers import Tokenizer
    tokr = Tokenizer.from_file(TOKENIZER)
    ids = torch.tensor([tokr.encode(args.prompt, add_special_tokens=True).ids])
    print(f"[rank {RANK}] prompt ids {ids.tolist()}", flush=True)

    tic = time.perf_counter()
    out = generate(model, ids, args.max_new)
    dt = time.perf_counter() - tic
    if RANK == 0:
        text = tokr.decode(out)
        print(f"[rank {RANK}] {dt:.1f}s  {args.max_new - 1} decode tokens, "
              f"{(args.max_new - 1) / dt:.2f} tok/s", flush=True)
        print(f"[rank {RANK}] TEXT: {args.prompt}{text}", flush=True)
    if WORLD > 1:
        dist.barrier()


if __name__ == "__main__":
    main()
