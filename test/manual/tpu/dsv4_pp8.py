"""Pipeline-parallel inference for DeepSeek-V4-Flash-FP8 on the SG2260E boards.

One process per device, each owning a contiguous slice of the 43 decoder layers
plus (rank 0) the embedding and (last rank) the final norm / HC-head / lm-head.
Activations are handed to the next stage with a sequential `dist.broadcast`, so
only one hop is in flight at a time; the token for the next decode step is
broadcast back from the last stage.

Launch:
    torchrun --nproc_per_node 8 --nnodes 1 dsv4_pp8.py --prompt "..." --max-new 16

Weights are read straight out of the FP8 checkpoint one layer at a time and
dequantized on the host, so a rank holds about one layer of host memory beyond
what it has on the board.
"""
import argparse
import os
import time

import torch
import torch.distributed as dist
import torch_tpu  # noqa

from dsv4_tpu import checkpoint, loader, patches, retain

patches.apply()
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
    """DynamicCache reporting a fixed length, for mask construction only.

    A stage owns layers that are not `layers[0]` of a shared cache, so the real
    cache cannot report the sequence length the mask needs.
    """

    def __init__(self, seq_len):
        super().__init__(config=cfg)
        self._len = seq_len

    def get_seq_length(self, layer_idx=0):
        return self._len

    def get_mask_sizes(self, query_length, layer_idx):
        return self._len + query_length, 0


def stage_bounds(rank, world):
    base, rem = divmod(cfg.num_hidden_layers, world)
    start = rank * base + min(rank, rem)
    return start, start + base + (1 if rank < rem else 0)


def build_stage(rank, world):
    ck = checkpoint.Checkpoint(CKPT)
    start, end = stage_bounds(rank, world)
    stage = {"start": start, "end": end}
    tic = time.perf_counter()
    if rank == 0:
        stage["embed"] = torch.nn.Embedding(cfg.vocab_size, cfg.hidden_size).eval().bfloat16()
        ck.assign(stage["embed"], "weight", "embed.weight")
        loader.upload(stage["embed"], DEV)
    layers = []
    for idx in range(start, end):
        layer = hf.DeepseekV4DecoderLayer(cfg, idx).eval().bfloat16()
        checkpoint.load_layer(ck, layer, idx)
        loader.upload(layer, DEV)
        layers.append(layer)
        print(f"[rank {rank}] layer {idx} on board", flush=True)
    stage["layers"] = layers
    rotary = hf.DeepseekV4RotaryEmbedding(cfg).eval()
    loader.upload(rotary, DEV)
    stage["rotary"] = rotary
    if rank == world - 1:
        norm = hf.DeepseekV4RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).eval().bfloat16()
        ck.assign(norm, "weight", "norm.weight")
        hc_head = hf.DeepseekV4HyperHead(cfg)
        ck.assign(hc_head, "hc_fn", "hc_head_fn")
        ck.assign(hc_head, "hc_base", "hc_head_base")
        ck.assign(hc_head, "hc_scale", "hc_head_scale")
        head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False).eval().bfloat16()
        ck.assign(head, "weight", "head.weight")
        for m in (norm, hc_head, head):
            loader.upload(m, DEV)
        stage.update(norm=norm, hc_head=hc_head, head=head)
    print(f"[rank {rank}] layers {start}..{end - 1} ready in {time.perf_counter() - tic:.0f}s",
          flush=True)
    return stage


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


def forward_stage(stage, hs, ids, pos, mask, cache):
    pe = position_embeddings(stage["rotary"], hs, pos)
    mask_dev = patches._stage(mask, hs.device)
    for layer in stage["layers"]:
        hs = layer(hs, input_ids=ids, position_embeddings=pe, position_ids=pos,
                   attention_mask=mask_dev, past_key_values=cache)
    return hs


def logits_from_last_stage(stage, hs):
    flat = stage["hc_head"](hs)
    return stage["head"](stage["norm"](flat))


def run_step(stage, ids, past, cache, pipe_buf_shape=None):
    """One forward through every stage; returns the last stage's hidden states."""
    seq = ids.shape[1]
    pos, mask = make_mask(seq, past)
    if RANK == 0:
        hs = stage["embed"](patches._stage(ids, DEV))
        hs = hs.unsqueeze(2).expand(-1, -1, cfg.hc_mult, -1).contiguous()
    else:
        hs = torch.zeros(pipe_buf_shape, dtype=torch.bfloat16, device=DEV)
    ids_dev = patches._stage(ids, DEV)
    for s in range(WORLD):
        if s > 0:
            dist.broadcast(hs, src=s - 1)
        if RANK == s:
            hs = forward_stage(stage, hs, ids_dev, pos, mask, cache)
    return hs


def broadcast_token(tok):
    host = tok.to(torch.float32) if tok is not None else torch.zeros(1, 1)
    buf = patches._stage(host, DEV)
    dist.broadcast(buf, src=WORLD - 1)
    return buf.long().cpu()


def generate(stage, prompt_ids, max_new, verbose=True):
    cache = DynamicCache(config=cfg)
    buf_shape = (1, prompt_ids.shape[1], cfg.hc_mult, cfg.hidden_size)
    with retain.Guard():
        hs = run_step(stage, prompt_ids, 0, cache, buf_shape)
    if RANK == WORLD - 1:
        logits = logits_from_last_stage(stage, hs)
        torch.tpu.synchronize()
        tok = logits[:, -1].argmax(-1, keepdim=True).cpu()
    else:
        tok = None
    past = prompt_ids.shape[1]
    if WORLD > 1:
        tok = broadcast_token(tok)
    out = [int(tok)]
    decode_shape = (1, 1, cfg.hc_mult, cfg.hidden_size)
    for _ in range(max_new - 1):
        ids = tok
        with retain.Guard():
            hs = run_step(stage, ids, past, cache, decode_shape)
        if RANK == WORLD - 1:
            logits = logits_from_last_stage(stage, hs)
            torch.tpu.synchronize()
            tok = logits[:, -1].argmax(-1, keepdim=True).cpu()
        else:
            tok = None
        past += 1
        if WORLD > 1:
            tok = broadcast_token(tok)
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
    stage = build_stage(RANK, WORLD)
    patches.release()

    from tokenizers import Tokenizer
    tokr = Tokenizer.from_file(TOKENIZER)
    ids = torch.tensor([tokr.encode(args.prompt, add_special_tokens=True).ids])
    print(f"[rank {RANK}] prompt ids {ids.tolist()}", flush=True)

    tic = time.perf_counter()
    out = generate(stage, ids, args.max_new)
    dt = time.perf_counter() - tic
    if RANK == WORLD - 1:
        text = tokr.decode(out)
        print(f"[rank {RANK}] {dt:.1f}s  {args.max_new - 1} decode tokens, "
              f"{(args.max_new - 1) / dt:.2f} tok/s", flush=True)
        print(f"[rank {RANK}] TEXT: {args.prompt}{text}", flush=True)
    if WORLD > 1:
        dist.barrier()


if __name__ == "__main__":
    main()
