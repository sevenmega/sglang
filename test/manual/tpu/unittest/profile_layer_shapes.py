"""One decoder layer: shapes, MACs, bytes and achieved rates, both phases.

Times a CSA layer at prefill (T=64), single-request decode and batched decode
(8 requests), prints the analytic MAC/byte counts for each, measures the
board's practical ceilings (a large bf16 GEMM and a stream copy) so the
numbers can be expressed as utilization.

    USE_PPL=1 python3 unittest/profile_layer_shapes.py [layer]
"""

import sys
import time

import torch
import torch_tpu  # noqa: F401
from transformers.cache_utils import DynamicCache

sys.path.insert(0, "/workspace/sglang/test/manual/tpu")
import dsv4_tpu.patches as patches  # noqa: E402
import dsv4_tpu.tp as tp  # noqa: E402
from dsv4_tpu import checkpoint, loader  # noqa: E402
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf  # noqa: E402
from transformers.models.deepseek_v4.configuration_deepseek_v4 import (  # noqa: E402
    DeepseekV4Config,
)

CKPT = "/data/models/DeepSeek-V4-Flash-FP8"
DEV = "tpu:0"
WORLD = 8
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 2
M = 1_000_000


def _time(fn, iters=5):
    fn()
    torch.tpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.tpu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def ceilings(cfg):
    """Practical peaks: a big GEMM (native path) and a stream copy."""
    a = torch.randn(4096, 4096, dtype=torch.bfloat16).to(DEV)
    b = torch.randn(4096, 4096, dtype=torch.bfloat16).to(DEV)
    with patches._ppl_off():
        f = lambda: torch.mm(a, b)
        ms = _time(f, iters=10)
    macs = 4096 ** 3
    gemm = macs / (ms / 1000) / 1e9

    n = 128 * M // 2  # bytes: 128 MB of bf16
    src = torch.empty(n, dtype=torch.bfloat16).to(DEV)
    dst = torch.empty(n, dtype=torch.bfloat16).to(DEV)
    ms_copy = _time(lambda: dst.copy_(src), iters=10)
    stream = (2 * n * 2) / (ms_copy / 1000) / 1e9  # read + write
    print(f"ceilings: gemm 4096^3 {ms:.2f} ms -> {gemm:.1f} GMAC/s "
          f"({2 * gemm / 1000:.2f} TFLOP/s); "
          f"copy 128 MB bf16 {ms_copy:.2f} ms -> {stream:.1f} GB/s")
    return gemm, stream


def counts(cfg, tokens, experts_per_rank):
    """Analytic MACs and weight bytes for this rank, one layer, `tokens` rows."""
    H, hd = cfg.hidden_size, cfg.head_dim
    heads = cfg.num_attention_heads // WORLD
    qlr, olr = cfg.q_lora_rank, cfg.o_lora_rank
    hidden = qlr + hd
    # attention projection MACs per token (rows)
    attn = qlr * H + heads * hd * qlr + hd * H + olr * heads * hd + H * olr
    is_csa = cfg.layer_types[LAYER] == "compressed_sparse_attention"
    if is_csa:
        comp = 2 * 2 * hd * H            # kv + gate, two series each
        ind = 2 * cfg.index_head_dim * H  # indexer kv+gate (query half skipped)
    else:
        comp = 2 * hd * H
        ind = 0
    sh = 3 * cfg.moe_intermediate_size * H // WORLD
    routed = experts_per_rank * 3 * cfg.moe_intermediate_size * H
    macs = tokens * (attn + comp + ind + sh + routed)

    # weights read per call, bytes (fp8 = 1, bf16 = 2)
    w_attn = (qlr * H + heads * hd * qlr + hd * H) + 2 * (olr * heads * hd + H * olr)
    w_comp = 2 * (2 if is_csa else 1) * hd * H * 2
    w_ind = 2 * 2 * cfg.index_head_dim * H if is_csa else 0
    w_sh = 3 * cfg.moe_intermediate_size * H // WORLD * 2
    per_expert = 3 * cfg.moe_intermediate_size * H  # fp8 bytes
    w_exp = experts_per_rank * per_expert
    return macs, w_attn + w_comp + w_ind + w_sh + w_exp


def main():
    global rotary
    patches.apply()
    tp.apply()
    cfg = DeepseekV4Config.from_pretrained(CKPT)
    cfg._attn_implementation_internal = "eager"
    ck = checkpoint.Checkpoint(CKPT)
    layer = hf.DeepseekV4DecoderLayer(cfg, LAYER).eval().to(torch.bfloat16)
    tp.load_layer(ck, layer, LAYER, cfg, 0, WORLD)
    tp.shard_layer(layer, cfg, 0, WORLD)
    loader.upload(layer, DEV)
    rotary = hf.DeepseekV4RotaryEmbedding(cfg).eval()
    gemm, stream = ceilings(cfg)
    print(f"layer {LAYER} ({cfg.layer_types[LAYER]})", flush=True)

    def make(n, past, seeds):
        """A cache seeded by prefilling `past` tokens, plus one new row."""
        caches, xs, pss, pes = [], [], [], []
        for s in seeds:
            c = DynamicCache(config=cfg)
            torch.manual_seed(1000 + s)
            pre = torch.randn(1, past, cfg.hc_mult, cfg.hidden_size,
                              dtype=torch.bfloat16).to(DEV) if past else None
            if past:
                ppos = patches._stage(torch.arange(past).unsqueeze(0), DEV)
                ppe = {k: rotary(pre, position_ids=ppos, layer_type=k)
                       for k in ("main", "compress")}
                layer(pre, input_ids=torch.zeros(1, past, dtype=torch.int64, device=DEV),
                      position_embeddings=ppe, position_ids=ppos,
                      attention_mask=None, past_key_values=c)
            torch.manual_seed(2000 + s)
            x = torch.randn(1, n, cfg.hc_mult, cfg.hidden_size,
                            dtype=torch.bfloat16).to(DEV)
            pos = patches._stage(torch.full((1, n), past, dtype=torch.long), DEV)
            pe = {k: rotary(x, position_ids=pos, layer_type=k) for k in ("main", "compress")}
            caches.append(c); xs.append(x); pss.append(pos); pes.append(pe)
        torch.tpu.synchronize()
        return caches, xs, pss, pes

    def run(rows, n, past, label, experts_per_rank):
        caches, xs, pss, pes = make(n, past, range(rows))
        if rows == 1:
            call = lambda: layer(xs[0], input_ids=torch.zeros(1, n, dtype=torch.int64, device=DEV),
                                 position_embeddings=pes[0], position_ids=pss[0],
                                 attention_mask=None, past_key_values=caches[0])
        else:
            xb = torch.cat(xs, 0)
            pb = torch.cat(pss, 0)
            peb = {k: (torch.cat([pes[r][k][0] for r in range(rows)], 0),
                       torch.cat([pes[r][k][1] for r in range(rows)], 0))
                   for k in ("main", "compress")}
            ib = torch.zeros(rows, n, dtype=torch.int64, device=DEV)
            call = lambda: layer(xb, input_ids=ib, position_embeddings=peb,
                                 position_ids=pb, attention_mask=None,
                                 past_key_values=caches)
        ms = _time(call, iters=3)
        macs, wbytes = counts(cfg, rows * n, experts_per_rank)
        gmac = macs / (ms / 1000) / 1e9
        gbs = wbytes / (ms / 1000) / 1e9
        print(f"  {label:14s} rows={rows} tok/row={n:3d} -> {ms:7.2f} ms  "
              f"{macs / M:7.1f} MMAC  {wbytes / M:7.1f} MB  "
              f"{gmac:6.1f} GMAC/s ({100 * gmac / gemm:4.1f}% peak)  "
              f"{gbs:6.2f} GB/s ({100 * gbs / stream:4.1f}% stream)", flush=True)

    run(1, 1, 64, "decode", 0.75)
    run(8, 1, 64, "decode batched", 6.0)
    run(1, 64, 0, "prefill", 32.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
