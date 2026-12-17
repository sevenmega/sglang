"""Tensor parallelism (world = 8) for DeepSeek-V4-Flash-FP8.

The checkpoint is too large for one board, so the weights are sharded and the
per-layer activation is combined with one `all_reduce` per sub-layer:

* attention: the 64 query heads go 8 per rank, and the grouped output
  projection is sharded so rank `r` owns o-group `r` (one group is exactly the
  rank's 8 heads). `o_b_proj` is column-sharded, so its partial output is
  summed. The single KV head, the compressors and the indexer are replicated:
  they are tiny next to the heads and all ranks compute the same values.
* MoE: the 256 routed experts go 32 per rank (expert-parallel: every rank sees
  the same routing table and computes only its own experts against the
  replicated token hidden state). The shared expert is column/row sharded.
  Both partials are summed with the same `all_reduce`.

Composing with `patches.py`: `apply()` runs first (rotary, softmax, pow,
matmul, router, HC, compressor, indexer -- everything replicated), then
`apply()` here overrides the three forwards that touch sharded weights
(attention, experts, MoE block). Expert indices and weights stay in sync
across ranks because routing is computed from replicated tensors.
"""
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from dsv4_tpu import checkpoint, patches
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf

BLOCK = checkpoint.BLOCK

_DEBUG = os.environ.get("DSV4_TP_DEBUG") == "1"
# Layer tag for readbacks outside a module that carries `layer_idx` (the MoE
# block does not); the attention forward of the same layer sets it.
_DBG_LAYER = 0
# Separate switch: `_DEBUG` also enables the per-tensor readbacks in every
# forward, which is far too slow to leave on across a whole layer.
_EXP_DEBUG = os.environ.get("DSV4_TP_EXP_DEBUG") == "1"
# Routed experts through `my_ops.fused_moe_w8a8_ep`: keeps the checkpoint's fp8
# weights and block scales instead of dequantizing to bf16 for a per-expert
# host-routed loop (9 ms/layer measured).
_FUSED_MOE = os.environ.get("DSV4_SGL_FUSED_MOE", "1") == "1"
# Query/key input projections through `fused_wqa_wqb_wkv_norm_forward`: the
# checkpoint's fp8 weights run as w8a16, replacing q_a + norm + q_b + norm +
# kv_proj + norm (six launches per layer).
_FUSED_QKV = os.environ.get("DSV4_SGL_FUSED_QKV", "1") == "1"
# Shared expert through `my_ops.mlp_w8a8` on the checkpoint's fp8 weights
# (gate/up/down fused, fp8 activation and intermediate) instead of three bf16
# linears. Read per call (`DSV4_SGL_SHARED_OP=0` restores the bf16 path), like
# the router switch.
QUANT_BLOCK = 128


def _dbg(name, t):
    if not _DEBUG or not isinstance(t, torch.Tensor):
        return
    torch.tpu.synchronize()
    h = t.detach().float().cpu()
    print(f"[tp dbg r{os.environ.get('RANK', '?')} p{os.getpid()}] {name}: nan={int(torch.isnan(h).sum())} "
          f"inf={int(torch.isinf(h).sum())} min={h.min():.3e} max={h.max():.3e} "
          f"sum={h.double().sum().item():.9e}", flush=True)


def _rows(t, start, n):
    return t.narrow(0, start, n)


def _cols(t, start, n):
    return t.narrow(1, start, n)


def _assign_slice(ck, target, key, dim, start, n):
    """Load `key`'s [start, start+n) slice along `dim` into `target`'s same slice.

    All slices are whole multiples of the 128-row FP8 quant block, so only the
    covering scale blocks are dequantized.
    """
    w = ck.raw(key)
    out = target.data.narrow(dim, start, n)
    if w.dtype == torch.float8_e4m3fn:
        scale = ck.raw(key[: -len(".weight")] + ".scale")
        bs = start // BLOCK
        assert start % BLOCK == 0 and n % BLOCK == 0
        value = checkpoint.dequant_blockwise(
            w.narrow(dim, start, n).contiguous(), scale.narrow(dim, bs, n // BLOCK).contiguous()
        )
    else:
        value = w.narrow(dim, start, n)
    out.copy_(value.to(out.dtype))


def _load_proj_fp8(ck, a, p, rank, heads, hd, cfg):
    """The attention input projections as the fused kernel wants them.

    `wq_a` and `wkv` become one [q_lora_rank + head_dim, hidden] operand (the
    kernel splits them at `q_lora_rank`), and `wq_b` keeps only this rank's
    head rows. Scales are bf16 here, unlike the MoE path's fp32.
    """
    qa_w = ck.raw(f"{p}.attn.wq_a.weight")
    qa_s = ck.raw(f"{p}.attn.wq_a.scale")
    kv_w = ck.raw(f"{p}.attn.wkv.weight")
    kv_s = ck.raw(f"{p}.attn.wkv.scale")
    qb_w = ck.raw(f"{p}.attn.wq_b.weight")
    qb_s = ck.raw(f"{p}.attn.wq_b.scale")
    rows = heads * hd
    nb = QUANT_BLOCK
    a.register_buffer("qkv_w", torch.cat([qa_w, kv_w], dim=0).contiguous(), persistent=False)
    a.register_buffer(
        "qkv_s", torch.cat([qa_s, kv_s], dim=0).to(torch.bfloat16).contiguous(),
        persistent=False,
    )
    a.register_buffer(
        "qb_w", qb_w[rank * rows : (rank + 1) * rows].contiguous(), persistent=False
    )
    a.register_buffer(
        "qb_s",
        qb_s[rank * rows // nb : (rank + 1) * rows // nb].to(torch.bfloat16).contiguous(),
        persistent=False,
    )


def load_layer(ck, layer, idx, cfg, rank, world):
    """Fill `layer` with this rank's slices of decoder layer `idx`.

    Only the owned shards are dequantized: attention heads and o-group, the
    shared-expert slice, and this rank's 32 routed experts.
    """
    p = f"layers.{idx}"
    a = layer.self_attn
    heads = cfg.num_attention_heads // world
    hd = cfg.head_dim

    for name, ck_name in {
        "q_a_proj.weight": "wq_a.weight",
        "q_a_norm.weight": "q_norm.weight",
        "kv_proj.weight": "wkv.weight",
        "kv_norm.weight": "kv_norm.weight",
        "sinks": "attn_sink",
    }.items():
        ck.assign(a, name, f"{p}.attn.{ck_name}")
    _assign_slice(ck, a.q_b_proj.weight, f"{p}.attn.wq_b.weight", 0,
                  rank * heads * hd, heads * hd)
    _assign_slice(ck, a.o_a_proj.weight, f"{p}.attn.wo_a.weight", 0,
                  rank * cfg.o_lora_rank, cfg.o_lora_rank)
    _assign_slice(ck, a.o_b_proj.weight, f"{p}.attn.wo_b.weight", 1,
                  rank * cfg.o_lora_rank, cfg.o_lora_rank)
    if _FUSED_QKV:
        _load_proj_fp8(ck, a, p, rank, heads, hd, cfg)

    if a.compressor is not None:
        comp_map = {
            "kv_proj.weight": "wkv.weight",
            "gate_proj.weight": "wgate.weight",
            "kv_norm.weight": "norm.weight",
            "position_bias": "ape",
        }
        for name, ck_name in comp_map.items():
            ck.assign(a.compressor, name, f"{p}.attn.compressor.{ck_name}")
        if isinstance(a.compressor, hf.DeepseekV4CSACompressor):
            ind_map = {
                "kv_proj.weight": "compressor.wkv.weight",
                "gate_proj.weight": "compressor.wgate.weight",
                "kv_norm.weight": "compressor.norm.weight",
                "position_bias": "compressor.ape",
                "q_b_proj.weight": "wq_b.weight",
                "scorer.weights_proj.weight": "weights_proj.weight",
            }
            for name, ck_name in ind_map.items():
                ck.assign(a.compressor.indexer, name, f"{p}.attn.indexer.{ck_name}")

    for name, ck_name in {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "attn_hc.fn": "hc_attn_fn",
        "attn_hc.base": "hc_attn_base",
        "attn_hc.scale": "hc_attn_scale",
        "ffn_hc.fn": "hc_ffn_fn",
        "ffn_hc.base": "hc_ffn_base",
        "ffn_hc.scale": "hc_ffn_scale",
    }.items():
        ck.assign(layer, name, f"{p}.{ck_name}")

    mlp = layer.mlp
    ck.assign(mlp, "gate.weight", f"{p}.ffn.gate.weight")
    if isinstance(mlp.gate, hf.DeepseekV4HashRouter):
        ck.assign(mlp.gate, "tid2eid", f"{p}.ffn.gate.tid2eid")
    else:
        ck.assign(mlp.gate, "e_score_correction_bias", f"{p}.ffn.gate.bias")

    sh = mlp.shared_experts
    inter = sh.gate_proj.weight.shape[0] // world
    shard = rank * inter
    _assign_slice(ck, sh.gate_proj.weight, f"{p}.ffn.shared_experts.w1.weight", 0, shard, inter)
    _assign_slice(ck, sh.up_proj.weight, f"{p}.ffn.shared_experts.w3.weight", 0, shard, inter)
    _assign_slice(ck, sh.down_proj.weight, f"{p}.ffn.shared_experts.w2.weight", 1, shard, inter)
    _load_shared_fp8(ck, sh, f"{p}.ffn.shared_experts", rank, world)

    exp = mlp.experts
    n_all = exp.gate_up_proj.shape[0]
    per = n_all // world
    base = rank * per
    if _FUSED_MOE:
        _load_experts_fp8(ck, exp, base, per, f"{p}.ffn.experts")
        return
    # Expert `e` belongs at row `e` of the full tensor; `shard_layer` is what
    # narrows it to this rank's rows afterwards.
    for local in range(per):
        e = base + local
        w1 = ck.weight(f"{p}.ffn.experts.{e}.w1.weight")
        w3 = ck.weight(f"{p}.ffn.experts.{e}.w3.weight")
        exp.gate_up_proj.data[e] = torch.cat([w1, w3], dim=0)
        exp.down_proj.data[e] = ck.weight(f"{p}.ffn.experts.{e}.w2.weight")


def _load_shared_fp8(ck, sh, key, rank, world):
    """This rank's fp8 shared-expert slices, for `my_ops.mlp_w8a8`.

    Checkpoint `[N, K]` weights transpose to the op's `[K, N]` layout, with the
    intermediate dim sharded across ranks (gate/up columns, down rows).
    """
    def pair(name):
        w = ck.raw(f"{key}.{name}.weight")
        s = ck.raw(f"{key}.{name}.scale")
        return w.T.contiguous(), s.T.contiguous().float()

    w1, s1 = pair("w1")
    w3, s3 = pair("w3")
    w2, s2 = pair("w2")
    inter = w1.shape[1] // world
    lo, hi = rank * inter, (rank + 1) * inter
    slo, shi = lo // QUANT_BLOCK, hi // QUANT_BLOCK
    sh.register_buffer("_fp8_gate_w", w1[:, lo:hi].contiguous(), persistent=False)
    sh.register_buffer("_fp8_up_w", w3[:, lo:hi].contiguous(), persistent=False)
    sh.register_buffer("_fp8_down_w", w2[lo:hi, :].contiguous(), persistent=False)
    sh.register_buffer("_fp8_gate_s", s1[:, slo:shi].contiguous(), persistent=False)
    sh.register_buffer("_fp8_up_s", s3[:, slo:shi].contiguous(), persistent=False)
    sh.register_buffer("_fp8_down_s", s2[slo:shi, :].contiguous(), persistent=False)
    sh._fp8_shared = True


def _load_experts_fp8(ck, exp, base, per, key):
    """This rank's experts, kept as fp8 weights plus block scales.

    `fused_moe_w8a8_ep` wants `[E, K, N]` operands, the transpose of the
    checkpoint's `[N, K]`, and its scale blocks transposed to match. The fp8
    bytes move unchanged, so the device sees exactly what the checkpoint
    stores. The bf16 copies are dropped here rather than at construction: the
    two representations per layer would not fit (34 GB vs 69 GB per rank).
    """
    nh = exp.down_proj.shape[1]  # hidden (down_proj is [E, hidden, intermediate])
    inter = exp.down_proj.shape[2]
    nb = QUANT_BLOCK
    dev_dtype = torch.float8_e4m3fn

    def pair(name):
        w = ck.raw(f"{key}.{name}.weight")
        s = ck.raw(f"{key}.{name}.scale")
        return w.T.contiguous().to(dev_dtype), s.T.contiguous().float()

    for attr, shape in (
        ("gate_w", (per, nh, inter)),
        ("up_w", (per, nh, inter)),
        ("down_w", (per, inter, nh)),
    ):
        exp.register_buffer(attr, torch.empty(shape, dtype=dev_dtype), persistent=False)
    for attr, shape in (
        ("gate_s", (per, nh // nb, inter // nb)),
        ("up_s", (per, nh // nb, inter // nb)),
        ("down_s", (per, inter // nb, nh // nb)),
    ):
        exp.register_buffer(attr, torch.empty(shape, dtype=torch.float32), persistent=False)

    for local in range(per):
        e = base + local
        for name, w_attr, s_attr in (("w1", "gate_w", "gate_s"),
                                     ("w3", "up_w", "up_s"),
                                     ("w2", "down_w", "down_s")):
            w, s = pair(f"{e}.{name}")
            getattr(exp, w_attr)[local] = w
            getattr(exp, s_attr)[local] = s
    exp._fp8_ep = True
    exp.register_buffer(
        "expert_ids", torch.arange(base, base + per, dtype=torch.int32), persistent=False
    )
    exp.gate_up_proj.data = exp.gate_up_proj.data.new_empty(0)
    exp.down_proj.data = exp.down_proj.data.new_empty(0)


def shard_layer(layer, cfg, rank, world):
    """Cut the full-size parameters down to this rank's slices and tag the module."""
    a = layer.self_attn
    heads = cfg.num_attention_heads // world
    hd = cfg.head_dim
    a.q_b_proj.weight.data = _rows(a.q_b_proj.weight.data, rank * heads * hd, heads * hd).contiguous()
    a.o_a_proj.weight.data = _rows(a.o_a_proj.weight.data, rank * cfg.o_lora_rank, cfg.o_lora_rank).contiguous()
    a.o_b_proj.weight.data = _cols(a.o_b_proj.weight.data, rank * cfg.o_lora_rank, cfg.o_lora_rank).contiguous()
    a.sinks.data = a.sinks.data.narrow(0, rank * heads, heads).contiguous()
    a._tp_sinks_f32 = None
    # `hf.eager_attention_forward` reads these off the module.
    a.num_key_value_groups = heads
    a._tp_heads = heads
    a._tp_rank = rank
    a._tp_world = world

    sh = layer.mlp.shared_experts
    inter = sh.gate_proj.weight.shape[0] // world
    sh.gate_proj.weight.data = _rows(sh.gate_proj.weight.data, rank * inter, inter).contiguous()
    sh.up_proj.weight.data = _rows(sh.up_proj.weight.data, rank * inter, inter).contiguous()
    sh.down_proj.weight.data = _cols(sh.down_proj.weight.data, rank * inter, inter).contiguous()

    exp = layer.mlp.experts
    if getattr(exp, "_fp8_ep", False):
        # Already narrowed to this rank's experts at load time, in the fp8
        # layout the fused kernel reads.
        exp._tp_base = rank * exp.gate_w.shape[0]
        exp._tp_rank = rank
        exp._tp_world = world
        return
    n_all = exp.gate_up_proj.shape[0]
    per = n_all // world
    exp.gate_up_proj.data = exp.gate_up_proj.data[rank * per:(rank + 1) * per].contiguous()
    exp.down_proj.data = exp.down_proj.data[rank * per:(rank + 1) * per].contiguous()
    exp._tp_base = rank * per
    exp._tp_rank = rank
    exp._tp_world = world


_all_reduce = None


def set_all_reduce(fn):
    """Route the TP partial sums through the caller's device collective.

    Under ``torchrun`` the default process group is SCCL, but SGLang builds its
    world group on gloo and keeps a separate SCCL group for the TP ranks, so a
    bare ``dist.all_reduce`` there would hand a device tensor to gloo and hang.
    """
    global _all_reduce
    _all_reduce = fn


def _sum_all_reduce(t):
    # Callers use the return value as a tensor, and not every injected reduce
    # returns one (plain ``dist.all_reduce`` returns None), so hand back ``t``.
    if _all_reduce is not None:
        _all_reduce(t)
        return t
    # A single-rank process group must not issue the collective: SCCL asserts
    # ("sccl_algo has not been setted") when asked to reduce over one rank.
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return t
    # SCCL's Work::wait is a no-op in ProcessGroupSCCL, so the collective is
    # only ordered against the stream by these syncs, not by the call itself.
    # Summing in fp32 was measured on layer 2: cos 0.999899 vs 0.999910 for
    # bf16, so the partials are not where the remaining error comes from.
    _dbg("reduce_in", t)
    torch.tpu.synchronize()
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    torch.tpu.synchronize()
    _dbg("reduce_out", t)
    return t


def _mqa_attention(module, q, kv, mask):
    """`hf.eager_attention_forward` without the per-head repeat of the KV head.

    V4 shares one KV head across all query heads, so both products broadcast
    and the reference's `repeat_kv` only costs a copy. Here it also costs a
    10x: `patches._batch_matmul` reduces an all-singleton key batch to a single
    2-D mm, while a broadcast key batch becomes one mm per head. Same math,
    same order of reductions; dropout is dropped because it is always p=0.
    """
    q_dtype = q.dtype
    # Contiguous so the batched-mm patch can reshape the key without a copy.
    scores = torch.matmul(q, kv.transpose(2, 3).contiguous()) * module.scaling
    if mask is not None:
        scores = scores + mask
    sinks = module.sinks.reshape(1, -1, 1, 1).expand(q.shape[0], -1, q.shape[-2], -1)
    scores = torch.cat([scores, sinks.to(scores.dtype)], dim=-1)
    scores = scores - scores.max(dim=-1, keepdim=True).values
    probs = torch.softmax(scores, dim=-1, dtype=scores.dtype)[..., :-1]
    return torch.matmul(probs.to(q_dtype), kv)


_MQA_WIN = 128


def _win_of(cache_layer, d, dtype, device):
    """The op's own window cache for one request and layer, created on demand.

    Decode no longer reads the reference cache at all: the op keeps the roped
    keys in a ring of `sliding_window` slots and writes each new key itself, so
    the per-step rope and the growing history copy disappear.
    """
    win = getattr(cache_layer, "_mqa_win", None)
    if win is None:
        win = torch.zeros(_MQA_WIN, d, dtype=dtype, device=device)
        cache_layer._mqa_win = win
        cache_layer._mqa_n = 0
    return win


def _seed_mqa_win(cache_layer, keys):
    """After a prefill, place the trailing window of `keys` in its ring slots.

    `keys` is the roped history [1, 1, L, D]; slot `p % sliding_window` holds
    position `p`. The slot range wraps at most once, so two copies cover it.
    """
    win = _win_of(cache_layer, keys.shape[-1], keys.dtype, keys.device)
    total = keys.shape[2]
    take = min(total, _MQA_WIN)
    tail = keys[:, :, total - take :, :].reshape(take, keys.shape[-1])
    start = (total - take) % _MQA_WIN
    first = min(take, _MQA_WIN - start)
    win[start : start + first].copy_(tail[:first])
    if take > first:
        win[: take - first].copy_(tail[first:])
    cache_layer._mqa_n = total


def batch_decode_ok(layers, caches):
    """Whether the whole decode batch can share one pass through the layers.

    Needs the fused core (it takes one row per request) and the fused
    projections -- the batched compressor call has no `q_residual` to pass --
    and every CSA layer below its selection limit, where all cached entries
    are causally visible so the per-row pools carry no bias.
    """
    if os.environ.get("DSV4_SGL_MQA_OP", "1") == "0":
        return False
    if os.environ.get("DSV4_SGL_INDEXER_FULL") == "1":
        return False
    for layer in layers:
        attn = layer.self_attn
        if not hasattr(attn, "qkv_w"):
            return False
        searcher = getattr(attn.compressor, "indexer", None) if attn.compressor is not None else None
        if searcher is None:
            continue
        limit = int(os.environ.get("DSV4_SGL_MQA_OP_MAX", "0")) or searcher.index_topk
        for c in caches:
            entries = c.layers[attn.layer_idx].entry_count.get("indexer", 0)
            if entries + 1 > limit:
                return False
    return True


def _restore_ref_cache(cache_layer):
    """Refill the reference cache when the fused path stops running.

    The fused steps never write to it, so it lags behind by however many
    decodes ran. Only the trailing window matters -- the reference attention
    masks every key beyond `sliding_window` -- and the ring holds exactly that,
    so it is rebuilt from the ring rather than from a kept-along history.
    """
    n = getattr(cache_layer, "_mqa_n", 0)
    if n <= 0 or cache_layer.cumulative_length == n:
        return
    keep = min(n, _MQA_WIN)
    start = (n - keep) % _MQA_WIN
    win = cache_layer._mqa_win
    parts = [win[start:], win[:start]]
    rows = torch.cat([p for p in parts if p.shape[0]], dim=0)[:keep]
    # The reference cache keeps `sliding_window - 1` rows, so match it.
    rows = rows[-_MQA_WIN + 1 :]
    cache_layer.keys = rows.unsqueeze(0).unsqueeze(0).contiguous()
    cache_layer.values = cache_layer.keys
    cache_layer.cumulative_length = n


_MQA_IDX = {}
_MQA_ARANGE = {}


def _mqa_slots(n, device):
    """Window bookkeeping for a request at position `n`, built once.

    Identical for every layer of that request, so it is cached per
    (position, device) and reused across all 43 layers instead of being rebuilt
    (with a Python list and four host-to-device copies) per layer.
    """
    key = (n, str(device))
    got = _MQA_IDX.get(key)
    if got is not None:
        return got
    base = _MQA_ARANGE.get(str(device))
    if base is None:
        base = torch.arange(_MQA_WIN, dtype=torch.int32, device=device)
        _MQA_ARANGE[str(device)] = base
    keep = min(n + 1, _MQA_WIN)
    indices = torch.full((1, _MQA_WIN), -1, dtype=torch.int32, device=device)
    # The new token goes to slot `n % win`; the window is the trailing run of
    # positions ending there, right-aligned as the kernel expects.
    indices[0, _MQA_WIN - keep :] = (n - keep + 1 + base[:keep]) % _MQA_WIN
    got = (
        indices,
        torch.tensor([n % _MQA_WIN], dtype=torch.int32, device=device),
        torch.tensor([keep], dtype=torch.int32, device=device),
        torch.tensor([1], dtype=torch.int32, device=device),
    )
    if len(_MQA_IDX) > 64:
        _MQA_IDX.clear()
    _MQA_IDX[key] = got
    return got


def _mqa_extra_idx(width, keep, device):
    """Right-aligned compressed-entry index row, shared by every layer that
    reads the same pool width."""
    key = ("x", width, keep, str(device))
    got = _MQA_IDX.get(key)
    if got is not None:
        return got
    idx = torch.full((1, width), -1, dtype=torch.int32, device=device)
    idx[0, width - keep :] = torch.arange(keep, dtype=torch.int32, device=device)
    got = (idx, torch.tensor([keep], dtype=torch.int32, device=device))
    if len(_MQA_IDX) > 128:
        _MQA_IDX.clear()
    _MQA_IDX[key] = got
    return got


_ROPE_PAIRS = {}


def _decode_rope_tables(cos, sin):
    """Interleaved [2*d] tables for `mqa_single_attention`, built once per pair.

    `position_embeddings` computes one `(cos, sin)` pair per rope type per
    forward and reuses it across layers; the entry holds the source tensors so
    their addresses cannot be recycled while cached, which keeps the key sound.
    """
    key = (id(cos), id(sin))
    got = _ROPE_PAIRS.get(key)
    if got is not None:
        return got[2], got[3]
    cos2 = torch.cat([cos, cos], dim=-1).reshape(-1, cos.shape[-1] * 2).contiguous()
    sin2 = torch.cat([sin, sin], dim=-1).reshape(-1, sin.shape[-1] * 2).contiguous()
    if len(_ROPE_PAIRS) >= 8:
        _ROPE_PAIRS.clear()
    _ROPE_PAIRS[key] = (cos, sin, cos2, sin2)
    return cos2, sin2


def _sinks_f32(module):
    """`module.sinks` as a contiguous fp32 tensor, converted once."""
    got = module._tp_sinks_f32
    if got is None or got.device != module.sinks.device:
        got = module.sinks.detach().float().contiguous()
        module._tp_sinks_f32 = got
    return got


def _mqa_decode(module, q_raw, kv_raw, cos, sin, cache_layer, compressed_kv, extra_lens):
    """One launch: q/kv rope, window cache write, sink attention, inverse rope.

    `my_ops.mqa_single_attention` takes the pre-rope query and key, the window
    of cached keys as explicit slot ids (-1 = invalid, penalized) and the
    compressed entries as a second, unrotated slot pool. It applies the rope to
    both operands, writes the new key into its own cache, and undoes the rope on
    the output, so the five stages of the reference path become one call.

    Only the decode shape is handled here (`seq_len == 1`): the op's window is
    a per-token index row, which prefill would have to build for every query.
    """
    heads, d = module._tp_heads, module.head_dim
    batch, seq_len = q_raw.shape[0], q_raw.shape[2]
    assert batch == 1 and seq_len == 1, "mqa_single_attention path is decode-only"
    # The host wrapper reads T = q.size(0), H = q.size(1); the leading singleton
    # row must stay in the shape.
    q3 = q_raw.reshape(1, heads, d)
    if not q3.is_contiguous():
        q3 = q3.contiguous()
    kv3 = kv_raw.reshape(1, d)
    if not kv3.is_contiguous():
        kv3 = kv3.contiguous()

    cache = _win_of(cache_layer, d, kv_raw.dtype, kv_raw.device)
    n = cache_layer._mqa_n
    indices, save, lenses, total = _mqa_slots(n, kv_raw.device)
    cache_layer._mqa_n = n + 1

    if os.environ.get("DSV4_SGL_ROPE_CACHE", "1") != "0":
        cos2, sin2 = _decode_rope_tables(cos, sin)
    else:
        cos2 = torch.cat([cos, cos], dim=-1).reshape(-1, cos.shape[-1] * 2).contiguous()
        sin2 = torch.cat([sin, sin], dim=-1).reshape(-1, sin.shape[-1] * 2).contiguous()

    extra_args = (None, None, None)
    if compressed_kv is not None and compressed_kv.shape[2] > 0 and extra_lens:
        pool = compressed_kv.reshape(-1, d)
        if not pool.is_contiguous():
            pool = pool.contiguous()
        width = pool.shape[0]
        keep = min(extra_lens, width)
        idx, lens = _mqa_extra_idx(width, keep, pool.device)
        extra_args = (idx, lens, pool)

    out = torch.empty(1, heads, d, dtype=kv_raw.dtype, device=kv_raw.device)
    torch.ops.my_ops.mqa_single_attention(
        out, q3, kv3, cos2, sin2, indices, lenses, save, total,
        _sinks_f32(module), cache, *extra_args, module.scaling,
    )
    return out.reshape(batch, seq_len, heads, d).transpose(1, 2)


def _mqa_decode_batch(module, q_raw, kv_raw, cos, sin, cache_layers, pools):
    """One fused launch for a whole decode batch.

    Every request keeps its own 128-slot ring, but the op indexes a single
    cache by absolute slot id, so the batch is gathered into a contiguous pool
    (row `r` owning slots `r*128..`), the key each request writes is copied back
    into its ring, and the compressed entries share one pooled region with
    per-row offsets.

    `input_lengths` takes the row count as *one* entry, not one per request --
    with per-row indices the rows are otherwise independent. Passing a vector
    here makes the kernel read the wrong rows.
    """
    heads, d = module._tp_heads, module.head_dim
    b = q_raw.shape[0]
    dev = kv_raw.device
    q3 = q_raw.transpose(1, 2).reshape(-1, heads, d).contiguous()
    kv3 = kv_raw.reshape(-1, d).contiguous()

    base = _MQA_ARANGE.get(str(dev))
    if base is None:
        base = torch.arange(_MQA_WIN, dtype=torch.int32, device=dev)
        _MQA_ARANGE[str(dev)] = base
    win = torch.empty(b * _MQA_WIN, d, dtype=kv_raw.dtype, device=dev)
    indices = torch.full((b, _MQA_WIN), -1, dtype=torch.int32, device=dev)
    save = torch.empty(b, dtype=torch.int32, device=dev)
    lens = torch.empty(b, dtype=torch.int32, device=dev)
    rings = []
    for r in range(b):
        ring = _win_of(cache_layers[r], d, kv_raw.dtype, dev)
        win[r * _MQA_WIN : (r + 1) * _MQA_WIN].copy_(ring)
        n = cache_layers[r]._mqa_n
        keep = min(n + 1, _MQA_WIN)
        indices[r, _MQA_WIN - keep :] = (
            (n - keep + 1 + base[:keep]) % _MQA_WIN + r * _MQA_WIN
        )
        slot = n % _MQA_WIN
        save[r] = r * _MQA_WIN + slot
        lens[r] = keep
        rings.append((ring, slot, r * _MQA_WIN + slot))
        cache_layers[r]._mqa_n = n + 1

    cos2 = torch.cat([cos, cos], dim=-1).reshape(-1, cos.shape[-1] * 2).contiguous()
    sin2 = torch.cat([sin, sin], dim=-1).reshape(-1, sin.shape[-1] * 2).contiguous()
    total = torch.tensor([b], dtype=torch.int32, device=dev)

    extra_args = (None, None, None)
    parts = [p for p in pools if p is not None and p.shape[0]]
    if parts:
        pool = torch.cat(parts, dim=0).contiguous()
        width = pool.shape[0]
        extra_idx = torch.full((b, width), -1, dtype=torch.int32, device=dev)
        extra_lens = torch.zeros(b, dtype=torch.int32, device=dev)
        off = 0
        for r, p in enumerate(pools):
            if p is None or p.shape[0] == 0:
                continue
            k = p.shape[0]
            extra_idx[r, width - k :] = torch.arange(
                off, off + k, dtype=torch.int32, device=dev
            )
            extra_lens[r] = k
            off += k
        extra_args = (extra_idx, extra_lens, pool)

    out = torch.empty(b, heads, d, dtype=kv_raw.dtype, device=dev)
    torch.ops.my_ops.mqa_single_attention(
        out, q3, kv3, cos2, sin2, indices, lens, save, total,
        _sinks_f32(module), win, *extra_args, module.scaling,
    )
    # The op wrote each request's key into the pooled slot; carry it back.
    for ring, slot, pooled in rings:
        ring[slot].copy_(win[pooled])
    return out.reshape(b, 1, heads, d).transpose(1, 2)


# The fused prefill op (my_ops.dsv4_mqa_prefill) writes its own flat slot
# cache, so a prefill through it must keep that cache as request state next to
# the decode ring. Blocks are 64 slots; each request owns a contiguous span
# starting at a multiple of 64. The same span is reused by every layer -- the
# per-layer KV is identical (one shared head), so only one flat cache per
# request is needed for all 43 layers at once.
_PREFILL_PAGE = 64


def _prefill_cache_of(cache_layer, seqlen, device):
    """The request's flat slot cache for the fused prefill op, grown as needed."""
    slots = ((seqlen + _PREFILL_PAGE - 1) // _PREFILL_PAGE) * _PREFILL_PAGE
    got = getattr(cache_layer, "_pf_cache", None)
    if got is None or got.shape[0] < slots:
        got = torch.zeros(slots, 512, dtype=torch.bfloat16, device=device)
        cache_layer._pf_cache = got
    return got


def _prefill_rope_tables(cos, sin):
    """fp32 tiled tables [T, 64] = [c0..c31, c0..c31] as the kernel reads them.

    The kernel loads the leading 32 elements of each row and applies them to
    the 32 interleaved rope pairs (GPT-J ABI, same as the decode core).
    """
    t = cos.shape[0]
    return (
        torch.cat([cos, cos], dim=-1).reshape(t, -1).float().contiguous(),
        torch.cat([sin, sin], dim=-1).reshape(t, -1).float().contiguous(),
    )


def _prefill_fresh(cache_layer):
    """Whether this layer's cache is empty (a fused prefill may run).

    The sliding layers track `cumulative_length`; the compressed layers only
    grow `keys` through `update`, so read the shape.
    """
    if getattr(cache_layer, "cumulative_length", None):
        return False
    keys = getattr(cache_layer, "keys", None)
    return keys is None or keys.numel() == 0


def _seed_mqa_win_from_flat(cache_layer, flat, total):
    """Seed the decode ring from the flat cache the prefill op just wrote.

    Same placement as `_seed_mqa_win` (slot `p % sliding_window` holds
    position `p`), but the roped keys come straight from the op's cache
    instead of a second rope pass over the whole prompt.
    """
    win = _win_of(cache_layer, flat.shape[1], flat.dtype, flat.device)
    take = min(total, _MQA_WIN)
    tail = flat[total - take : total]
    start = (total - take) % _MQA_WIN
    first = min(take, _MQA_WIN - start)
    win[start : start + first].copy_(tail[:first])
    if take > first:
        win[: take - first].copy_(tail[first:])
    cache_layer._mqa_n = total


def _mqa_prefill(module, q_raw, kv_raw, cos, sin, cache_layer, compressed_kv):
    """One fused launch for a single request's whole fresh prefill, or None.

    q_raw [1, H, L, D] and kv_raw [1, 1, L, D] are the pre-rope projections;
    `compressed_kv` [1, 1, T, D] (or None) is the compressor's tier for this
    chunk. The op ropes q and kv, scatters the roped keys into a flat cache,
    attends over the causal 128-band + compressed tier + sink, and un-ropes
    the output -- the rope/cache/mask/core/inverse-rope chain of
    `_classic_attention` in one call.

    The band reads keys for positions [pos-127, pos] at
    `slot = block*64 + pos%64`; with a contiguous per-request span the block
    table is the identity and `save_slots` is the token's own slot. The flat
    cache is scratch shared by every layer (each call scatters all the keys
    it reads), so one tensor per request suffices.
    """
    heads, d = module._tp_heads, module.head_dim
    seq_len = q_raw.shape[2]
    dev = kv_raw.device
    if module.sliding_window != _MQA_WIN or not _prefill_fresh(cache_layer):
        return None
    q3 = q_raw.transpose(1, 2).reshape(seq_len, heads, d).float().contiguous()
    kv3 = kv_raw.reshape(seq_len, d).contiguous()
    cos_t, sin_t = _prefill_rope_tables(cos[0], sin[0])

    flat = _prefill_cache_of(cache_layer, seq_len, dev)
    pages = torch.arange(flat.shape[0] // _PREFILL_PAGE, dtype=torch.int32,
                         device=dev).unsqueeze(0)
    save = torch.arange(seq_len, dtype=torch.int32, device=dev)
    il = torch.tensor([seq_len], dtype=torch.int32, device=dev)
    cl = torch.zeros(1, dtype=torch.int32, device=dev)

    extra_args = (None, None, None)
    if compressed_kv is not None and compressed_kv.shape[2] > 0:
        # Causal visibility of entry `w` is `w < (pos+1)//rate` -- the same
        # rule the reference's block bias encodes when no indexer selection
        # ran. Rows past the cutoff get -1, masked in the kernel's softmax.
        # The row is built on the host: the ints are tiny and `where` on
        # device rejects the broadcast operands (contiguity assert).
        rate = module.compressor.compress_rate
        pool = compressed_kv.reshape(-1, d).contiguous()
        width = pool.shape[0]
        pos = torch.arange(seq_len)
        thr = ((pos + 1) // rate).unsqueeze(1)
        ids = torch.arange(width).view(1, -1)
        eidx_host = torch.where(
            ids.expand(seq_len, width) < thr, ids.expand(seq_len, width),
            torch.full((seq_len, width), -1, dtype=torch.int32),
        )
        extra_idx = patches._stage(eidx_host.contiguous(), dev)
        extra_lens = patches._stage((eidx_host >= 0).sum(1).to(torch.int32).contiguous(), dev)
        extra_args = (extra_idx, extra_lens, pool)

    out, _, _ = torch.ops.my_ops.dsv4_mqa_prefill(
        q3, kv3, cos_t, sin_t, il, cl, save, pages, flat,
        _sinks_f32(module), *extra_args,
        _MQA_WIN, 0 if extra_args[0] is None else width, module.scaling,
    )
    _seed_mqa_win_from_flat(cache_layer, flat, seq_len)
    return out.view(1, seq_len, heads, d).transpose(1, 2)


def _needs_residual(self, cache_layer, hidden_states):
    """Whether `q_a_proj`'s output is still needed alongside the fused op.

    Only the CSA indexer reads it, and only once its selection stops being a
    no-op. Prefill keeps it (the compressed length changes by more than one).
    """
    searcher = getattr(self.compressor, "indexer", None) if self.compressor is not None else None
    if searcher is None or hidden_states.shape[1] > 1:
        return searcher is not None
    # Mirror `_csa_compressor_forward`'s selection rule, including the switch
    # that forces it: whichever way the indexer decides, it needs the residual.
    entries = cache_layer.entry_count.get("indexer", 0) if cache_layer is not None else 0
    if os.environ.get("DSV4_SGL_INDEXER_FULL") == "1":
        return True
    return entries + 1 > searcher.index_topk


def _attention_forward(self, hidden_states, position_embeddings, position_ids,
                       attention_mask, past_key_values=None, **kwargs):
    """Reference attention with query heads / o-group / o_b column sharded."""
    input_shape = hidden_states.shape[:-1]
    heads = self._tp_heads
    hd = self.head_dim
    cos, sin = position_embeddings[self.rope_layer_type]

    global _DBG_LAYER
    _DBG_LAYER = self.layer_idx
    t0 = time.perf_counter() if patches.SECT_ON else 0.0
    batched = isinstance(past_key_values, (list, tuple))
    packed = isinstance(past_key_values, PackedBatch)
    cache_layer = (None if batched or packed or past_key_values is None
                   else past_key_values.layers[self.layer_idx])
    # The buffers are loaded from the env at import; the forward reads it per
    # call so one process can A/B the two paths.
    fused_proj = (hasattr(self, "qkv_w")
                  and os.environ.get("DSV4_SGL_FUSED_QKV", "1") != "0")
    q_residual = None
    if not fused_proj or _needs_residual(self, cache_layer, hidden_states):
        q_residual = self.q_a_norm(self.q_a_proj(hidden_states))
    if patches.SECT_ON:
        t0 = patches._mark("a.q", t0)
    _dbg(f"L{self.layer_idx}.hs_in", hidden_states)
    _dbg(f"L{self.layer_idx}.q_residual", q_residual)
    if fused_proj:
        q_out, kv_out = torch.ops.my_ops.fused_wqa_wqb_wkv_norm_forward(
            hidden_states.reshape(-1, hidden_states.shape[-1]),
            self.qkv_w, self.qkv_s,
            self.q_a_norm.weight.detach(), self.kv_norm.weight.detach(),
            self.qb_w, self.qb_s,
            self.q_a_proj.weight.shape[0], hd, heads, QUANT_BLOCK,
            self.q_a_norm.variance_epsilon,
        )
        q_raw = q_out.view(*input_shape, heads, hd).transpose(1, 2)
        kv_raw = kv_out.view(*input_shape, 1, hd).transpose(1, 2)
    else:
        q = F.linear(q_residual, self.q_b_proj.weight).view(*input_shape, heads, hd).transpose(1, 2)
        q_raw = self.q_b_norm(q)
        kv_raw = self.kv_norm(self.kv_proj(hidden_states)).view(*input_shape, 1, hd).transpose(1, 2)
    if patches.SECT_ON:
        t0 = patches._mark("a.qb", t0)

    if packed:
        # Packed prefills: the projections above already covered every row;
        # each request's segment then gets its own compressor and attention
        # call, and the tail runs once for the whole pack.
        pb = past_key_values
        cdl = self.compressor
        ckv = cgate = ikv = igate = None
        if cdl is not None:
            ckv = cdl.kv_proj(hidden_states)
            cgate = cdl.gate_proj(hidden_states)
            if hasattr(cdl, "indexer"):
                ikv = cdl.indexer.kv_proj(hidden_states)
                igate = cdl.indexer.gate_proj(hidden_states)
        outs = []
        for r, (s, e) in enumerate(pb.segs):
            comp = bias = None
            if cdl is not None:
                comp, bias = cdl(
                    hidden_states[:, s:e], None, position_ids[:, s:e],
                    pb.caches[r], self.layer_idx, need_bias=True,
                    kv=None if ckv is None else ckv[:, s:e],
                    gate=None if cgate is None else cgate[:, s:e],
                    ikv=None if ikv is None else ikv[:, s:e],
                    igate=None if igate is None else igate[:, s:e],
                )
            # `attention_mask` is the staged list; `pb.masks` is the host copy.
            mask_r = attention_mask[r] if isinstance(attention_mask, list) else pb.masks[r]
            outs.append(_classic_attention(
                self, q_raw[:, :, s:e], kv_raw[:, :, s:e],
                cos[:, s:e], sin[:, s:e], pb.caches[r], mask_r, comp, bias,
            ))
        attn_output = torch.cat(outs, dim=2)
        if patches.SECT_ON:
            t0 = patches._mark("a.eager", t0)
        return _attn_tail(self, attn_output, input_shape, heads, hd, t0)

    if batched:
        # One row per request. The compressor is per-request state and keeps
        # its own call; the projections around it run once for the whole batch.
        # The fused core can pool the rows (see `_mqa_decode_batch`) but is off
        # by default -- see the switch below.
        pools, comps = [], []
        comp_mod = self.compressor
        # The compressors' input projections are plain matmuls on the batch:
        # run them once for all rows and hand each row its slice, which turns
        # four launches per row into four per layer.
        ckv = cgate = ikv = igate = None
        if comp_mod is not None:
            ckv = comp_mod.kv_proj(hidden_states)
            cgate = comp_mod.gate_proj(hidden_states)
            if hasattr(comp_mod, "indexer"):
                ikv = comp_mod.indexer.kv_proj(hidden_states)
                igate = comp_mod.indexer.gate_proj(hidden_states)
        for r in range(hidden_states.shape[0]):
            comp = None
            if comp_mod is not None:
                comp, _ = comp_mod(
                    hidden_states[r : r + 1], None, position_ids[r : r + 1],
                    past_key_values[r], self.layer_idx, need_bias=False,
                    kv=None if ckv is None else ckv[r : r + 1],
                    gate=None if cgate is None else cgate[r : r + 1],
                    ikv=None if ikv is None else ikv[r : r + 1],
                    igate=None if igate is None else igate[r : r + 1],
                )
                if comp is not None and comp.shape[2] > 0:
                    searcher = getattr(self.compressor, "indexer", None)
                    limit = (int(os.environ.get("DSV4_SGL_MQA_OP_MAX", "0"))
                             or (searcher.index_topk if searcher is not None else 0))
                    if searcher is not None and comp.shape[2] > limit:
                        raise RuntimeError("batched decode past the indexer limit")
            comps.append(comp)
            pools.append(None if comp is None or comp.shape[2] == 0
                         else comp.reshape(-1, hd))
        # Pooling the rows into one call is bit-exact (probe_mqa_rows2.py) but
        # measured no faster end to end: it trades seven launches per layer for
        # a 1 MB gather and a scatter of eight keys. Off by default, on with
        # DSV4_SGL_MQA_POOL=1.
        if os.environ.get("DSV4_SGL_MQA_POOL", "0") == "0":
            outs = []
            for r in range(hidden_states.shape[0]):
                c_r = comps[r]
                t_core = time.perf_counter() if patches.SECT_ON else 0.0
                outs.append(_mqa_decode(
                    self, q_raw[r : r + 1], kv_raw[r : r + 1],
                    cos[r : r + 1], sin[r : r + 1],
                    past_key_values[r].layers[self.layer_idx], c_r,
                    0 if c_r is None else c_r.shape[2],
                ))
                if patches.SECT_ON:
                    t_core = patches._mark("a.core", t_core)
            attn_output = torch.cat(outs, dim=0)
        else:
            attn_output = _mqa_decode_batch(
                self, q_raw, kv_raw, cos, sin,
                [c.layers[self.layer_idx] for c in past_key_values], pools,
            )
        if patches.SECT_ON:
            t0 = patches._mark("a.eager", t0)
        return _attn_tail(self, attn_output, input_shape, heads, hd, t0)

    if self.compressor is not None:
        compressed_kv, block_bias = self.compressor(
            hidden_states, q_residual, position_ids, past_key_values, self.layer_idx,
            need_bias=not (os.environ.get("DSV4_SGL_MQA_OP", "1") != "0"
                           and hidden_states.shape[1] == 1),
        )
    else:
        compressed_kv, block_bias = None, None

    if patches.SECT_ON:
        t0 = patches._mark("a.compress", t0)

    # Decode takes the fused core whenever the compressed entries it keeps are
    # exactly the causal prefix (i.e. the indexer's selection is a no-op, which
    # `_csa_compressor_forward` has already decided by handing back no bias).
    # Every cached entry is complete, hence causal, so all of them are visible
    # and the block bias is all zeros at decode -- no position readback needed.
    fused = os.environ.get("DSV4_SGL_MQA_OP", "1") != "0" and hidden_states.shape[1] == 1
    extra_lens = 0
    if fused and compressed_kv is not None and compressed_kv.shape[2] > 0:
        searcher = getattr(self.compressor, "indexer", None)
        if searcher is None:
            fused = block_bias is None
        else:
            # 0 (the default) means "the indexer's own limit". A smaller value
            # forces the hand-back earlier, which is how the fallback is tested.
            limit = int(os.environ.get("DSV4_SGL_MQA_OP_MAX", "0")) or searcher.index_topk
            fused = compressed_kv.shape[2] <= limit
        extra_lens = compressed_kv.shape[2] if fused else 0
    if fused:
        # The op keeps its own window, so neither the rope nor the reference
        # cache is touched on this path (prefill seeds the window instead).
        attn_output = _mqa_decode(
            self, q_raw, kv_raw, cos, sin, cache_layer, compressed_kv, extra_lens
        )
        if patches.SECT_ON:
            t0 = patches._mark("a.eager", t0)
    else:
        attn_output = _classic_attention(
            self, q_raw, kv_raw, cos, sin, past_key_values, attention_mask,
            compressed_kv, block_bias,
        )
        if patches.SECT_ON:
            t0 = patches._mark("a.eager", t0)
    return _attn_tail(self, attn_output, input_shape, heads, hd, t0)

class PackedBatch:
    """Several fresh prefills packed end to end into one set of rows.

    Attention stays per request segment -- each needs its own cache and mask --
    while the projections, the MoE and the stream mixes run once for every
    token, so a layer reads its expert weights once instead of once per
    request. `segs[r]` is request `r`'s (start, end) in the packed rows.
    """

    def __init__(self, caches, segs, masks):
        self.caches = caches
        self.segs = segs
        self.masks = masks


def batch_prefill_ok(layers, lens, caches):
    """Whether several prefills can share one pass.

    Needs the fused projections (the packed compressor call has no
    `q_residual`), and every CSA layer must stay below its selection limit
    after this prefill, where all entries are causally visible and the
    selection is a no-op.
    """
    if os.environ.get("DSV4_SGL_MQA_OP", "1") == "0":
        return False
    if os.environ.get("DSV4_SGL_INDEXER_FULL") == "1":
        return False
    for layer in layers:
        attn = layer.self_attn
        if not hasattr(attn, "qkv_w"):
            return False
        searcher = getattr(attn.compressor, "indexer", None) if attn.compressor is not None else None
        if searcher is None:
            continue
        limit = int(os.environ.get("DSV4_SGL_MQA_OP_MAX", "0")) or searcher.index_topk
        rate = attn.compressor.compress_rate
        for n, c in zip(lens, caches):
            entries = c.layers[attn.layer_idx].entry_count.get("indexer", 0)
            if entries + (n + rate - 1) // rate > limit:
                return False
    return True


def _classic_attention(self, q_raw, kv_raw, cos, sin, cache, mask, compressed_kv, block_bias):
    """Five-stage reference attention over one request's rows and its own cache.

    Shared by the single-request path and by packed prefill, where each
    request's segment goes through here on its own cache and mask while the
    projections around it and the layers after it run on all rows at once.
    """
    cache_layer = cache.layers[self.layer_idx] if cache is not None else None
    # The fused op takes the compressed tier as a flat per-row index list, so
    # it can only express the plain causal cutoff (`w < (pos+1)//rate`) that
    # the block bias carries when the CSA indexer made no selection. HCA has
    # no indexer, so its bias is always that cutoff.
    searcher = (getattr(self.compressor, "indexer", None)
                if self.compressor is not None else None)
    causal_only = (searcher is None
                   or compressed_kv is None
                   or compressed_kv.shape[2] <= searcher.index_topk)
    if (cache is not None and q_raw.shape[0] == 1 and q_raw.shape[2] > 1
            and cache_layer is not None and _prefill_fresh(cache_layer)
            and causal_only
            and os.environ.get("DSV4_SGL_MQA_PREFILL", "1") != "0"):
        # Fresh single-request prefill: the fused op does rope, cache write,
        # band + compressed + sink attention and the inverse rope in one call,
        # writing its own flat cache. The CSA indexer's actual top-k selection
        # (long prompts) is not expressible in the flat index row, so that
        # case falls back to the chain below.
        fused = _mqa_prefill(self, q_raw, kv_raw, cos, sin, cache_layer, compressed_kv)
        if fused is not None:
            # The ring is seeded from the op's own cache inside the caller,
            # so no second rope pass over the prompt is needed here.
            if patches.SECT_ON:
                patches._mark("a.eager", time.perf_counter())
            return fused
    if cache_layer is not None and q_raw.shape[2] == 1:
        _restore_ref_cache(cache_layer)
    kv = hf.apply_rotary_pos_emb(kv_raw, cos, sin)
    _dbg(f"L{self.layer_idx}.kv", kv)
    if cache is not None:
        kv = cache.update(kv, kv, self.layer_idx)[0]
        if q_raw.shape[2] > 1:
            _seed_mqa_win(cache.layers[self.layer_idx], kv)
    q = hf.apply_rotary_pos_emb(q_raw, cos, sin)
    if isinstance(mask, torch.Tensor):
        # The sliding-window cache returns only its trailing keys, so whenever
        # the window is full the keys are a suffix of the mask's span.
        if kv.shape[2] < mask.shape[-1]:
            mask = mask[..., -kv.shape[2] :]
        if compressed_kv is not None:
            kv = torch.cat([kv, compressed_kv], dim=2)
            if kv.shape[2] > mask.shape[-1]:
                if block_bias is not None:
                    mask = torch.cat([mask, block_bias.to(mask.dtype)], dim=-1)
                else:
                    mask = F.pad(mask, (0, kv.shape[2] - mask.shape[-1]), value=0.0)
        elif kv.shape[2] > mask.shape[-1]:
            mask = F.pad(mask, (0, kv.shape[2] - mask.shape[-1]), value=0.0)

    if os.environ.get("DSV4_SGL_MQA_ATTN", "1") != "0":
        attn_output = _mqa_attention(self, q, kv, mask)
    else:
        attn_output, _ = hf.eager_attention_forward(
            self, q, kv, kv, mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling, sliding_window=self.sliding_window, s_aux=self.sinks,
        )
        attn_output = attn_output.transpose(1, 2)
    _dbg(f"L{self.layer_idx}.attn_out_raw", attn_output)
    return hf.apply_rotary_pos_emb(attn_output, cos, -sin)


def _attn_tail(self, attn_output, input_shape, heads, hd, t0):
    """Grouped output projection, its row-parallel half, and the TP sum."""
    grouped = attn_output.transpose(1, 2).reshape(-1, heads * hd)
    y = F.linear(grouped, self.o_a_proj.weight)
    _dbg(f"L{self.layer_idx}.o_a", y)
    out = F.linear(y, self.o_b_proj.weight)
    _dbg(f"L{self.layer_idx}.o_b_partial", out)
    if patches.SECT_ON:
        t0 = patches._mark("a.oproj", t0)
    out = _sum_all_reduce(out)
    if patches.SECT_ON:
        t0 = patches._mark("a.reduce", t0)
    _dbg(f"L{self.layer_idx}.o_b_summed", out)
    return out.view(*input_shape, -1), None


_MOE_BUFS = {}


def _moe_bufs(batch, topk, n_local, device):
    key = (batch, topk, n_local, str(device))
    bufs = _MOE_BUFS.get(key)
    if bufs is None:
        bufs = (
            torch.empty(n_local, batch, dtype=torch.int32, device=device),
            torch.empty(topk, batch, dtype=torch.bfloat16, device=device),
            torch.empty(n_local, batch, dtype=torch.int8, device=device),
            torch.empty(n_local, batch, topk, dtype=torch.int8, device=device),
        )
        _MOE_BUFS[key] = bufs
    return bufs


def _experts_forward_fp8(self, hidden_states, top_k_index, top_k_weights,
                         x_q=None, x_s=None):
    """Routed experts in one launch, against this rank's fp8 weights.

    `top_k_index`/`top_k_weights` are global ids and the router's weights (the
    routed scale is already folded in), both computed from replicated tensors,
    so every rank agrees on them without a collective. The kernel writes this
    rank's partial; the caller sums the ranks.
    """
    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    dev = flat.device
    if x_q is None:
        x_q, x_s = torch.ops.my_ops.fp8_quant(flat, -1, QUANT_BLOCK, None, None)
    idx = top_k_index.reshape(flat.shape[0], -1).to(torch.int32)
    wts = top_k_weights.reshape(flat.shape[0], -1).to(torch.bfloat16)
    n_local = self.gate_w.shape[0]
    sel_mid, w_mid, gather, mask = _moe_bufs(flat.shape[0], idx.shape[1], n_local, dev)
    out = torch.zeros(flat.shape[0], flat.shape[1], dtype=torch.bfloat16, device=dev)
    torch.ops.my_ops.fused_moe_w8a8_ep(
        out, x_q, x_s,
        None, None,
        self.gate_w, self.up_w, self.down_w,
        self.gate_s, self.up_s, self.down_s,
        idx, wts, self.expert_ids,
        None, sel_mid, w_mid, gather, mask,
        QUANT_BLOCK, n_local, idx.shape[1], True, 8, 4,
        None, None, None, False, self.limit,
    )
    return out


def _experts_forward(self, hidden_states, top_k_index, top_k_weights, x_q=None, x_s=None):
    if getattr(self, "_fp8_ep", False):
        return _experts_forward_fp8(self, hidden_states, top_k_index, top_k_weights,
                                    x_q, x_s)
    # Reference path: expert-parallel, but the routing table is read back to the
    # host and the experts run one at a time.
    final = torch.zeros_like(hidden_states)
    dev = hidden_states.device
    base = self._tp_base
    n_local = self.gate_up_proj.shape[0]
    torch.tpu.synchronize()
    idx_host = top_k_index.detach().cpu().tolist()
    weights_host = top_k_weights.detach().float().cpu()
    per_expert = {}
    for tok, row in enumerate(idx_host):
        for slot, e in enumerate(row):
            e = int(e)
            if base <= e < base + n_local:
                per_expert.setdefault(e - base, []).append((tok, slot))
    for e, pairs in per_expert.items():
        tok_host = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        slot_host = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        tok = tok_host.to(dev)
        rows = hidden_states.index_select(0, tok)
        wgu = self.gate_up_proj[e]
        gu = F.linear(rows, wgu)
        current = self._apply_gate(gu)
        scale = weights_host.index_select(0, tok_host).gather(1, slot_host.unsqueeze(1))
        current = F.linear(current, self.down_proj[e]) * scale.to(dev)
        final.index_add_(0, tok, current.to(final.dtype))
    if _EXP_DEBUG:
        torch.tpu.synchronize()
        amax = lambda t: float(t.detach().float().abs().max().cpu())
        # `w` guards the shard/load pairing: a zero here means this rank's
        # expert rows were never filled, and only the all_reduce hides it.
        print(f"[tp exp r{os.environ.get('RANK', '?')}] base={base} n_local={n_local} "
              f"tokens={len(idx_host)} matched={len(per_expert)} keys={sorted(per_expert)} "
              f"w={amax(self.gate_up_proj[0]):.3g} out={amax(final):.4g}", flush=True)
    return final


def _shared_forward_fp8(sh, flat, x_q, x_s):
    """Shared expert in one `mlp_w8a8` launch, against this rank's fp8 slice."""
    if x_q is None:
        x_q, x_s = torch.ops.my_ops.fp8_quant(flat, -1, QUANT_BLOCK, None, None)
    out = torch.empty(flat.shape, dtype=torch.bfloat16, device=flat.device)
    torch.ops.my_ops.mlp_w8a8(
        out, x_q, x_s,
        sh._fp8_gate_w, sh._fp8_up_w, sh._fp8_down_w,
        sh._fp8_gate_s, sh._fp8_up_s, sh._fp8_down_s,
        QUANT_BLOCK, sh.limit,
    )
    return out


def _moe_forward(self, hidden_states, input_ids=None, x_q=None, x_s=None):
    """Routed (expert-parallel) + shared, one sum across ranks."""
    batch, seq_len, hidden_dim = hidden_states.shape
    flat = hidden_states.view(-1, hidden_dim)
    t0 = time.perf_counter() if patches.SECT_ON else 0.0
    if self.is_hash:
        _, weights, indices = self.gate(hidden_states, input_ids)
    else:
        _, weights, indices = self.gate(hidden_states)
    if patches.SECT_ON:
        t0 = patches._mark("m.gate", t0)
    routed = self.experts(flat, indices, weights, x_q=x_q, x_s=x_s).view(
        batch, seq_len, hidden_dim
    )
    if patches.SECT_ON:
        t0 = patches._mark("m.exp", t0)
    _dbg(f"L{_DBG_LAYER}.routed", routed)
    sh = self.shared_experts
    if os.environ.get("DSV4_SGL_SHARED_OP", "1") != "0" and getattr(sh, "_fp8_shared", False):
        shared = _shared_forward_fp8(sh, flat, x_q, x_s).view(
            batch, seq_len, hidden_dim
        )
    else:
        # `DSV4_SGL_SHARED_OP=0`, or a layer loaded without fp8 slices.
        gate = F.linear(flat, sh.gate_proj.weight).clamp(max=sh.limit)
        up = F.linear(flat, sh.up_proj.weight).clamp(min=-sh.limit, max=sh.limit)
        shared = F.linear(sh.act_fn(gate) * up, sh.down_proj.weight).view(
            batch, seq_len, hidden_dim
        )
    if patches.SECT_ON:
        t0 = patches._mark("m.shared", t0)
    _dbg(f"L{_DBG_LAYER}.shared", shared)
    out = routed + shared
    out = _sum_all_reduce(out)
    if patches.SECT_ON:
        t0 = patches._mark("m.sum", t0)
    _dbg(f"L{_DBG_LAYER}.moe_summed", out)
    return out


def apply():
    hf.DeepseekV4Attention.forward = _attention_forward
    hf.DeepseekV4Experts.forward = _experts_forward
    hf.DeepseekV4SparseMoeBlock.forward = _moe_forward
