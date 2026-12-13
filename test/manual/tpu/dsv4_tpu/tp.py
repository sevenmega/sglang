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

    exp = mlp.experts
    n_all = exp.gate_up_proj.shape[0]
    per = n_all // world
    base = rank * per
    # Expert `e` belongs at row `e` of the full tensor; `shard_layer` is what
    # narrows it to this rank's rows afterwards.
    for local in range(per):
        e = base + local
        w1 = ck.weight(f"{p}.ffn.experts.{e}.w1.weight")
        w3 = ck.weight(f"{p}.ffn.experts.{e}.w3.weight")
        exp.gate_up_proj.data[e] = torch.cat([w1, w3], dim=0)
        exp.down_proj.data[e] = ck.weight(f"{p}.ffn.experts.{e}.w2.weight")


def shard_layer(layer, cfg, rank, world):
    """Cut the full-size parameters down to this rank's slices and tag the module."""
    a = layer.self_attn
    heads = cfg.num_attention_heads // world
    hd = cfg.head_dim
    a.q_b_proj.weight.data = _rows(a.q_b_proj.weight.data, rank * heads * hd, heads * hd).contiguous()
    a.o_a_proj.weight.data = _rows(a.o_a_proj.weight.data, rank * cfg.o_lora_rank, cfg.o_lora_rank).contiguous()
    a.o_b_proj.weight.data = _cols(a.o_b_proj.weight.data, rank * cfg.o_lora_rank, cfg.o_lora_rank).contiguous()
    a.sinks.data = a.sinks.data.narrow(0, rank * heads, heads).contiguous()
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
    q_residual = self.q_a_norm(self.q_a_proj(hidden_states))
    if patches.SECT_ON:
        t0 = patches._mark("a.q", t0)
    _dbg(f"L{self.layer_idx}.hs_in", hidden_states)
    _dbg(f"L{self.layer_idx}.q_residual", q_residual)
    q = F.linear(q_residual, self.q_b_proj.weight).view(*input_shape, heads, hd).transpose(1, 2)
    q = self.q_b_norm(q)
    if patches.SECT_ON:
        t0 = patches._mark("a.qb", t0)
    q = hf.apply_rotary_pos_emb(q, cos, sin)
    if patches.SECT_ON:
        t0 = patches._mark("a.qrot", t0)

    kv = self.kv_norm(self.kv_proj(hidden_states)).view(*input_shape, 1, hd).transpose(1, 2)
    if patches.SECT_ON:
        t0 = patches._mark("a.kvproj", t0)
    kv = hf.apply_rotary_pos_emb(kv, cos, sin)
    if patches.SECT_ON:
        t0 = patches._mark("a.kvrot", t0)
    _dbg(f"L{self.layer_idx}.q", q)
    _dbg(f"L{self.layer_idx}.kv", kv)
    if past_key_values is not None:
        kv = past_key_values.update(kv, kv, self.layer_idx)[0]
    if patches.SECT_ON:
        t0 = patches._mark("a.cache", t0)

    if self.compressor is not None:
        compressed_kv, block_bias = self.compressor(
            hidden_states, q_residual, position_ids, past_key_values, self.layer_idx
        )
    else:
        compressed_kv, block_bias = None, None

    if patches.SECT_ON:
        t0 = patches._mark("a.compress", t0)
    if isinstance(attention_mask, torch.Tensor):
        # The sliding-window cache returns only its trailing keys, so whenever
        # the window is full the keys are a suffix of the mask's span.
        if kv.shape[2] < attention_mask.shape[-1]:
            attention_mask = attention_mask[..., -kv.shape[2] :]
        if compressed_kv is not None:
            kv = torch.cat([kv, compressed_kv], dim=2)
            if kv.shape[2] > attention_mask.shape[-1]:
                if block_bias is not None:
                    attention_mask = torch.cat(
                        [attention_mask, block_bias.to(attention_mask.dtype)], dim=-1
                    )
                else:
                    attention_mask = F.pad(
                        attention_mask,
                        (0, kv.shape[2] - attention_mask.shape[-1]),
                        value=0.0,
                    )
        elif kv.shape[2] > attention_mask.shape[-1]:
            attention_mask = F.pad(
                attention_mask, (0, kv.shape[2] - attention_mask.shape[-1]), value=0.0
            )

    if patches.SECT_ON:
        t0 = patches._mark("a.mask", t0)
    if os.environ.get("DSV4_SGL_MQA_ATTN", "1") != "0":
        attn_output = _mqa_attention(self, q, kv, attention_mask)
    else:
        attn_output, _ = hf.eager_attention_forward(
            self, q, kv, kv, attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling, sliding_window=self.sliding_window, s_aux=self.sinks,
            **kwargs,
        )
        attn_output = attn_output.transpose(1, 2)
    if patches.SECT_ON:
        t0 = patches._mark("a.eager", t0)
    _dbg(f"L{self.layer_idx}.attn_out_raw", attn_output)
    attn_output = hf.apply_rotary_pos_emb(attn_output, cos, -sin)

    if patches.SECT_ON:
        t0 = patches._mark("a.irot", t0)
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


def _experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Expert-parallel: process only the experts this rank owns."""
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


def _moe_forward(self, hidden_states, input_ids=None):
    """Routed (expert-parallel) + shared (column/row parallel), one sum."""
    batch, seq_len, hidden_dim = hidden_states.shape
    flat = hidden_states.view(-1, hidden_dim)
    if self.is_hash:
        _, weights, indices = self.gate(hidden_states, input_ids)
    else:
        _, weights, indices = self.gate(hidden_states)
    routed = self.experts(flat, indices, weights).view(batch, seq_len, hidden_dim)

    sh = self.shared_experts
    gate = F.linear(flat, sh.gate_proj.weight).clamp(max=sh.limit)
    up = F.linear(flat, sh.up_proj.weight).clamp(min=-sh.limit, max=sh.limit)
    shared = F.linear(sh.act_fn(gate) * up, sh.down_proj.weight).view(batch, seq_len, hidden_dim)

    _dbg(f"L{_DBG_LAYER}.routed", routed)
    _dbg(f"L{_DBG_LAYER}.shared", shared)
    out = routed + shared
    out = _sum_all_reduce(out)
    _dbg(f"L{_DBG_LAYER}.moe_summed", out)
    return out


def apply():
    hf.DeepseekV4Attention.forward = _attention_forward
    hf.DeepseekV4Experts.forward = _experts_forward
    hf.DeepseekV4SparseMoeBlock.forward = _moe_forward
