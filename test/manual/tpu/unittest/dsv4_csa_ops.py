"""Compare the CSA attention internals of one real layer, CPU vs board.

Runs the CPU side first, then walks the same stages on the board one at a time
with a print before each, so a hang names the op that caused it.
"""
import copy
import sys
import time

import torch
import torch_tpu  # noqa

from dsv4_tpu import checkpoint, loader, patches, retain

patches.apply()
from transformers import DeepseekV4Config
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_sliding_window_causal_mask
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf
from transformers.models.deepseek_v4.modeling_deepseek_v4 import apply_rotary_pos_emb, eager_attention_forward

CKPT = "/data/models/DeepSeek-V4-Flash-FP8"
DEV = "tpu:0"
cfg = DeepseekV4Config.from_pretrained(CKPT)
cfg._attn_implementation_internal = "eager"
L = int(sys.argv[1]) if len(sys.argv) > 1 else 2
SEQ = 16


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), 0).item()


def cmp(tag, a, b):
    a, b = a.float().cpu(), b.float().cpu()
    say(f"  {tag:10s} cos={cos(a, b):.6f} maxdiff={(a-b).abs().max().item():.4g} "
        f"max={a.abs().max().item():.4g}")


@torch.no_grad()
def stage_by_stage(attn, x, pe, pos, mask, cache, out):
    """Attention forward keeping the intermediates in `out`."""
    dev = x.device.type
    in_shape = x.shape[:-1]
    hidden_shape = (*in_shape, -1, attn.head_dim)
    c, s = pe[attn.rope_layer_type]
    say(f"  [{dev}] q_a_proj")
    out["q_res"] = attn.q_a_norm(attn.q_a_proj(x))
    say(f"  [{dev}] q_b_proj")
    q = attn.q_b_proj(out["q_res"])
    out["q_lin"] = q
    q = q.view(*hidden_shape)
    out["q_view"] = q
    q = q.transpose(1, 2)
    out["q_tr"] = q
    say(f"  [{dev}] q_b_norm")
    q = attn.q_b_norm(q)
    out["q_norm"] = q
    say(f"  [{dev}] rotary q")
    q = apply_rotary_pos_emb(q.contiguous(), c, s)
    out["q"] = q
    say(f"  [{dev}] kv")
    kv = attn.kv_norm(attn.kv_proj(x)).view(*hidden_shape).transpose(1, 2)
    out["kv_normed"] = kv
    out["kv"] = apply_rotary_pos_emb(kv.contiguous(), c, s)
    out["kv"] = cache.update(out["kv"], out["kv"], attn.layer_idx)[0]
    say(f"  [{dev}] compressor")
    ckv, bias = attn.compressor(x, out["q_res"], pos, cache, attn.layer_idx)
    out["ckv"], out["bias"] = ckv, bias
    say(f"  [{dev}] attention")
    kv_all = torch.cat([out["kv"], ckv], dim=2)
    m = torch.cat([mask, bias.to(mask.dtype)], dim=-1)
    out["out"], _ = eager_attention_forward(attn, q, kv_all, kv_all, m, dropout=0.0,
                                            scaling=attn.scaling,
                                            sliding_window=attn.sliding_window, s_aux=attn.sinks)
    say(f"  [{dev}] attention done")
    return out


torch.manual_seed(0)
say(f"building layer {L}")
layer = hf.DeepseekV4DecoderLayer(cfg, L).eval().bfloat16()
say("loading weights")
checkpoint.load_layer(checkpoint.Checkpoint(CKPT), layer, L)
say("weights loaded, copying for the board")
T = copy.deepcopy(layer)
torch.tpu.set_device(0)
loader.upload(T, DEV)
say("upload done")

torch.manual_seed(7)
hs = (torch.randn(1, SEQ, cfg.hc_mult, cfg.hidden_size) * 0.1).bfloat16()
pos = torch.arange(SEQ).unsqueeze(0)
mask = create_sliding_window_causal_mask(
    config=cfg, inputs_embeds=torch.zeros(1, SEQ, cfg.hidden_size), attention_mask=None,
    past_key_values=DynamicCache(config=cfg), position_ids=pos)
emb = hf.DeepseekV4RotaryEmbedding(cfg).eval()
x0 = torch.zeros(1, SEQ, cfg.hidden_size, dtype=torch.bfloat16)
pe_cpu = {k: emb(x0, position_ids=pos, layer_type=k) for k in ("main", "compress")}

post, comb, collapsed = layer.attn_hc(hs)
x = layer.input_layernorm(collapsed)

say("cpu stages")
a = stage_by_stage(layer.self_attn, x, pe_cpu, pos, mask, DynamicCache(config=cfg), {})
say("cpu stages done")

pe_t = {k: (patches._stage(u, DEV), patches._stage(v, DEV)) for k, (u, v) in pe_cpu.items()}
b = {}
say("tpu stages")
with retain.Guard():
    stage_by_stage(T.self_attn, patches._stage(x, DEV), pe_t, patches._stage(pos, DEV),
                   patches._stage(mask, DEV), DynamicCache(config=cfg), b)
torch.tpu.synchronize()
say("tpu stages done")

for k in ("q_res", "q_lin", "q_view", "q_tr", "q_norm", "q", "kv_normed", "kv", "ckv", "bias", "out"):
    cmp(k, a[k], b[k])

# Attention core, step by step.
kv_c = torch.cat([a["kv"], a["ckv"]], 2)
mm_c = torch.cat([mask, a["bias"].to(mask.dtype)], -1)
w_c = a["q"] @ kv_c.transpose(2, 3) * layer.self_attn.scaling
w_c = w_c + mm_c
p_c = torch.softmax(w_c, -1)
o_c = p_c.to(kv_c.dtype) @ kv_c
with retain.Guard():
    kv_d = torch.cat([b["kv"], b["ckv"]], 2)
    mm_d = torch.cat([patches._stage(mask, DEV), b["bias"].to(mask.dtype)], -1)
    w_d = b["q"] @ kv_d.transpose(2, 3) * layer.self_attn.scaling
    snap = dict(kv=kv_d.float().cpu(), mm=mm_d.float().cpu(), w=w_d.float().cpu())
    w_d = w_d + mm_d
    snap["wb"] = w_d.float().cpu()
    p_d = torch.softmax(w_d, -1)
    snap["p"] = p_d.float().cpu()
    o_d = p_d.to(kv_d.dtype) @ kv_d
    snap["o"] = o_d.float().cpu()
torch.tpu.synchronize()
cmp("att kv", snap["kv"], kv_c)
say(f"att mask min cpu={mm_c.min().item()} tpu={snap['mm'].min().item()}")
cmp("att w", snap["w"], a["q"] @ kv_c.transpose(2, 3) * layer.self_attn.scaling)
cmp("att w+mask", snap["wb"], w_c)
cmp("att p", snap["p"], p_c)
cmp("att o", snap["o"], o_c)
say(f"mask min cpu {mm_c.min().item()}")

for k, v in (("bias", a["bias"]),):
    say(f"{k} cpu {v.float().flatten()[:4].tolist()}")
say(f"bias tpu {b['bias'].float().cpu().flatten()[:4].tolist()}")
