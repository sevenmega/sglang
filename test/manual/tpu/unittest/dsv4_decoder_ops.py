"""Stage-by-stage comparison of a real decoder layer, CPU vs board."""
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
    say(f"  {tag:22s} cos={cos(a, b):.6f} maxdiff={(a - b).abs().max().item():.4g} "
        f"nan={a.isnan().any().item() or b.isnan().any().item()}")


@torch.no_grad()
def staged(layer, hs, kw, out):
    dtype = hs.dtype
    say("  attn_hc")
    post, comb, collapsed = layer.attn_hc(hs)
    out["post1"], out["comb1"], out["coll"] = post, comb, collapsed
    say("  input_layernorm")
    x = layer.input_layernorm(collapsed)
    out["x"] = x
    say("  self_attn")
    attn_output, _ = layer.self_attn(x, **kw)
    out["attn"] = attn_output
    say("  mix1")
    hs = post.to(dtype).unsqueeze(-1) * attn_output.unsqueeze(-2) + patches._mix_streams(comb, hs)
    out["hs1"] = hs
    say("  ffn_hc")
    post, comb, collapsed = layer.ffn_hc(hs)
    out["post2"], out["comb2"] = post, comb
    say("  post_attention_layernorm")
    x = layer.post_attention_layernorm(collapsed)
    out["x2"] = x
    say("  mlp")
    mlp_output = layer.mlp(x, input_ids=kw.get("input_ids"))
    out["mlp"] = mlp_output
    say("  mix2")
    hs = post.to(dtype).unsqueeze(-1) * mlp_output.unsqueeze(-2) + patches._mix_streams(comb, hs)
    out["hs2"] = hs
    say("  done")
    return hs


torch.manual_seed(0)
say(f"building layer {L}")
layer = hf.DeepseekV4DecoderLayer(cfg, L).eval().bfloat16()
say("loading weights")
checkpoint.load_layer(checkpoint.Checkpoint(CKPT), layer, L)
T = copy.deepcopy(layer)
torch.tpu.set_device(0)
loader.upload(T, DEV)
say("upload done")

torch.manual_seed(7)
hs = (torch.randn(1, SEQ, cfg.hc_mult, cfg.hidden_size) * 0.1).bfloat16()
pos = torch.arange(SEQ).unsqueeze(0)
ids = torch.arange(1, SEQ + 1).reshape(1, SEQ)
mask = create_sliding_window_causal_mask(
    config=cfg, inputs_embeds=torch.zeros(1, SEQ, cfg.hidden_size), attention_mask=None,
    past_key_values=DynamicCache(config=cfg), position_ids=pos)
emb = hf.DeepseekV4RotaryEmbedding(cfg).eval()
x0 = torch.zeros(1, SEQ, cfg.hidden_size, dtype=torch.bfloat16)
pe_cpu = {k: emb(x0, position_ids=pos, layer_type=k) for k in ("main", "compress")}


def kw_for(device):
    stage = (lambda t: t) if device == "cpu" else (lambda t: patches._stage(t, device))
    return dict(position_embeddings={k: (stage(u), stage(v)) for k, (u, v) in pe_cpu.items()},
                position_ids=stage(pos), attention_mask=stage(mask),
                past_key_values=DynamicCache(config=cfg), input_ids=stage(ids))


say("cpu stages")
a = {}
staged(layer, hs, kw_for("cpu"), a)
say("tpu stages")
b = {}
with retain.Guard():
    staged(T, patches._stage(hs, DEV), kw_for(DEV), b)
torch.tpu.synchronize()
say("tpu stages done")

for k in ("post1", "comb1", "coll", "x", "attn", "hs1", "post2", "comb2", "x2", "mlp", "hs2"):
    cmp(k, a[k], b[k])
