"""Localize layer-2 divergence: compare each submodule's output on CPU vs board."""
import copy

import torch
import torch_tpu  # noqa

from dsv4_tpu import checkpoint, loader, patches, retain

patches.apply()
from transformers import DeepseekV4Config
from transformers.cache_utils import DynamicCache
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf

CKPT = "/data/models/DeepSeek-V4-Flash-FP8"
DEV = "tpu:0"
cfg = DeepseekV4Config.from_pretrained(CKPT)
cfg._attn_implementation_internal = "eager"
L = 2
SEQ = 16


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), 0).item()


def report(tag, a, b):
    print(f"  {tag:16s} cos={cos(a, b):.6f} maxdiff={(a.float()-b.float()).abs().max().item():.4g} "
          f"max={a.float().abs().max().item():.4g}")


torch.manual_seed(0)
layer = hf.DeepseekV4DecoderLayer(cfg, L).eval().bfloat16()
checkpoint.load_layer(checkpoint.Checkpoint(CKPT), layer, L)
T = copy.deepcopy(layer)
torch.tpu.set_device(0)
loader.upload(T, DEV)

torch.manual_seed(7)
hs = (torch.randn(1, SEQ, cfg.hc_mult, cfg.hidden_size) * 0.1).bfloat16()
ids = torch.arange(1, SEQ + 1).reshape(1, SEQ)

# host-side rotary tables (same values feed both sides)
emb = hf.DeepseekV4RotaryEmbedding(cfg).eval()
pos = torch.arange(SEQ).unsqueeze(0)
_x = torch.zeros(1, SEQ, cfg.hidden_size, dtype=torch.bfloat16)
pe_cpu = {k: emb(_x, position_ids=pos, layer_type=k) for k in ("main", "compress")}

with torch.no_grad():
    # --- attn_hc ---
    p_c, c_c, col_c = layer.attn_hc(hs)
    with retain.Guard():
        p_t, c_t, col_t = T.attn_hc(hs.to(DEV))
    torch.tpu.synchronize()
    print("attn_hc")
    report("post", p_c, p_t.float().cpu())
    report("comb", c_c, c_t.float().cpu())
    report("collapsed", col_c, col_t.float().cpu())

    x = layer.input_layernorm(col_c)
    pe = {k: (a.to(DEV), b.to(DEV)) for k, (a, b) in pe_cpu.items()}
    from transformers.masking_utils import create_sliding_window_causal_mask
    mask = create_sliding_window_causal_mask(
        config=cfg, inputs_embeds=torch.zeros(1, SEQ, cfg.hidden_size), attention_mask=None,
        past_key_values=DynamicCache(config=cfg), position_ids=pos)
    common = dict(position_ids=pos, attention_mask=mask)
    kw_cpu = dict(common, position_embeddings=pe_cpu, past_key_values=DynamicCache(config=cfg))
    kw_t = dict(common, position_embeddings=pe, attention_mask=mask.to(DEV),
                past_key_values=DynamicCache(config=cfg))
    o_c, _ = layer.self_attn(x, **dict(kw_cpu, attention_mask=mask))
    with retain.Guard():
        o_t, _ = T.self_attn(x.to(DEV), **kw_t)
    torch.tpu.synchronize()
    print("self_attn")
    report("out", o_c, o_t.float().cpu())

    # --- ffn_hc on the CPU hidden state produced above ---
    hs2 = p_c.to(torch.bfloat16).unsqueeze(-1) * o_c.unsqueeze(-2) + patches._mix_streams(c_c, hs)
    p2_c, c2_c, col2_c = layer.ffn_hc(hs2)
    with retain.Guard():
        p2_t, c2_t, col2_t = T.ffn_hc(hs2.to(DEV))
    torch.tpu.synchronize()
    print("ffn_hc")
    report("post", p2_c, p2_t.float().cpu())
    report("comb", c2_c, c2_t.float().cpu())
    report("collapsed", col2_c, col2_t.float().cpu())

    y = layer.post_attention_layernorm(col2_c)
    m_c = layer.mlp(y, input_ids=ids)
    with retain.Guard():
        m_t = T.mlp(y.to(DEV), input_ids=ids.to(DEV))
    torch.tpu.synchronize()
    print("mlp")
    report("out", m_c, m_t.float().cpu())
