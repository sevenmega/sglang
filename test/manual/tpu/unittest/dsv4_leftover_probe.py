"""Leftover-memory sensitivity per patched module: run A, B, A and compare the A results."""
import sys
import torch
import torch_tpu  # noqa

from dsv4_tpu import patches
from dsv4_smoke_cfg import build_cfg

patches.apply()
from transformers import DeepseekV4ForCausalLM
from transformers.cache_utils import DynamicCache

torch.tpu.set_device(0)
D = "tpu:0"
cfg = build_cfg()
torch.manual_seed(0)
model = DeepseekV4ForCausalLM(cfg).eval().bfloat16().to(D)
torch.tpu.synchronize()
what = sys.argv[1]
S = 8
pos = torch.arange(S).unsqueeze(0)

torch.manual_seed(3)
xa = torch.randn(1, S, cfg.hidden_size).bfloat16().to(D)
xb = (torch.randn(1, S, cfg.hidden_size) * 1.7 - 0.3).bfloat16().to(D)
pe = {k: model.model.rotary_emb(xa, position_ids=pos, layer_type=k) for k in ("main", "compress")}
ha = torch.randn(1, S, cfg.hc_mult, cfg.hidden_size).bfloat16().to(D)
hb = (torch.randn(1, S, cfg.hc_mult, cfg.hidden_size) * 1.7 - 0.3).bfloat16().to(D)

if what == "attn0":
    mod = model.model.layers[0].self_attn
    f = lambda x: mod(x, position_embeddings=pe, position_ids=pos, attention_mask=None,
                      past_key_values=DynamicCache(config=cfg))
elif what == "attn1":
    mod = model.model.layers[1].self_attn
    f = lambda x: mod(x, position_embeddings=pe, position_ids=pos, attention_mask=None,
                      past_key_values=DynamicCache(config=cfg))
elif what == "mlp0":
    mod = model.model.layers[0].mlp
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 747, 443]]).to(D)
    f = lambda x: mod(x, input_ids=ids)
elif what == "mlp1":
    mod = model.model.layers[1].mlp
    f = lambda x: mod(x, input_ids=None)
elif what == "hc0":
    mod = model.model.layers[0].attn_hc
    f = lambda x: mod(x)[2]
elif what == "layer0":
    mod = model.model.layers[0]
    import transformers.masking_utils as mu
    from transformers.cache_utils import DynamicCache as DC
    mask = mu.create_sliding_window_causal_mask(
        config=cfg, inputs_embeds=torch.zeros(1, S, cfg.hidden_size), attention_mask=None,
        past_key_values=DC(config=cfg), position_ids=pos).to(D)
    f = lambda x: mod(x, attention_mask=mask, position_embeddings=pe, position_ids=pos,
                      past_key_values=DC(config=cfg))
elif what == "layer1":
    mod = model.model.layers[1]
    import transformers.masking_utils as mu
    from transformers.cache_utils import DynamicCache as DC
    mask = mu.create_sliding_window_causal_mask(
        config=cfg, inputs_embeds=torch.zeros(1, S, cfg.hidden_size), attention_mask=None,
        past_key_values=DC(config=cfg), position_ids=pos).to(D)
    f = lambda x: mod(x, attention_mask=mask, position_embeddings=pe, position_ids=pos,
                      past_key_values=DC(config=cfg))

if what.startswith("layer") or what.startswith("hc"):
    X, XB = ha, hb
else:
    X, XB = xa, xb


def go(x):
    o = f(x)
    torch.tpu.synchronize()
    v = o[0] if isinstance(o, tuple) else o
    return v.float().cpu()


r = [go(X), go(XB), go(X), go(XB), go(X)]
print(what, "max", r[0].abs().max().item())
for i in (2, 4):
    print(f"  A{i} vs A0 maxdiff {(r[i]-r[0]).abs().max().item():.5g}")
