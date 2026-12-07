"""Layer 0 called twice with layer 1 work in between; capture submodule outputs to host."""
import torch
import torch_tpu  # noqa

from dsv4_tpu import patches
from dsv4_smoke_cfg import build_cfg

patches.apply()
from transformers import DeepseekV4ForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_sliding_window_causal_mask

torch.tpu.set_device(0)
D = "tpu:0"
cfg = build_cfg()
torch.manual_seed(0)
model = DeepseekV4ForCausalLM(cfg).eval().bfloat16().to(D)
torch.tpu.synchronize()
IDS = torch.tensor([1, 2, 3, 4, 5, 6, 747, 443])
S = 8
pos = torch.arange(S).unsqueeze(0)
import os
if os.environ.get("EMBIN"):
    emb = model.model.embed_tokens(IDS.view(1, -1).to(D))
    hs = emb.unsqueeze(2).expand(-1, -1, cfg.hc_mult, -1).contiguous()
else:
    torch.manual_seed(5)
    hs = torch.randn(1, S, cfg.hc_mult, cfg.hidden_size).bfloat16().to(D)
pe = {
    "main": model.model.rotary_emb(hs, position_ids=pos, layer_type="main"),
    "compress": model.model.rotary_emb(hs, position_ids=pos, layer_type="compress"),
}
cache = DynamicCache(config=cfg)
mask = create_sliding_window_causal_mask(
    config=cfg, inputs_embeds=torch.zeros(1, S, cfg.hidden_size), attention_mask=None,
    past_key_values=cache, position_ids=pos,
).to(D)
torch.tpu.synchronize()
layer = model.model.layers
NAMES = [n for n, _ in layer[0].named_modules() if n]


def call(li, caps=None):
    handles = []
    if caps is not None:
        for n in NAMES:

            def hook(m, a, o, n=n):
                v = o[0] if isinstance(o, tuple) else o
                if isinstance(v, torch.Tensor):
                    torch.tpu.synchronize()
                    caps[n] = v.float().cpu()

            handles.append(dict(layer[li].named_modules())[n].register_forward_hook(hook))
    out = layer[li](hs, attention_mask=mask, position_embeddings=pe, position_ids=pos,
                    past_key_values=DynamicCache(config=cfg), input_ids=IDS.view(1, -1).to(D))
    torch.tpu.synchronize()
    for h in handles:
        h.remove()
    return out.float().cpu()


c1 = {}
a = call(0, c1)
call(1)
patches.release()
c2 = {}
b = call(0, c2)
print("layer0 out maxdiff", (a - b).abs().max().item())
for n in NAMES:
    if n not in c1 or n not in c2: continue
    d = (c1[n] - c2[n]).abs().max().item()
    if d != 0:
        print(f"DIFF {n:24s} {tuple(c1[n].shape)} maxdiff={d:.5g} |ref|max={c1[n].abs().max().item():.4g}")
