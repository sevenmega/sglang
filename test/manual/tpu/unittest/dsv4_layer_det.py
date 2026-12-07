"""Repeat a decoder-layer call on fixed inputs: is one layer alone repeatable?"""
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
S = 8
torch.manual_seed(5)
hs = torch.randn(1, S, cfg.hc_mult, cfg.hidden_size).bfloat16().to(D)
ids = torch.tensor([1, 2, 3, 4, 5, 6, 747, 443])
pos = torch.arange(S).unsqueeze(0)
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


def call(li):
    out = model.model.layers[li](
        hs, attention_mask=mask, position_embeddings=pe,
        position_ids=pos, past_key_values=DynamicCache(config=cfg), input_ids=ids.to(D),
    )
    torch.tpu.synchronize()
    return out.detach().clone() if isinstance(out, torch.Tensor) else out[0].detach().clone()


for li in (0, 1):
    a = call(li)
    patches.release()
    b = call(li)
    print(f"layer {li} repeat maxdiff {(a - b).abs().max().item():.5g}")
