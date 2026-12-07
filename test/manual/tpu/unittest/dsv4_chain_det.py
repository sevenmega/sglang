"""Walk the full model chain manually twice and diff each stage (no hooks)."""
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
IDS = torch.tensor([[1, 2, 3, 4, 5, 6, 747, 443]]).to(D)
S = IDS.shape[1]


def run(tag, keep):
    cache = DynamicCache(config=cfg)
    pos = torch.arange(S).unsqueeze(0)
    mask = create_sliding_window_causal_mask(
        config=cfg, inputs_embeds=torch.zeros(1, S, cfg.hidden_size), attention_mask=None,
        past_key_values=cache, position_ids=pos,
    ).to(D)
    emb = model.model.embed_tokens(IDS)
    hs = emb.unsqueeze(2).expand(-1, -1, cfg.hc_mult, -1).contiguous()
    pe = {
        "main": model.model.rotary_emb(emb, position_ids=pos, layer_type="main"),
        "compress": model.model.rotary_emb(emb, position_ids=pos, layer_type="compress"),
    }
    torch.tpu.synchronize()
    keep[tag + "emb"] = emb.detach().clone()
    for i, layer in enumerate(model.model.layers):
        hs = layer(hs, position_embeddings=pe, position_ids=pos, attention_mask=mask,
                   input_ids=IDS, past_key_values=cache)
        torch.tpu.synchronize()
        keep[f"{tag}layer{i}"] = hs.detach().clone()
    hs = model.model.norm(model.model.hc_head(hs))
    torch.tpu.synchronize()
    torch.tpu.synchronize()
    keep[tag + "norm"] = hs.detach().clone()
    logits = model.lm_head(hs)
    torch.tpu.synchronize()
    keep[tag + "logits"] = logits.detach().clone()
    return logits


k1 = {}
run("a.", k1)
patches.release()
k2 = {}
run("b.", k2)
for name in [x.split(".", 1)[1] for x in k1]:
    a, b = k1["a." + name], k2["b." + name]
    d = (a.float() - b.float()).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0).item()
    print(f"{name:10s} {tuple(a.shape)} maxdiff={d:.5g} cos={cos:.6f} |a|max={a.abs().max().item():.4g}")
