"""Bisect nondeterminism by layer depth: run the model body truncated to k layers twice."""
import sys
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
torch.tpu.synchronize()


def body(k, with_head):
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
    with torch.no_grad():
        for layer in model.model.layers[:k]:
            hs = layer(hs, position_embeddings=pe, position_ids=pos, attention_mask=mask,
                       input_ids=IDS, past_key_values=cache)
        if with_head:
            hs = model.model.norm(model.model.hc_head(hs))
        hs = model.lm_head(hs) if with_head else hs
    torch.tpu.synchronize()
    v = hs.float().cpu()
    del cache, mask, hs, emb, pe
    return v


for k in range(0, len(model.model.layers) + 1):
    for with_head in ([False, True] if k == len(model.model.layers) else [False]):
        a = body(k, with_head)
        patches.release()
        b = body(k, with_head)
        patches.release()
        print(f"k={k} head={int(with_head)} maxdiff={(a-b).abs().max().item():.5g} "
              f"cos={torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item():.6f}",
              flush=True)
