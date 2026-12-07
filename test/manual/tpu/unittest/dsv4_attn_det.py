"""Run layer-0 attention twice on identical device inputs; compare submodule outputs."""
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
attn = model.model.layers[0].self_attn
S = 6
torch.manual_seed(1)
hs = torch.randn(1, S, cfg.hidden_size).bfloat16().to(D)
torch.tpu.synchronize()


def run():
    caps = {}

    def hk(name):
        def hook(m, a, o):
            v = o[0] if isinstance(o, tuple) else o
            if isinstance(v, torch.Tensor):
                caps[name] = v.detach().clone()

        return hook

    handles = [m.register_forward_hook(hk(n)) for n, m in attn.named_modules() if n]
    pos = torch.arange(S).unsqueeze(0)
    pe = {
        "main": model.model.rotary_emb(hs, position_ids=pos, layer_type="main"),
        "compress": model.model.rotary_emb(hs, position_ids=pos, layer_type="compress"),
    }
    with torch.no_grad():
        out, _ = attn(hs, position_embeddings=pe, position_ids=pos, attention_mask=None, past_key_values=None)
    for h in handles:
        h.remove()
    torch.tpu.synchronize()
    return out, caps


o1, c1 = run()
patches.release()
o2, c2 = run()
print("attn out maxdiff", (o1 - o2).abs().max().item())
for k in c1:
    d = (c1[k] - c2[k]).abs().max().item()
    if d != 0:
        print(f"DIFF {k:20s} {tuple(c1[k].shape)} maxdiff={d:.5g}")
