"""Full model twice with a device sync around every module: does the race vanish?"""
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
IDS = torch.tensor([[1, 2, 3, 4, 5, 6, 747, 443]]).to(D)
torch.tpu.synchronize()


def forward(caps):
    handles = []

    def hk(name):
        def hook(m, a, o):
            v = o[0] if isinstance(o, tuple) else o
            if isinstance(v, torch.Tensor) and v.numel() and v.dtype.is_floating_point:
                caps[name] = v.detach().clone()

        return hook

    def pre(m, a):
        torch.tpu.synchronize()

    def post(m, a, o):
        torch.tpu.synchronize()

    for name, mm in model.named_modules():
        if name:
            handles.append(mm.register_forward_hook(hk(name)))
            handles.append(mm.register_forward_pre_hook(pre))
            handles.append(mm.register_forward_hook(post))
    cache = DynamicCache(config=cfg)
    pos = torch.arange(IDS.shape[1]).unsqueeze(0)
    mask = create_sliding_window_causal_mask(
        config=cfg, inputs_embeds=torch.zeros(1, IDS.shape[1], cfg.hidden_size),
        attention_mask=None, past_key_values=cache, position_ids=pos,
    ).to(D)
    with torch.no_grad():
        out = model(IDS, attention_mask={"sliding_attention": mask}, past_key_values=cache, use_cache=True)
    for h in handles:
        h.remove()
    torch.tpu.synchronize()
    return out, caps


o1, c1 = forward({})
patches.release()
o2, c2 = forward({})
print("logits cos", torch.nn.functional.cosine_similarity(
    o1.logits.flatten().float(), o2.logits.flatten().float(), dim=0).item())
bad = 0
for k in c1:
    d = (c1[k] - c2[k]).abs().max().item()
    if d != 0:
        bad += 1
        print(f"DIFF {k:60s} {tuple(c1[k].shape)} maxdiff={d:.5g}")
print("diffs:", bad, "of", len(c1))
