"""Find the first module whose device execution aborts: print name before each call."""
import torch
import torch_tpu  # noqa

from dsv4_tpu import patches
from dsv4_smoke_cfg import build_cfg

patches.apply()
from transformers import DeepseekV4ForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_sliding_window_causal_mask

DEV = "tpu:0"
torch.tpu.set_device(0)
cfg = build_cfg()
torch.manual_seed(0)
model = DeepseekV4ForCausalLM(cfg).eval().bfloat16().to(DEV)
cache = DynamicCache(config=cfg)
ids = torch.tensor([[1, 2, 3, 4, 5, 6]]).to(DEV)
pos = torch.arange(6).unsqueeze(0)
mask = create_sliding_window_causal_mask(
    config=cfg,
    inputs_embeds=torch.zeros(1, 6, cfg.hidden_size),
    attention_mask=None,
    past_key_values=cache,
    position_ids=pos,
).to(DEV)

depth = {"n": 0}


def pre(name):
    def hook(m, args, kwargs):
        depth["n"] += 1
        print("  " * depth["n"] + f"> {name} {type(m).__name__}", flush=True)

    return hook


handles = []
for name, m in model.named_modules():
    if name:
        handles.append(m.register_forward_pre_hook(pre(name), with_kwargs=True))

with torch.no_grad():
    out = model(ids, attention_mask={"sliding_attention": mask}, past_key_values=cache, use_cache=True)
print("DONE", out.logits.shape)
