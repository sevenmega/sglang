"""Capture the attention function's operands on CPU and TPU for the decode step."""
import torch
import torch.nn.functional as F
import torch_tpu  # noqa

from dsv4_tpu import patches
from dsv4_smoke_cfg import build_cfg

patches.apply()
from transformers import DeepseekV4ForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_sliding_window_causal_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

DEV = "tpu:0"
torch.tpu.set_device(0)
cfg = build_cfg()
mask_cfg = build_cfg()
mask_cfg._attn_implementation_internal = "eager"
torch.manual_seed(0)
model = DeepseekV4ForCausalLM(cfg).eval().bfloat16()
cfg._attn_implementation = "dbg"
model.config._attn_implementation = "dbg"
IDS = torch.tensor([[1, 2, 3, 4, 5, 6]])
CAPS = {}


def dbg_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if module.layer_idx == 1:
        CAPS["q"] = query.detach().float().cpu()
        CAPS["k"] = key.detach().float().cpu()
        CAPS["v"] = value.detach().float().cpu()
        CAPS["mask"] = None if attention_mask is None else attention_mask.detach().float().cpu()
        CAPS["sinks"] = module.sinks.detach().float().cpu()
    key_states = module.__class__ and key
    k = key.repeat_interleave(module.num_key_value_groups, dim=1) if key.shape[1] != module.num_heads else key
    v = k
    CAPS["k_rep_max"] = k.detach().float().abs().max().cpu()
    attn_weights = torch.matmul(query, k.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    sinks = module.sinks.reshape(1, -1, 1, 1).expand(query.shape[0], -1, query.shape[-2], -1)
    combined = torch.cat([attn_weights, sinks.to(attn_weights.dtype)], dim=-1)
    combined = combined - combined.max(dim=-1, keepdim=True).values
    probs = F.softmax(combined, dim=-1, dtype=combined.dtype)
    scores = probs[..., :-1]
    if module.layer_idx == 1:
        CAPS["scores"] = scores.detach().float().cpu()
    attn_output = torch.matmul(scores.to(v.dtype), v)
    return attn_output.transpose(1, 2).contiguous(), scores


ALL_ATTENTION_FUNCTIONS.register("dbg", dbg_attention)


def run(device):
    CAPS.clear()
    print("=== run on", device, flush=True)
    m = model.to(device)
    cache = DynamicCache(config=cfg)
    for step_i, inp in enumerate((IDS.to(device), torch.tensor([[747]]).to(device))):
        pos = torch.arange(inp.shape[1]).unsqueeze(0) + cache.get_seq_length()
        mask = create_sliding_window_causal_mask(
            config=mask_cfg, inputs_embeds=torch.zeros(1, inp.shape[1], cfg.hidden_size),
            attention_mask=None, past_key_values=cache, position_ids=pos,
        )
        print("step", step_i, device, "mask", None if mask is None else tuple(mask.shape), flush=True)
        mask = mask.to(device)
        with torch.no_grad():
            out = m(inp, attention_mask={"sliding_attention": mask}, past_key_values=cache, use_cache=True)
    return dict(CAPS), out.logits.float().cpu()


c, lc = run("cpu")
t, lt = run(DEV)
for k in c:
    a, b = c[k], t[k]
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        print(k, a if not isinstance(a, torch.Tensor) else tuple(a.shape))
        continue
    d = (a - b).abs()
    print(f"{k:10s} shape={tuple(a.shape)} vs {tuple(b.shape)} maxabs={d.max().item():.5g} "
          f"|ref|max={a.abs().max().item():.4g} |tpu|max={b.abs().max().item():.4g}")
print("logits cos", torch.nn.functional.cosine_similarity(lc.flatten(), lt.flatten(), dim=0).item())
