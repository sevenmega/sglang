"""Per-submodule CPU vs TPU comparison for a decode step (after a prefill)."""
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
model = DeepseekV4ForCausalLM(cfg).eval().bfloat16()
IDS = torch.tensor([[1, 2, 3, 4, 5, 6, 747, 443]])

NAMES = [
    "model.layers.0",
    "model.layers.0.self_attn",
    "model.layers.0.self_attn.q_b_proj",
    "model.layers.0.self_attn.kv_proj",
    "model.layers.0.self_attn.compressor",
    "model.layers.0.mlp",
    "model.layers.1",
    "model.layers.0.self_attn.compressor.indexer",
    "model.layers.1.self_attn",
    "model.layers.1.self_attn.compressor",
    "model.layers.1.mlp",
    "model.norm",
]
mods = dict(model.named_modules())


def step(model, ids, cache, device, caps=None):
    pos = torch.arange(ids.shape[1]).unsqueeze(0) + cache.get_seq_length()
    mask = create_sliding_window_causal_mask(
        config=cfg,
        inputs_embeds=torch.zeros(1, ids.shape[1], cfg.hidden_size),
        attention_mask=None,
        past_key_values=cache,
        position_ids=pos,
    ).to(device)
    handles = []
    if caps is not None:
        for n in NAMES:

            def hook(m, a, o, n=n):
                torch.tpu.synchronize()
                v = o[0] if isinstance(o, tuple) else o
                caps[n] = v.detach().float().cpu()

            handles.append(mods[n].register_forward_hook(hook))
    with torch.no_grad():
        out = model(
            ids,
            attention_mask={"sliding_attention": mask},
            past_key_values=cache,
            use_cache=True,
        )
    for h in handles:
        h.remove()
    return out


def runall(device):
    m = model.to(device)
    cache = DynamicCache(config=cfg)
    out = step(m, IDS.to(device), cache, device)
    caps = {}
    out2 = step(m, IDS.to(device), DynamicCache(config=cfg), device, caps)
    return out.logits.float().cpu(), out2.logits.float().cpu(), caps, 0


c0, c1, caps_cpu, tok = runall("cpu")
t0, t1, caps_tpu, tok_t = runall(DEV)
print(f"prefill cos={torch.nn.functional.cosine_similarity(c0.flatten(), t0.flatten(), dim=0).item():.6f} argmax {c0[0,-1].argmax().item()} vs {t0[0,-1].argmax().item()}")
print(f"decode  cos={torch.nn.functional.cosine_similarity(c1.flatten(), t1.flatten(), dim=0).item():.6f} argmax {c1[0,-1].argmax().item()} vs {t1[0,-1].argmax().item()} tok={tok}/{tok_t}")
for n in NAMES:
    a, b = caps_cpu[n], caps_tpu[n]
    if a.numel() == 0:
        print(f"{n:52s} EMPTY ref {tuple(a.shape)} tpu {tuple(b.shape)}")
        continue
    d = (a - b).abs()
    cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    print(f"{n:52s} shape={tuple(a.shape)} maxabs={d.max().item():.5g} cos={cos:.6f} "
          f"nan={int(torch.isnan(b).sum())} inf={int(torch.isinf(b).sum())} |ref|={a.abs().mean().item():.4g}")

