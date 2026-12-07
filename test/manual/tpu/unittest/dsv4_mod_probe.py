"""Repeat each patched submodule on fixed input with allocator churn in between."""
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

if what == "hc":
    mod = model.model.layers[0].attn_hc
    x = torch.randn(1, 8, cfg.hc_mult, cfg.hidden_size).bfloat16().to(D)
    f = lambda: mod(x)
elif what == "grouped":
    mod = model.model.layers[0].self_attn.o_a_proj
    x = torch.randn(1, 8, cfg.o_groups * cfg.o_lora_rank).bfloat16().to(D)
    f = lambda: mod(x)
elif what == "experts":
    mod = model.model.layers[0].mlp.experts
    x = torch.randn(8, cfg.hidden_size).bfloat16().to(D)
    idx = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0]]).to(D)
    wts = torch.full((8, 2), 0.5).bfloat16().to(D)
    f = lambda: mod(x, idx, wts)
elif what == "compressor":
    mod = model.model.layers[0].self_attn.compressor
    x = torch.randn(1, 8, cfg.hidden_size).bfloat16().to(D)
    qr = torch.randn(1, 8, cfg.q_lora_rank).bfloat16().to(D)
    pos = torch.arange(8).unsqueeze(0)
    f = lambda: mod(x, qr, pos, DynamicCache(config=cfg), 0)
elif what == "attn":
    mod = model.model.layers[0].self_attn
    x = torch.randn(1, 8, cfg.hidden_size).bfloat16().to(D)
    pos = torch.arange(8).unsqueeze(0)
    pe = {"main": model.model.rotary_emb(x, position_ids=pos, layer_type="main"),
          "compress": model.model.rotary_emb(x, position_ids=pos, layer_type="compress")}
    f = lambda: mod(x, position_embeddings=pe, position_ids=pos, attention_mask=None,
                    past_key_values=DynamicCache(config=cfg))
torch.tpu.synchronize()

ref = None
for i in range(5):
    out = f()
    torch.tpu.synchronize()
    v = out[0] if isinstance(out, tuple) else out
    z = v.float().cpu()
    if ref is None:
        ref = z
        print("ref shape", tuple(z.shape), "max", z.abs().max().item())
    else:
        print(i, "maxdiff", (z - ref).abs().max().item())
    junk = [torch.empty(2_000_000, dtype=torch.bfloat16, device=D) for _ in range(3)]
    del junk
    torch.tpu.synchronize()
