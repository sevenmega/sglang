"""Probe `apply_rotary_pos_emb` and its parts on the board against the host."""
import torch
import torch_tpu  # noqa

from dsv4_tpu import patches

patches.apply()
torch.tpu.set_device(0)
D = "tpu:0"

from transformers import DeepseekV4Config
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf
from transformers.models.deepseek_v4.modeling_deepseek_v4 import apply_rotary_pos_emb

cfg = DeepseekV4Config.from_pretrained("/data/models/DeepSeek-V4-Flash-FP8")
torch.manual_seed(0)


def cmp(tag, a, ref):
    a, ref = a.float().cpu(), ref.float().cpu()
    print(f"{tag:34s} cos={torch.nn.functional.cosine_similarity(a.flatten(), ref.flatten(), 0).item():.6f} "
          f"maxdiff={(a - ref).abs().max().item():.3e} nan={a.isnan().any().item()}", flush=True)


pos = torch.arange(16).unsqueeze(0)
emb = hf.DeepseekV4RotaryEmbedding(cfg).eval()
q = torch.randn(1, 64, 16, 512).bfloat16()
qd = patches._stage(q, D)

for lt in ("main", "compress"):
    c, s = emb(torch.zeros(1, 16, cfg.hidden_size), position_ids=pos, layer_type=lt)
    cd, sd = patches._stage(c, D), patches._stage(s, D)
    print(f"--- layer_type {lt}: cos {tuple(c.shape)}", flush=True)
    cmp("cos repeat_interleave", cd.repeat_interleave(2, -1), c.repeat_interleave(2, -1))
    ce, se = c.repeat_interleave(2, -1), s.repeat_interleave(2, -1)
    cde, sde = patches._stage(ce, D), patches._stage(se, D)
    cmp("nope slice", qd[..., :-64], q[..., :-64])
    rp = q[..., -64:]
    rpd = qd[..., -64:]
    cmp("rope slice", rpd, rp)
    cmp("rope.float()*cos", rpd.float() * cde.unsqueeze(1), rp.float() * ce.unsqueeze(1))
    cmp("cat back", apply_rotary_pos_emb(qd, cd, sd), apply_rotary_pos_emb(q, c, s))
