"""Do the backend's RMSNorm and rotary handle non-contiguous inputs?"""
import copy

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


norm = hf.DeepseekV4RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps).eval().bfloat16()
nd = copy.deepcopy(norm).to(D)
with torch.no_grad():
    nd.weight.copy_(norm.weight.data.to(D))
    x = torch.randn(1, 16, 64, 512).bfloat16()
    cmp("norm contiguous", nd(patches._stage(x, D)), norm(x))
    xt = patches._stage(x.transpose(1, 2).contiguous().transpose(1, 2), D)  # strided view
    print("strided?", xt.is_contiguous(), x.transpose(1, 2).is_contiguous(), flush=True)
    cmp("norm strided", nd(xt), norm(x.transpose(1, 2).contiguous().transpose(1, 2)))

    # exact layer-2 layout: [1, 64, 16, 512] produced by view+transpose
    lin = torch.nn.Linear(64 * 512, 64 * 512, bias=False).to(torch.bfloat16)
    lind = copy.deepcopy(lin).to(D)
    lind.weight.copy_(patches._stage(lin.weight.data, D))
    a = torch.randn(1, 16, 64 * 512).bfloat16()
    ad = patches._stage(a, D)
    y = lin(a).view(1, 16, 64, 512).transpose(1, 2)
    yd = lind(ad).view(1, 16, 64, 512).transpose(1, 2)
    print("y strided?", y.is_contiguous(), flush=True)
    cmp("pc view+transpose", yd, y)
    cmp("norm after trans", nd(yd), norm(y))
    cmp("norm after trans .contig", nd(yd.contiguous()), norm(y.contiguous()))

    pos = torch.arange(16).unsqueeze(0)
    emb = hf.DeepseekV4RotaryEmbedding(cfg).eval()
    c, s = emb(torch.zeros(1, 16, cfg.hidden_size), position_ids=pos, layer_type="compress")
    cd, sd = patches._stage(c, D), patches._stage(s, D)
    yy = yd.contiguous()
    yyd = patches._stage(yy, D)
    cmp("rotary contiguous", apply_rotary_pos_emb(yyd, cd, sd), apply_rotary_pos_emb(yy, c, s))
    cmp("rotary strided", apply_rotary_pos_emb(yd, cd, sd), apply_rotary_pos_emb(y, c, s))
    cmp("rotary strided .contig in", apply_rotary_pos_emb(yd.contiguous(), cd, sd),
        apply_rotary_pos_emb(y, c, s))
