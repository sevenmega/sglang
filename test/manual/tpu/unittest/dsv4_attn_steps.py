"""Step through one DSV4 attention block on device, syncing after each stage."""
import torch
import torch_tpu  # noqa

from dsv4_tpu import patches
from dsv4_smoke_cfg import build_cfg

patches.apply()
from transformers import DeepseekV4ForCausalLM

torch.tpu.set_device(0)
D = "tpu:0"
cfg = build_cfg()
torch.manual_seed(0)
model = DeepseekV4ForCausalLM(cfg).eval().bfloat16()
attn = model.model.layers[0].self_attn.to(D)
S = 6
hs = torch.randn(1, S, cfg.hidden_size).bfloat16().to(D)
pos = torch.arange(S).unsqueeze(0)
cos, sin = model.model.rotary_emb(torch.zeros(1, S, cfg.hidden_size).bfloat16().to(D), position_ids=pos, layer_type=attn.rope_layer_type)
torch.tpu.synchronize()
print("rope ok", cos.shape, flush=True)


def step(name, fn):
    out = fn()
    torch.tpu.synchronize()
    print("ok", name, tuple(out.shape) if isinstance(out, torch.Tensor) else out, flush=True)
    return out


qr = step("q_a_proj", lambda: attn.q_a_proj(hs))
qr = step("q_a_norm", lambda: attn.q_a_norm(qr))
q = step("q_b_proj", lambda: attn.q_b_proj(qr).view(1, S, -1, cfg.head_dim).transpose(1, 2))
q = step("q_b_norm", lambda: attn.q_b_norm(q))
q = step("q_rope", lambda: model.model.layers[0].self_attn.__class__ and patches.hf.apply_rotary_pos_emb(q, cos, sin))
kv = step("kv_proj", lambda: attn.kv_norm(attn.kv_proj(hs)).view(1, S, -1, cfg.head_dim).transpose(1, 2))
kv = step("kv_rope", lambda: patches.hf.apply_rotary_pos_emb(kv, cos, sin))
comp, bias = step("compressor", lambda: attn.compressor(hs, qr, pos, None, 0))
print("bias", None if bias is None else bias.shape)
kvfull = step("cat", lambda: torch.cat([kv, comp], dim=2))
mask = torch.zeros(1, 1, S, kvfull.shape[2]).to(D)
score = step("scores", lambda: torch.matmul(q, kvfull.transpose(2, 3)) * attn.scaling)
logits = step("sinks_cat", lambda: torch.cat([score, attn.sinks.reshape(1, -1, 1, 1).expand(score.shape[0], -1, score.shape[-2], -1)], dim=-1))
logits = step("clamp", lambda: logits - logits.max(dim=-1, keepdim=True).values)
probs = step("softmax", lambda: torch.softmax(logits, dim=-1, dtype=logits.dtype))
scores = step("drop_sink", lambda: probs[..., :-1].to(kvfull.dtype))
o = step("attn_out", lambda: torch.matmul(scores, kvfull).transpose(1, 2).contiguous())
o = step("inv_rope", lambda: patches.hf.apply_rotary_pos_emb(o, cos, -sin).transpose(1, 2))
g = step("reshape_groups", lambda: o.reshape(1, S, cfg.o_groups, -1))
g = step("o_a_proj", lambda: attn.o_a_proj(g).flatten(2))
out = step("o_b_proj", lambda: attn.o_b_proj(g))
print("all attention stages ok")
