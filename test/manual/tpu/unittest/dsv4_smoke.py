"""Run a tiny random DeepSeek-V4 on CPU (reference) and TPU, compare logits.

The goal is to find exactly which parts of the HF reference implementation need a
TPU-specific replacement; the model geometry is small so failures are quick.
"""
import torch
import torch_tpu  # noqa: F401
from transformers import DeepseekV4Config, DeepseekV4ForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_sliding_window_causal_mask

from dsv4_tpu import patches

patches.apply()

DEV = "tpu:0"
torch.tpu.set_device(0)

cfg = DeepseekV4Config(
    num_hidden_layers=2,
    hidden_size=256,
    moe_intermediate_size=128,
    num_attention_heads=8,
    head_dim=64,
    q_lora_rank=64,
    n_routed_experts=8,
    num_experts_per_tok=2,
    o_groups=2,
    o_lora_rank=32,
    index_n_heads=4,
    index_head_dim=32,
    index_topk=8,
    hc_mult=2,
    hc_sinkhorn_iters=3,
    sliding_window=16,
    vocab_size=1024,
    attention_dropout=0.0,
    layer_types=["compressed_sparse_attention", "heavily_compressed_attention"],
    mlp_layer_types=["hash_moe", "moe"],
)

torch.manual_seed(0)
model = DeepseekV4ForCausalLM(cfg).eval().bfloat16()
IDS = torch.tensor([[1, 2, 3, 4, 5, 6]])


def step(model, ids, cache, device):
    """One forward; the additive mask is always built on CPU and moved over."""
    pos = torch.arange(ids.shape[1]).unsqueeze(0) + cache.get_seq_length()
    mask = create_sliding_window_causal_mask(
        config=cfg,
        inputs_embeds=torch.zeros(1, ids.shape[1], cfg.hidden_size),
        attention_mask=None,
        past_key_values=cache,
        position_ids=pos,
    )
    with torch.no_grad():
        out = model(
            ids,
            attention_mask={"sliding_attention": mask.to(device)},
            past_key_values=cache,
            use_cache=True,
        )
    return out


def run(model, device):
    cache = DynamicCache(config=cfg)
    ids = IDS.to(device)
    out = step(model, ids, cache, device)
    logits = [out.logits.float().cpu()]
    nxt = out.logits[0, -1].argmax().view(1, 1).to(device)
    out2 = step(model, nxt, out.past_key_values, device)
    logits.append(out2.logits.float().cpu())
    return logits


cpu_logits = run(model, "cpu")
tpu_model = model.to(DEV)
tpu_logits = run(tpu_model, DEV)

for i, (a, b) in enumerate(zip(cpu_logits, tpu_logits)):
    d = (a - b).abs()
    print(
        f"step {i}: maxabs={d.max().item():.6g} mean={d.mean().item():.6g} "
        f"|ref|={a.abs().mean().item():.4g} cos="
        f"{torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item():.6f}"
    )
    print("  cpu argmax", a[0, -1].argmax().item(), "tpu argmax", b[0, -1].argmax().item())
