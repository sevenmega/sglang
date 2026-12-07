"""Host-only: compare the patched forward with the reference forward, both on CPU.

Any difference here is a bug in the patches themselves, independent of the board.
"""
import torch

from dsv4_tpu import patches
from dsv4_smoke_cfg import build_cfg
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_sliding_window_causal_mask

cfg = build_cfg()
torch.manual_seed(0)
model = hf.DeepseekV4ForCausalLM(cfg).eval()
state = {k: v.clone() for k, v in model.state_dict().items()}

REF = {name: getattr(hf, name).forward for name in
       ("DeepseekV4RotaryEmbedding", "DeepseekV4GroupedLinear", "DeepseekV4DecoderLayer",
        "DeepseekV4Experts", "DeepseekV4HyperConnection", "DeepseekV4HyperHead",
        "DeepseekV4IndexerScorer", "DeepseekV4CSACompressor", "DeepseekV4Indexer",
        "DeepseekV4TopKRouter", "DeepseekV4HashRouter")}

ids = torch.tensor([[1, 2, 3, 4, 5, 6, 747, 443]])


def run():
    model.load_state_dict(state)
    pos = torch.arange(ids.shape[1]).unsqueeze(0)
    mask = create_sliding_window_causal_mask(
        config=cfg, inputs_embeds=torch.zeros(1, ids.shape[1], cfg.hidden_size),
        attention_mask=None, past_key_values=DynamicCache(config=cfg), position_ids=pos)
    with torch.no_grad():
        return model(ids, attention_mask={"sliding_attention": mask},
                     past_key_values=DynamicCache(config=cfg)).logits.float()


ref = run()
patches.apply()
pat = run()
for name, fn in REF.items():
    setattr(hf, name, "forward") and setattr(getattr(hf, name), "forward", fn)

print("maxdiff", (ref - pat).abs().max().item(),
      "cos", torch.nn.functional.cosine_similarity(ref.flatten(), pat.flatten(), 0).item(),
      "argmax", int(ref[0, -1].argmax()), int(pat[0, -1].argmax()))
