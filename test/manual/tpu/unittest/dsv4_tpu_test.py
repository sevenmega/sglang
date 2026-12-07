"""End-to-end check of the tiny DeepSeek-V4 reference on the SG2260E board.

Asserts, for both a prefill and a decode step: matching argmax against CPU,
cosine similarity above a bf16 tolerance, and bit-identical repeats of the same
forward (the allocator-lifetime check -- without `retain.Guard` the repeats drift
and the logits go to garbage).
"""
import copy

import torch
import torch_tpu  # noqa

from dsv4_tpu import loader, patches, retain
from dsv4_smoke_cfg import build_cfg

patches.apply()
from transformers import DeepseekV4ForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_sliding_window_causal_mask

DEV = "tpu:0"
PREFILL = torch.tensor([[1, 2, 3, 4, 5, 6, 747, 443]])
NEXT = torch.tensor([[100]])
COS_PREFILL = 0.99
COS_DECODE = 0.95


def forward(model, ids, cache, device, seq_offset):
    seq = ids.shape[1]
    pos = torch.arange(seq).unsqueeze(0) + seq_offset
    mask = create_sliding_window_causal_mask(
        config=model.config,
        inputs_embeds=torch.zeros(1, seq, model.config.hidden_size),
        attention_mask=None,
        past_key_values=cache,
        position_ids=pos,
    ).to(device)
    with torch.no_grad():
        out = model(ids.to(device), attention_mask={"sliding_attention": mask},
                    past_key_values=cache, use_cache=True)
    if device != "cpu":
        torch.tpu.synchronize()
    return out.logits.float().cpu()


def run_pair():
    torch.manual_seed(0)
    cpu_model = DeepseekV4ForCausalLM(build_cfg()).eval().bfloat16()
    # The config builds several `nn.Parameter(torch.empty(...))` fields
    # (position_bias, tid2eid, the mHC tables), so two instances built from the
    # same seed do not hold the same weights; copy rather than rebuild.
    tpu_model = copy.deepcopy(cpu_model)
    torch.tpu.set_device(0)
    loader.upload(tpu_model, DEV)

    cpu_cache, tpu_cache = DynamicCache(config=build_cfg()), DynamicCache(config=build_cfg())
    with retain.Guard():
        cpu_prefill = forward(cpu_model, PREFILL, cpu_cache, "cpu", 0)
    with retain.Guard():
        tpu_prefill = forward(tpu_model, PREFILL, tpu_cache, DEV, 0)
    with retain.Guard():
        tpu_prefill_again = forward(tpu_model, PREFILL, DynamicCache(config=build_cfg()), DEV, 0)
    with retain.Guard():
        cpu_decode = forward(cpu_model, NEXT, cpu_cache, "cpu", PREFILL.shape[1])
    with retain.Guard():
        tpu_decode = forward(tpu_model, NEXT, tpu_cache, DEV, PREFILL.shape[1])

    def cos(a, b):
        return torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()

    print(f"prefill cos={cos(cpu_prefill, tpu_prefill):.6f} "
          f"argmax {int(cpu_prefill[0, -1].argmax())} vs {int(tpu_prefill[0, -1].argmax())}")
    print(f"decode  cos={cos(cpu_decode, tpu_decode):.6f} "
          f"argmax {int(cpu_decode[0, -1].argmax())} vs {int(tpu_decode[0, -1].argmax())}")
    print(f"repeat  maxdiff={(tpu_prefill - tpu_prefill_again).abs().max().item():.5g}")

    assert cos(cpu_prefill, tpu_prefill) > COS_PREFILL, "prefill diverged"
    assert int(cpu_prefill[0, -1].argmax()) == int(tpu_prefill[0, -1].argmax()), "prefill argmax"
    assert cos(cpu_decode, tpu_decode) > COS_DECODE, "decode diverged"
    assert int(cpu_decode[0, -1].argmax()) == int(tpu_decode[0, -1].argmax()), "decode argmax"
    assert torch.equal(tpu_prefill, tpu_prefill_again), "repeated prefill not bit-identical"
    print("PASS")


if __name__ == "__main__":
    run_pair()
