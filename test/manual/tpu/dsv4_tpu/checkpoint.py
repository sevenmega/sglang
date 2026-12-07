"""Read DeepSeek-V4 weights out of the original (non-HF-naming) checkpoint.

Weight tensors are FP8 e4m3 with one fp32 scale per 128x128 block
(`quantization_config.weight_block_size`), plus a few bf16/fp32 tensors
(norms, `wo_a`, the mHC tables, the routers). Everything is dequantized to
bfloat16 on the host and the block of weights is dropped after upload, so a
43-layer, ~550 GB model can be walked with a few tens of GB of host memory.
"""
import glob
import json
import os
import struct

import torch

from transformers.models.deepseek_v4 import modeling_deepseek_v4 as _hf

STORAGE_DTYPE = {
    "F8_E4M3": torch.float8_e4m3fn,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F16": torch.float16,
    "I64": torch.int64,
    "I32": torch.int32,
}

BLOCK = 128


def dequant_blockwise(weight, scale):
    w = weight.float() * scale.float().repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    return w.to(torch.bfloat16)


class Checkpoint:
    def __init__(self, root):
        self.root = root
        self._index = {}
        self._header_len = {}
        for path in sorted(glob.glob(os.path.join(root, "model-*.safetensors"))):
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(hlen))
            self._header_len[path] = hlen
            for key, info in header.items():
                if key == "__metadata__":
                    continue
                self._index[key] = (path, info["data_offsets"][0], info["data_offsets"][1],
                                    info["dtype"], tuple(info["shape"]))

    def keys(self):
        return self._index.keys()

    def has(self, key):
        return key in self._index

    def raw(self, key):
        path, start, end, dtype, shape = self._index[key]
        with open(path, "rb") as f:
            f.seek(8 + self._header_len[path] + start)
            buf = f.read(end - start)
        return torch.frombuffer(bytearray(buf), dtype=STORAGE_DTYPE[dtype]).reshape(shape)

    def weight(self, key):
        """Tensor for `key`, dequantized to bf16 when it is stored as FP8."""
        w = self.raw(key)
        if w.dtype == torch.float8_e4m3fn:
            scale = self.raw(key[: -len(".weight")] + ".scale")
            w = dequant_blockwise(w, scale)
        return w

    def assign(self, module, name, key):
        tensors = dict(module.named_parameters())
        tensors.update(module.named_buffers())
        target = tensors.get(name)
        value = self.weight(key)
        if target is None:
            raise KeyError(f"{name} not in {type(module).__name__}")
        target.data = value.to(target.dtype).reshape(target.shape)


def load_layer(ck, layer, layer_idx):
    """Copy one decoder layer's weights out of the checkpoint.

    Names are resolved against the submodule that owns them (the checkpoint
    groups the attention, compressor and indexer keys under `attn.*`).
    """
    p = f"layers.{layer_idx}"
    attn, mlp = layer.self_attn, layer.mlp
    attn_map = {
        "q_a_proj.weight": "wq_a.weight",
        "q_a_norm.weight": "q_norm.weight",
        "q_b_proj.weight": "wq_b.weight",
        "kv_proj.weight": "wkv.weight",
        "kv_norm.weight": "kv_norm.weight",
        "o_a_proj.weight": "wo_a.weight",
        "o_b_proj.weight": "wo_b.weight",
        "sinks": "attn_sink",
    }
    for name, ck_name in attn_map.items():
        ck.assign(attn, name, f"{p}.attn.{ck_name}")

    if attn.compressor is not None:
        comp_map = {
            "kv_proj.weight": "wkv.weight",
            "gate_proj.weight": "wgate.weight",
            "kv_norm.weight": "norm.weight",
            "position_bias": "ape",
        }
        for name, ck_name in comp_map.items():
            ck.assign(attn.compressor, name, f"{p}.attn.compressor.{ck_name}")
        if isinstance(attn.compressor, _hf.DeepseekV4CSACompressor):
            ind_map = {
                "kv_proj.weight": "compressor.wkv.weight",
                "gate_proj.weight": "compressor.wgate.weight",
                "kv_norm.weight": "compressor.norm.weight",
                "position_bias": "compressor.ape",
                "q_b_proj.weight": "wq_b.weight",
                "scorer.weights_proj.weight": "weights_proj.weight",
            }
            for name, ck_name in ind_map.items():
                ck.assign(attn.compressor.indexer, name, f"{p}.attn.indexer.{ck_name}")

    layer_map = {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "attn_hc.fn": "hc_attn_fn",
        "attn_hc.base": "hc_attn_base",
        "attn_hc.scale": "hc_attn_scale",
        "ffn_hc.fn": "hc_ffn_fn",
        "ffn_hc.base": "hc_ffn_base",
        "ffn_hc.scale": "hc_ffn_scale",
    }
    for name, ck_name in layer_map.items():
        ck.assign(layer, name, f"{p}.{ck_name}")

    ck.assign(mlp, "gate.weight", f"{p}.ffn.gate.weight")
    if isinstance(mlp.gate, _hf.DeepseekV4HashRouter):
        ck.assign(mlp.gate, "tid2eid", f"{p}.ffn.gate.tid2eid")
    else:
        ck.assign(mlp.gate, "e_score_correction_bias", f"{p}.ffn.gate.bias")
    shared_map = {
        "gate_proj.weight": "w1.weight",
        "up_proj.weight": "w3.weight",
        "down_proj.weight": "w2.weight",
    }
    for name, ck_name in shared_map.items():
        ck.assign(mlp.shared_experts, name, f"{p}.ffn.shared_experts.{ck_name}")

    n_experts = mlp.experts.gate_up_proj.shape[0]
    for e in range(n_experts):
        w1 = ck.weight(f"{p}.ffn.experts.{e}.w1.weight")
        w3 = ck.weight(f"{p}.ffn.experts.{e}.w3.weight")
        mlp.experts.gate_up_proj.data[e] = torch.cat([w1, w3], dim=0).to(torch.bfloat16)
        mlp.experts.down_proj.data[e] = ck.weight(f"{p}.ffn.experts.{e}.w2.weight").to(torch.bfloat16)


def load_global(ck, model):
    ck.assign(model, "model.embed_tokens.weight", "embed.weight")
    ck.assign(model, "lm_head.weight", "head.weight")
    ck.assign(model, "model.norm.weight", "norm.weight")
    ck.assign(model, "model.hc_head.hc_fn", "hc_head_fn")
    ck.assign(model, "model.hc_head.hc_base", "hc_head_base")
    ck.assign(model, "model.hc_head.hc_scale", "hc_head_scale")
