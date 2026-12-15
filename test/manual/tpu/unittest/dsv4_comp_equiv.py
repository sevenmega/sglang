"""The patched compressor forwards must equal the HF reference over a decode run.

The patched CSA/HCA compressors and the indexer take a shortcut on a decode
step that closes no window: no entry is emitted, so the running list is read
off the cache layer instead of being rebuilt from an empty window and
concatenated with a zero-width slice. That shortcut still has to advance every
buffer and leave `entry_count` / `overlap_*` exactly where the slow path does,
so this runs a prefill plus a full window cycle of decode steps against the
unpatched reference and requires identical entries, bias and cache state.

    python3 unittest/dsv4_comp_equiv.py [csa|hca] [prefill] [steps]
"""

import copy
import sys
import types

import torch
import torch_tpu  # noqa: F401  (patches' host staging calls torch.tpu.synchronize)
from transformers.cache_utils import DynamicCache
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

sys.path.insert(0, "/workspace/sglang/test/manual/tpu")
CKPT = "/data/models/DeepSeek-V4-Flash-FP8"
KIND = sys.argv[1] if len(sys.argv) > 1 else "csa"
PREFILL = int(sys.argv[2]) if len(sys.argv) > 2 else 64
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 9
EXTEND = 5
NAMES = (
    "DeepseekV4CSACompressor",
    "DeepseekV4HCACompressor",
    "DeepseekV4Indexer",
    "DeepseekV4IndexerScorer",
)
_ORIG = {n: getattr(hf, n).forward for n in NAMES}
import dsv4_tpu.patches as patches  # noqa: E402

patches.apply()
_PATCHED = {n: getattr(hf, n).forward for n in NAMES}


def _bind(module, table):
    """Bind every patched/reference forward onto the instance, not its class."""
    for sub in module.modules():
        name = type(sub).__name__
        if name in table:
            sub.forward = types.MethodType(table[name], sub)


def _cmp(tag, a, b, step):
    if a is None or b is None:
        if a is not b:
            raise SystemExit(f"step {step} {tag}: one side is None")
        return
    a, b = a.detach().float().cpu(), b.detach().float().cpu()
    if a.shape != b.shape:
        raise SystemExit(f"step {step} {tag}: shape {tuple(a.shape)} vs {tuple(b.shape)}")
    if a.numel():
        # `-inf` on both sides is a match even though their difference is NaN.
        both_inf = torch.isinf(a) & (a == b)
        if ((a != b) & ~both_inf).any():
            diff = (a - b).abs().max().item()
            raise SystemExit(f"step {step} {tag}: maxdiff {diff or 'non-finite'}")
    print(f"  step {step} {tag:18s} {tuple(a.shape)} exact")


def _state(cache, layer_idx):
    layer = cache.layers[layer_idx]
    out = {}
    for d in ("buffer_kv", "buffer_gate", "compressed_kv", "overlap_kv", "overlap_gate"):
        for name, t in getattr(layer, d, {}).items():
            # The decode path holds pending tokens as a list of slices; the
            # state it stands for is their concatenation.
            if isinstance(t, list):
                t = torch.cat(t, dim=1) if t else None
            out[f"{d}.{name}"] = t
    out["entry_count"] = dict(layer.entry_count)
    return out


def main():
    cfg = DeepseekV4Config.from_pretrained(CKPT)
    cfg._attn_implementation_internal = "eager"
    cls = hf.DeepseekV4CSACompressor if KIND == "csa" else hf.DeepseekV4HCACompressor
    torch.manual_seed(0)
    ref = cls(cfg).eval()
    for p in ref.parameters():
        p.data.normal_(0, 0.05)
    got = copy.deepcopy(ref)
    _bind(ref, _ORIG)
    _bind(got, _PATCHED)

    # The reference takes no `need_bias`; its default matches the patched one.
    kw = {}
    # The cache layer class follows the layer type, so run on a real one.
    want = "compressed_sparse_attention" if KIND == "csa" else "heavily_compressed_attention"
    layer_idx = cfg.layer_types.index(want)
    print(f"{KIND} compressor on layer {layer_idx} ({want})")
    torch.manual_seed(1)
    c_ref, c_got = DynamicCache(config=cfg), DynamicCache(config=cfg)
    # A prefill/extend arriving on a cache that still holds decode tokens must
    # fold them back into the buffer first, so run one in the middle and then
    # keep decoding.
    seqs = ([(PREFILL, 0)] + [(1, PREFILL + i) for i in range(STEPS)]
            + [(EXTEND, PREFILL + STEPS)]
            + [(1, PREFILL + STEPS + EXTEND + i) for i in range(3)])
    for seq, past in seqs:
        pos = torch.arange(past, past + seq).unsqueeze(0)
        h = torch.randn(1, seq, cfg.hidden_size)
        q = torch.randn(1, seq, cfg.q_lora_rank)
        a, ab = ref(h, q, pos, c_ref, layer_idx, **kw)
        b, bb = got(h.clone(), q.clone(), pos.clone(), c_got, layer_idx, **kw)
        print(f"{'prefill' if seq > 1 else 'decode'} at {past}, {seq} token(s)")
        _cmp("compressed_kv", a, b, past)
        if bb is None and ab is not None:
            # A null bias means "all entries visible"; the reference spells that
            # out as zeros, so the two are only equivalent if it really is zeros.
            _cmp("bias == zeros", ab, torch.zeros_like(ab), past)
            ab = None
        _cmp("bias", ab, bb, past)
        sa, sb = _state(c_ref, layer_idx), _state(c_got, layer_idx)
        if sa.keys() != sb.keys():
            raise SystemExit(f"step {past}: state keys differ {sa.keys() ^ sb.keys()}")
        for k, v in sa.items():
            if k == "entry_count":
                if v != sb[k]:
                    raise SystemExit(f"step {past} {k}: {v} vs {sb[k]}")
                print(f"  step {past} {k:18s} {v}")
            else:
                _cmp(k, v, sb[k], past)
    print(f"OK: {KIND} patched == reference over {len(seqs)} steps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
