"""TPU-safe replacements for the parts of the HF DeepSeek-V4 reference that the
SG2260E backend cannot execute as written.

Everything here keeps the reference *math*; only the lowering changes. The
patterns that force a replacement, all measured on the board:

* `scatter_` and `one_hot` are not implemented / need an int64 the backend does
  not have;
* `torch.sort` sorts descending, so ordering-dependent code cannot use it;
* every matmul with ndim >= 3 returns garbage (any batch shape, either operand
  order, no abort) and fp32 matmul returns all-NaN (2-D included, `F.linear`
  too), so matmuls are reduced to bf16 2-D ones by `_fix_matmul`;
* mixing dtypes in add/sub/mul/div returns garbage (`fp32 * bf16` off by 1e1,
  `fp16 * bf16` peaks at 1e38), so pairs are promoted first by `_fix_promote`;
* `softmax(x, dim=k)` ignores `k` and normalizes the LAST axis instead, for any
  tensor and any dtype (`dim=-1` is exact). The compressor gate softmaxes over
  dim=2 of [B, window, 2*rate, head_dim], so every compressed KV came out wrong.
* `pow` and `square` return 0 for every negative base (`(-3.0).pow(2) == 0`),
  so each RMSNorm's variance came out short and the normed tensors were scaled
  by the wrong per-row factor.
* `torch.stack` of 32+ device tensors mixes up the copies and 64 crashes; batch
  assembly uses a preallocated buffer instead.
"""
import os
import time

import torch
import torch.nn.functional as F
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf

# Host->device copies on this backend are asynchronous and the device tensor does
# not keep its host source alive: if the CPU staging tensor is freed before the
# DMA completes the device reads freed memory. Observed as run-to-run-changing
# garbage (cos 0.99 vs 0.03 for identical prefills). Every host tensor handed to
# a device copy is registered here and released only after `release()` (called
# after a synchronize) or at process exit.
_KEEPALIVE = []

# Copies are also not reliably ordered against compute: a copy issued on the copy
# path and a kernel reading the destination can race, so the kernel sees the
# previous contents of the buffer. For the tiny host-staged tensors here we copy
# and wait.
_SYNC_STAGE = os.environ.get("DSV4_SYNC_STAGE", "1") == "1"


def _stage(host_tensor, device):
    _KEEPALIVE.append(host_tensor)
    out = host_tensor.to(device)
    if _SYNC_STAGE:
        torch.tpu.synchronize()
    return out


def release():
    _KEEPALIVE.clear()


# A decode step feeds one token, so a compressor window closes on one step in
# `compress_rate` (4 for CSA, 128 for HCA) and the rest have nothing to
# compute. Holding the pending projections as a list of the caller's slices
# keeps those steps free of device work; the list is folded back into one
# tensor when the window closes, and every `_PENDING_MAX` tokens to bound the
# number of tensors a partly-filled buffer pins.
_PENDING_MAX = 8


def _comp_hold():
    """Whether decode holds pending window tokens instead of concatenating."""
    return os.environ.get("DSV4_SGL_COMP_HOLD", "1") != "0"


def _flush_pending(cache_layer):
    """Fold pending decode slices into tensors before a prefill touches them."""
    for field in ("buffer_kv", "buffer_gate"):
        bufs = getattr(cache_layer, field)
        for name, held in bufs.items():
            if isinstance(held, list):
                bufs[name] = torch.cat(held, dim=1) if held else None


def _hold_decode_token(cache_layer, name, kv, gate, rate):
    """Hold one token's `(kv, gate)`; True while its window is still open.

    Returns False on the token that completes a window, with the buffer left
    cleared and the window handed back by `_take_window`.
    """
    held_kv = cache_layer.buffer_kv[name]
    held_gate = cache_layer.buffer_gate[name]
    if not isinstance(held_kv, list):
        # `store_compression_weights` leaves a zero-width view behind rather
        # than None when a whole window was consumed, so treat that as empty.
        held_kv = [] if held_kv is None or held_kv.shape[1] == 0 else [held_kv]
        held_gate = [] if held_gate is None or held_gate.shape[1] == 0 else [held_gate]
    held_kv.append(kv)
    held_gate.append(gate)
    # Count rows, not tensors: a compacted list is one entry for several tokens.
    if sum(t.shape[1] for t in held_kv) >= rate:
        cache_layer.buffer_kv[name] = torch.cat(held_kv, dim=1)
        cache_layer.buffer_gate[name] = torch.cat(held_gate, dim=1)
        return False
    if len(held_kv) > _PENDING_MAX:
        held_kv, held_gate = [torch.cat(held_kv, dim=1)], [torch.cat(held_gate, dim=1)]
    cache_layer.buffer_kv[name], cache_layer.buffer_gate[name] = held_kv, held_gate
    return True


def _take_window(cache_layer, name):
    """Pop the completed window, leaving the empty view `store_compression_weights` would."""
    chunk_kv, chunk_gate = cache_layer.buffer_kv[name], cache_layer.buffer_gate[name]
    cache_layer.buffer_kv[name] = chunk_kv[:, chunk_kv.shape[1] :]
    cache_layer.buffer_gate[name] = chunk_gate[:, chunk_gate.shape[1] :]
    return chunk_kv, chunk_gate


# Fused window build on the device: one op does the softmax-gated slot sum,
# RMSNorm, interleaved RoPE and overlap-state update for the CSA compressor
# and the indexer. `DSV4_SGL_WIN_OP=0` restores the per-op torch build;
# anything the op does not cover (CPU tensors, other rates/widths, a rotary
# without the 32-wide compress table) falls back to it.
_WIN_ROPE_TABLES = {}


def _win_rope_tables(rotary_emb, layer_type, rows, device):
    """cos/sin rows [rows, 64] bf16 laid out [c0..c31, c0..c31] for the op."""
    ck = getattr(rotary_emb, "_dsv4_win_key", None)
    if ck is None or ck[0] != layer_type:
        inv_buf = getattr(rotary_emb, f"{layer_type}_inv_freq", None)
        if inv_buf is None or inv_buf.numel() != 32:
            return None
        scaling = float(getattr(rotary_emb, f"{layer_type}_attention_scaling", 1.0))
        inv = inv_buf.detach().float().cpu()
        key = (str(device), layer_type, inv.numpy().tobytes(), scaling)
        rotary_emb._dsv4_win_key = (layer_type, key)
    else:
        key = ck[1]
    ent = _WIN_ROPE_TABLES.get(key)
    if ent is not None and ent[0].shape[0] >= rows:
        return ent
    cap = 64
    while cap < rows:
        cap *= 2
    pos = torch.arange(cap, dtype=torch.float32)
    freqs = (inv[None, :, None] * pos[None, None, :]).transpose(1, 2)
    cos = (freqs.cos() * scaling).to(torch.bfloat16)
    sin = (freqs.sin() * scaling).to(torch.bfloat16)
    cos_tab = _stage(torch.cat([cos, cos], dim=-1).squeeze(0).contiguous(), device)
    sin_tab = _stage(torch.cat([sin, sin], dim=-1).squeeze(0).contiguous(), device)
    ent = (cos_tab, sin_tab)
    _WIN_ROPE_TABLES[key] = ent
    return ent


def _win_build_tpu(module, cache_layer, name, chunk_kv, chunk_gate, first_window_position):
    """Fused window build for one CSA compressor/indexer call, or None to fall back.

    Returns the compressed entries [B, n_windows, D] and updates the cache's
    overlap state with the same entries the reference build would store.
    """
    if os.environ.get("DSV4_SGL_WIN_OP", "1") == "0":
        return None
    if chunk_kv.device.type not in ("tpu", "privateuseone"):
        return None
    head_dim = module.head_dim
    rate = module.compress_rate
    if (rate != 4 or head_dim not in (512, 128)
            or chunk_kv.dtype != torch.bfloat16 or chunk_kv.shape[2] != 2 * head_dim):
        return None
    op = getattr(torch.ops.my_ops, "dsv4_win_build", None)
    if op is None:
        return None
    bias = module.position_bias
    if bias.shape != (rate, 2 * head_dim) or bias.dtype != torch.bfloat16:
        return None
    gamma = module.kv_norm.weight
    if gamma.dtype != torch.bfloat16 or gamma.numel() != head_dim:
        return None
    n_windows = chunk_kv.shape[1] // rate
    rows = int(first_window_position) + n_windows * rate + 1
    tables = _win_rope_tables(module.rotary_emb, module.rope_layer_type, rows, chunk_kv.device)
    if tables is None:
        return None
    prior_kv = prior_gate = None
    overlap = getattr(cache_layer, "overlap_kv", None) if cache_layer is not None else None
    if overlap is not None:
        prior_kv, prior_gate = overlap[name], cache_layer.overlap_gate[name]
        if prior_kv is not None:
            prior_kv, prior_gate = prior_kv.contiguous(), prior_gate.contiguous()
    cos_tab, sin_tab = tables
    out, ov_kv, ov_gate = op(
        chunk_kv.contiguous(), chunk_gate.contiguous(), bias,
        prior_kv, prior_gate, gamma, cos_tab, sin_tab,
        int(first_window_position), float(module.kv_norm.variance_epsilon),
    )
    if overlap is not None:
        overlap[name] = ov_kv
        cache_layer.overlap_gate[name] = ov_gate
    return out


def _fix_softmax(original):
    """Normalize over the requested axis; the backend always uses the last one.

    Measured on the board: `softmax(x, dim=2)` on a 4-D tensor returns the
    last-axis softmax (maxdiff 0.88 against the host), finite or with `-inf`
    entries, fp32 or native dtype. Moving the requested axis last and calling
    the backend's (exact) `dim=-1` path gives 1.5e-7.
    """

    def softmax(input, dim=None, *args, **kwargs):
        if isinstance(input, torch.Tensor) and input.device.type in ("tpu", "privateuseone") and dim is not None:
            ndim = input.dim()
            axis = dim % ndim
            if axis != ndim - 1:
                moved = input.transpose(axis, -1).contiguous()
                out = original(moved, ndim - 1, *args, **kwargs)
                return out.transpose(axis, -1).contiguous()
        return original(input, dim, *args, **kwargs)

    return softmax


def _rotary_forward(self, x, position_ids, layer_type=None):
    # The reference runs `inv_freq @ position_ids`, a (1, rope/2) x (1, S) matmul
    # whose K=1 crashes the device matmul. It is tiny, so evaluate on the host.
    inv_freq = getattr(self, f"{layer_type}_inv_freq").float().cpu()
    scaling = getattr(self, f"{layer_type}_attention_scaling")
    pid = position_ids.detach().float().cpu()
    freqs = (inv_freq[None, :, None] * pid[:, None, :]).transpose(1, 2)
    cos = _stage((freqs.cos() * scaling).to(x.dtype), x.device)
    sin = _stage((freqs.sin() * scaling).to(x.dtype), x.device)
    return cos, sin


# Saved before `apply()` swaps the module attribute: the patched forward takes
# the quantized-activation handoff that only the TP path consumes.
hf_moe_forward = hf.DeepseekV4SparseMoeBlock.forward


def _moe_forward(self, hidden_states, input_ids=None, x_q=None, x_s=None):
    return hf_moe_forward(self, hidden_states, input_ids=input_ids)


def _grouped_linear_forward(self, x):
    input_shape = x.shape[:-2]
    hidden_dim = x.shape[-1]
    # The reference does one `bmm`; on device a per-group 2-D matmul against a
    # pre-transposed contiguous weight is the reliable form (fp32 transposed
    # operands assert, and batching G=8 groups trips the same path).
    wt = getattr(self, "_tpu_wt", None)
    if wt is None or wt.dtype != self.weight.dtype or wt.device != self.weight.device:
        wt = self.weight.view(self.n_groups, -1, hidden_dim).transpose(1, 2).contiguous()
        self._tpu_wt = wt
    xg = x.reshape(-1, self.n_groups, hidden_dim)
    y = torch.stack([xg[:, g] @ wt[g] for g in range(self.n_groups)], dim=1)
    return y.reshape(*input_shape, self.n_groups, -1)


def _mix_streams(comb, hidden_states):
    # `comb.T @ hidden_states` over the hc_mult stream axis (hc_mult is 2..8, so a
    # matmul here is a tiny-K contraction that either aborts or reads
    # uninitialized memory on device). Broadcasting the multiply is exact and
    # stable for every hc_mult.
    dtype = hidden_states.dtype
    ct = comb.to(dtype).transpose(-1, -2).unsqueeze(-1)
    return (ct * hidden_states.unsqueeze(-3)).sum(-2)


def _mix_post(post, comb, branch_output, hidden_states):
    """`post[j]*x[h] + sum_c comb[c][j]*hidden[c][h]` in one launch, or None.

    That is `my_ops.mhc_post`'s contract exactly. The op accumulates in fp32
    where the broadcast chain (`post * x + _mix_streams`) multiplies and sums in
    bf16, so results can differ by a few bf16 ulps. `DSV4_SGL_MIX_OP=0`
    restores the broadcast chain; hc_mult other than 4 and CPU tensors fall
    back on their own.
    """
    if os.environ.get("DSV4_SGL_MIX_OP", "1") == "0":
        return None
    if hidden_states.device.type not in ("tpu", "privateuseone"):
        return None
    hc = hidden_states.shape[-2]
    if hc != 4:
        return None
    op = getattr(torch.ops.my_ops, "mhc_post", None)
    if op is None:
        return None
    batch, seq, _, hidden = hidden_states.shape
    n = batch * seq
    out = torch.empty((n, hc, hidden), dtype=hidden_states.dtype,
                      device=hidden_states.device)
    op(out, branch_output.reshape(n, hidden), hidden_states.reshape(n, hc, hidden),
       post.reshape(n, hc).float(), comb.reshape(n, hc, hc).float())
    return out.view(batch, seq, hc, hidden)


# Buffers for `mhc_pre_with_norm`, keyed by (n, hidden): one set per shape the
# model sees (n=1 for decode, n=tokens for prefill). The op writes every output
# in place, so the caller must consume them before the next block runs - which
# `_decoder_forward` does, one block per sublayer.
_MHC_BUFS = {}
_MHC_BLOCK = 128


def _mhc_bufs(n, hidden, dev):
    key = (n, hidden)
    bufs = _MHC_BUFS.get(key)
    if bufs is None:
        bufs = (
            torch.empty(n, 4, dtype=torch.float32, device=dev),
            torch.empty(n, 4, 4, dtype=torch.float32, device=dev),
            torch.empty(n, hidden, dtype=torch.bfloat16, device=dev),
            torch.empty(n, hidden, dtype=torch.float8_e4m3fn, device=dev),
            torch.empty(
                n, (hidden + _MHC_BLOCK - 1) // _MHC_BLOCK, dtype=torch.float32,
                device=dev,
            ),
        )
        _MHC_BUFS[key] = bufs
    return bufs


def _mhc_pre_norm(hc, streams, norm):
    """One hyper-connection block plus the sublayer's RMSNorm, in one kernel.

    `mhc_pre_with_norm` reproduces the reference mix - norm, pre/post/comb,
    softmax, sinkhorn, stream collapse - and folds the following weighted
    RMSNorm into its output, so the caller hands the result straight to the
    sublayer. The reference writes the same math as ~110 tiny ops, which cost
    more than the rest of the layer put together.

    Returns `(post, comb, layer)`, shaped like the reference's outputs.
    """
    hc_mult = hc.hc_mult
    hidden = streams.shape[-1]
    lead = streams.shape[:-2]
    n = 1
    for d in lead:
        n *= d
    # The kernel wants fn bf16 and the mix constants fp32, while `.to(bf16)`
    # on the layer turned all three bf16. Convert once: they never change.
    consts = getattr(hc, "_mhc_consts", None)
    if consts is None:
        consts = (
            hc.fn.detach().to(torch.bfloat16).contiguous(),
            hc.scale.detach().float().contiguous(),
            hc.base.detach().float().contiguous(),
        )
        hc._mhc_consts = consts
    fn, scale, base = consts
    post, comb, layer, layer_q, layer_s = _mhc_bufs(n, hidden, streams.device)
    torch.ops.my_ops.mhc_pre_with_norm(
        post,
        comb,
        layer,
        layer_q,
        layer_s,
        streams.reshape(n, hc_mult, hidden),
        fn,
        scale,
        base,
        norm.weight.detach(),
        hc.input_norm.eps,
        hc.hc_eps,
        2.0,
        norm.variance_epsilon,
        hc.hc_sinkhorn_iters,
        _MHC_BLOCK,
    )
    return (
        post.reshape(*lead, hc_mult),
        comb.reshape(*lead, hc_mult, hc_mult),
        layer.reshape(*lead, hidden),
        layer_q,
        layer_s,
    )


# Section attribution for a decode step (`DSV4_SGL_SECT=1`). Each mark drains
# the stream, so the numbers are device time per section, not enqueue time.
SECT = {}
SECT_ON = os.environ.get("DSV4_SGL_SECT") == "1"


def _mark(name, t0):
    torch.tpu.synchronize()
    t1 = time.perf_counter()
    SECT[name] = SECT.get(name, 0.0) + t1 - t0
    return t1


def _decoder_forward(self, hidden_states, input_ids=None, **kwargs):
    # Identical to the reference except the H x H stream mix, which the reference
    # writes as a 4-D matmul with K = hc_mult (4) - a shape that aborts on device.
    dtype = hidden_states.dtype
    fused = os.environ.get("DSV4_SGL_FUSED_MHC", "1") != "0"
    t0 = time.perf_counter() if SECT_ON else 0.0
    if fused:
        post, comb, layer = _mhc_pre_norm(
            self.attn_hc, hidden_states, self.input_layernorm
        )[:3]
    else:
        post, comb, collapsed = self.attn_hc(hidden_states)
        layer = self.input_layernorm(collapsed)
    if SECT_ON:
        t0 = _mark("hc_attn", t0)
    attn_output, _ = self.self_attn(layer, **kwargs)
    if SECT_ON:
        t0 = _mark("attn", t0)
    mixed = _mix_post(post, comb, attn_output, hidden_states)
    if mixed is None:
        mixed = post.to(dtype).unsqueeze(-1) * attn_output.unsqueeze(-2) + _mix_streams(
            comb, hidden_states
        )
    hidden_states = mixed
    if SECT_ON:
        t0 = _mark("mix_attn", t0)
    if fused:
        post, comb, layer, layer_q, layer_s = _mhc_pre_norm(
            self.ffn_hc, hidden_states, self.post_attention_layernorm
        )
    else:
        post, comb, collapsed = self.ffn_hc(hidden_states)
        layer = self.post_attention_layernorm(collapsed)
        layer_q = layer_s = None
    if SECT_ON:
        t0 = _mark("hc_ffn", t0)
    # The fused mHC block already emitted the normed input as fp8 plus its
    # per-128-block scale, which is exactly what the w8a8 MoE consumes.
    mlp_output = self.mlp(layer, input_ids=input_ids, x_q=layer_q, x_s=layer_s)
    if SECT_ON:
        t0 = _mark("mlp", t0)
    out = _mix_post(post, comb, mlp_output, hidden_states)
    if out is None:
        out = post.to(dtype).unsqueeze(-1) * mlp_output.unsqueeze(-2) + _mix_streams(
            comb, hidden_states
        )
    if SECT_ON:
        _mark("mix_mlp", t0)
    return out


def _experts_forward(self, hidden_states, top_k_index, top_k_weights):
    # The reference builds a one-hot mask on device and iterates `nonzero` hits.
    # Neither works here, so the (tiny) routing table is read on the host and the
    # device only does gather / two GEMMs / index_add, as in the reference.
    final = torch.zeros_like(hidden_states)
    dev = hidden_states.device
    # The tpudnn topk kernel is still in flight when `.cpu()` is issued (no
    # implicit wait), and the read then returns allocator poison (0x08080808)
    # as expert ids. Wait for the kernel before reading the routing table.
    torch.tpu.synchronize()
    idx_host = top_k_index.detach().cpu().tolist()
    weights_host = top_k_weights.detach().float().cpu()
    per_expert = {}
    for tok, row in enumerate(idx_host):
        for slot, e in enumerate(row):
            per_expert.setdefault(int(e), []).append((tok, slot))
    # The host->device copy is asynchronous and the device tensor does not keep
    # its source alive, so the host staging tensors must stay referenced for the
    # whole iteration or the DMA reads freed memory (observed as garbage longs).
    for e, pairs in per_expert.items():
        tok_host = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        slot_host = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        tok = tok_host.to(dev)
        rows = hidden_states.index_select(0, tok)
        current = self._apply_gate(F.linear(rows, self.gate_up_proj[e]))
        scale = weights_host.index_select(0, tok_host).gather(1, slot_host.unsqueeze(1))
        current = F.linear(current, self.down_proj[e]) * scale.to(dev)
        final.index_add_(0, tok, current.to(final.dtype))
    return final


def _hc_forward(self, hidden_streams):
    hc = self.hc_mult
    flat = self.input_norm(hidden_streams.flatten(start_dim=2).float())
    # `F.linear` on an fp32 weight hands the device a transposed view, and the
    # fp32 matmul path asserts unless the transposed operand is materialized
    # (`linear_probe.py`: mm_f32 rc=255, mm_f32_contig ok). The fn matrix is tiny.
    pre_w, post_w, comb_w = (flat @ self.fn.float().t().contiguous()).split(
        [hc, hc, hc * hc], dim=-1
    )
    pre_b, post_b, comb_b = self.base.split([hc, hc, hc * hc])
    pre_scale, post_scale, comb_scale = self.scale.unbind(0)

    pre = torch.sigmoid(pre_w * pre_scale + pre_b) + self.hc_eps
    post = 2 * torch.sigmoid(post_w * post_scale + post_b)
    comb_logits = comb_w.view(*comb_w.shape[:-1], hc, hc) * comb_scale + comb_b.view(hc, hc)
    comb = torch.softmax(comb_logits, dim=-1) + self.hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
    for _ in range(self.hc_sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + self.hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
    collapsed = (pre.unsqueeze(-1) * hidden_streams).sum(dim=2).to(hidden_streams.dtype)
    return post, comb, collapsed


def _hc_head_forward(self, x):
    flat = self.input_norm(x.flatten(2).float())
    mixes = flat @ self.hc_fn.float().t().contiguous()
    pre = torch.sigmoid(mixes * self.hc_scale.float() + self.hc_base.float()) + self.eps
    return (pre.unsqueeze(-1) * x).sum(dim=2).to(x.dtype)


def _indexer_scorer_forward(self, q, compressed_kv, hidden_states):
    # Same fp32-transpose constraint as the mHC mix: materialize the transposed
    # key matrix before the fp32 matmul.
    scores = torch.matmul(q.float(), compressed_kv.float().transpose(-1, -2).contiguous().unsqueeze(1))
    scores = F.relu(scores) * self.softmax_scale
    weights = self.weights_proj(hidden_states).float() * self.weights_scaling
    return (scores * weights.unsqueeze(-1)).sum(dim=2)


def _indexer_forward(self, hidden_states, q_residual, position_ids, past_key_values, layer_idx,
                     select=True, kv=None, gate=None):
    # Reference forward with the score-masking / top-k tail evaluated on the host.
    # On device `torch.where(mask, full_like(x, -1), x)` returns -8388608 for the
    # sentinel and occasionally drops valid picks, and `topk` over masked scores
    # disagrees with CPU. The tensors are [B, S, T] with T <= seq/4, so this is
    # cheap. Returns a CPU int64 tensor of indices (-1 = invalid).
    #
    # `select=False` runs the compression half only: while `compressed_len` fits
    # in `index_topk` the pick is every causally visible entry, so the caller can
    # build that mask itself. The buffers must still be advanced (see below).
    batch, seq_len, _ = hidden_states.shape
    cache_layer = past_key_values.layers[layer_idx] if past_key_values is not None else None
    t0 = time.perf_counter() if SECT_ON else 0.0
    if kv is None:
        kv = self.kv_proj(hidden_states)
        gate = self.gate_proj(hidden_states)
    if SECT_ON:
        t0 = _mark("i.proj", t0)

    if cache_layer is None:
        usable = (kv.shape[1] // self.compress_rate) * self.compress_rate
        chunk_kv, chunk_gate, first_window_position = kv[:, :usable], gate[:, :usable], 0
    elif (seq_len == 1 and not select and _comp_hold()
          and cache_layer.compressed_kv["indexer"] is not None):
        # Same held-token decode path as the compressor: nothing reads the
        # indexer's running list back on a step that emits no entry.
        quiet = _hold_decode_token(cache_layer, "indexer", kv, gate, self.compress_rate)
        if quiet:
            return None
        chunk_kv, chunk_gate = _take_window(cache_layer, "indexer")
        first_window_position = cache_layer.entry_count["indexer"] * self.compress_rate
    else:
        _flush_pending(cache_layer)
        chunk_kv, chunk_gate, first_window_position = cache_layer.store_compression_weights(
            "indexer", kv, gate
        )
    if SECT_ON:
        t0 = _mark("i.win", t0)

    if chunk_kv.shape[1] > 0:
        compressed = _win_build_tpu(self, cache_layer, "indexer", chunk_kv, chunk_gate,
                                    first_window_position)
    else:
        compressed = chunk_kv.new_zeros((batch, 0, self.head_dim))
    if chunk_kv.shape[1] > 0 and compressed is None:
        n_windows = chunk_kv.shape[1] // self.compress_rate
        ratio = self.compress_rate
        chunk_kv = chunk_kv.view(batch, n_windows, ratio, -1)
        chunk_gate = chunk_gate.view(batch, n_windows, ratio, -1) + self.position_bias

        new_kv = chunk_kv.new_zeros((batch, n_windows, 2 * ratio, self.head_dim))
        new_gate = chunk_gate.new_full((batch, n_windows, 2 * ratio, self.head_dim), float("-inf"))
        new_kv[:, :, ratio:] = chunk_kv[..., self.head_dim :]
        new_gate[:, :, ratio:] = chunk_gate[..., self.head_dim :]
        if n_windows > 1:
            new_kv[:, 1:, :ratio] = chunk_kv[:, :-1, :, : self.head_dim]
            new_gate[:, 1:, :ratio] = chunk_gate[:, :-1, :, : self.head_dim]
        if cache_layer is not None:
            prior_kv, prior_gate = cache_layer.update_overlap_state(
                "indexer", chunk_kv, chunk_gate, self.head_dim
            )
            if prior_kv is not None:
                new_kv[:, 0, :ratio] = prior_kv.to(new_kv.dtype)
                new_gate[:, 0, :ratio] = prior_gate.to(new_gate.dtype)

        compressed = self.kv_norm(
            (new_kv * new_gate.softmax(dim=2, dtype=torch.float32).to(new_kv.dtype)).sum(dim=2)
        )
        positions = torch.arange(n_windows, device=compressed.device)
        positions = positions * self.compress_rate + first_window_position
        positions = positions.unsqueeze(0).expand(batch, -1)
        cos, sin = self.rotary_emb(compressed, position_ids=positions, layer_type=self.rope_layer_type)
        compressed = hf.apply_rotary_pos_emb(compressed.unsqueeze(1), cos, sin).squeeze(1)

    compressed_kv = (
        compressed if cache_layer is None else cache_layer.update_compressor_states("indexer", compressed)
    )

    # Same in-flight-kernel hazard as `_experts_forward`: read the scores only
    # after the device has produced them. A prompt shorter than `compress_rate`
    # has no entries to score yet (a one-token /health probe does exactly that)
    # and the [.., D, 0] matmul is SIGFPE on device, not an empty result.
    compressed_len = compressed_kv.shape[1]
    if compressed_len == 0 or not select:
        # Query projection, rotary and scorer only feed the selection.
        return None
    cos_q, sin_q = self.rotary_emb(hidden_states, position_ids=position_ids, layer_type=self.rope_layer_type)
    q = self.q_b_proj(q_residual).view(batch, seq_len, -1, self.head_dim).transpose(1, 2)
    q = hf.apply_rotary_pos_emb(q, cos_q, sin_q).transpose(1, 2)
    if SECT_ON:
        t0 = _mark("i.qb", t0)
    index_scores_dev = self.scorer(q, compressed_kv, hidden_states)
    if SECT_ON:
        t0 = _mark("i.score", t0)
    torch.tpu.synchronize()
    if SECT_ON:
        t0 = _mark("i.sync", t0)
    index_scores = index_scores_dev.float().cpu()
    pos_cpu = position_ids.detach().long().cpu()
    top_k = min(self.index_topk, compressed_len)
    if compressed_len > 0:
        causal_threshold = (pos_cpu + 1) // self.compress_rate
        entry_indices = torch.arange(compressed_len)
        future_mask = entry_indices.view(1, 1, -1) >= causal_threshold.unsqueeze(-1)
        index_scores = index_scores.masked_fill(future_mask, float("-inf"))
        top_k_indices = index_scores.topk(top_k, dim=-1).indices
        invalid = top_k_indices >= causal_threshold.unsqueeze(-1)
        if SECT_ON:
            t0 = _mark("i.host", t0)
        return torch.where(invalid, torch.full_like(top_k_indices, -1), top_k_indices).long()
    return index_scores.topk(top_k, dim=-1).indices.long()


def _csa_compressor_forward(self, hidden_states, q_residual, position_ids, past_key_values, layer_idx,
                            need_bias=True, kv=None, gate=None, ikv=None, igate=None):
    # Copy of the reference with one change: the per-query block bias is built with
    # `where` instead of `scatter_`, which the backend does not implement.
    #
    # `need_bias=False` means the caller's fused attention core takes the
    # compressed entries as a slot pool and ignores the bias; it is only skipped
    # when `select` is False, which is exactly when that core is in use. Building
    # it costs a device-to-host read of `position_ids` -- a stream sync -- plus a
    # host tensor and a copy back, per layer per request.
    batch, seq_len, _ = hidden_states.shape
    cache_layer = past_key_values.layers[layer_idx] if past_key_values is not None else None
    t0 = time.perf_counter() if SECT_ON else 0.0
    if kv is None:
        kv = self.kv_proj(hidden_states)
        gate = self.gate_proj(hidden_states)
    if SECT_ON:
        t0 = _mark("c.proj", t0)

    if cache_layer is None:
        usable = (kv.shape[1] // self.compress_rate) * self.compress_rate
        chunk_kv, chunk_gate, first_window_position = kv[:, :usable], gate[:, :usable], 0
        quiet = False
    elif seq_len == 1 and _comp_hold() and cache_layer.compressed_kv["compressor"] is not None:
        # Decode: hold the token instead of concatenating it into the buffer,
        # and answer a step that closes no window with the running list.
        quiet = _hold_decode_token(cache_layer, "compressor", kv, gate, self.compress_rate)
        if quiet:
            running = cache_layer.compressed_kv["compressor"]
            chunk_kv = chunk_gate = None
        else:
            chunk_kv, chunk_gate = _take_window(cache_layer, "compressor")
            first_window_position = cache_layer.entry_count["compressor"] * self.compress_rate
    else:
        _flush_pending(cache_layer)
        chunk_kv, chunk_gate, first_window_position = cache_layer.store_compression_weights(
            "compressor", kv, gate
        )
        quiet = False
    if SECT_ON:
        t0 = _mark("c.win", t0)

    if quiet:
        # The running list on the cache layer is already the answer -- no empty
        # window, no zero-width concatenation, no state update.
        compressed_kv = running.unsqueeze(1)
        compressed_len = compressed_kv.shape[2]
    else:
        compressed = None
        if chunk_kv.shape[1] > 0:
            compressed = _win_build_tpu(self, cache_layer, "compressor", chunk_kv, chunk_gate,
                                        first_window_position)
        if compressed is None:
            if chunk_kv.shape[1] > 0:
                n_windows = chunk_kv.shape[1] // self.compress_rate
                ratio = self.compress_rate
                chunk_kv = chunk_kv.view(batch, n_windows, ratio, -1)
                chunk_gate = chunk_gate.view(batch, n_windows, ratio, -1) + self.position_bias

                new_kv = chunk_kv.new_zeros((batch, n_windows, 2 * ratio, self.head_dim))
                new_gate = chunk_gate.new_full((batch, n_windows, 2 * ratio, self.head_dim), float("-inf"))
                new_kv[:, :, ratio:] = chunk_kv[..., self.head_dim :]
                new_gate[:, :, ratio:] = chunk_gate[..., self.head_dim :]
                if n_windows > 1:
                    new_kv[:, 1:, :ratio] = chunk_kv[:, :-1, :, : self.head_dim]
                    new_gate[:, 1:, :ratio] = chunk_gate[:, :-1, :, : self.head_dim]
                if cache_layer is not None:
                    prior_kv, prior_gate = cache_layer.update_overlap_state(
                        "compressor", chunk_kv, chunk_gate, self.head_dim
                    )
                    if prior_kv is not None:
                        new_kv[:, 0, :ratio] = prior_kv.to(new_kv.dtype)
                        new_gate[:, 0, :ratio] = prior_gate.to(new_gate.dtype)

                compressed = self.kv_norm(
                    (new_kv * new_gate.softmax(dim=2, dtype=torch.float32).to(new_kv.dtype)).sum(dim=2)
                )
                positions = torch.arange(n_windows, device=compressed.device)
                positions = positions * self.compress_rate + first_window_position
                positions = positions.unsqueeze(0).expand(batch, -1)
                cos, sin = self.rotary_emb(compressed, position_ids=positions, layer_type=self.rope_layer_type)
                compressed = hf.apply_rotary_pos_emb(compressed.unsqueeze(1), cos, sin).squeeze(1)
            else:
                compressed = chunk_kv.new_zeros((batch, 0, self.head_dim))

        if cache_layer is not None:
            compressed = cache_layer.update_compressor_states("compressor", compressed)
        compressed_kv = compressed.unsqueeze(1)
        compressed_len = compressed_kv.shape[2]

    if SECT_ON:
        t0 = _mark("c.win2", t0)
    # `topk` over fewer entries than `index_topk` returns all of them, so the
    # selection cannot drop a causally visible entry and the bias is just the
    # causal mask over compressed entries (4 tokens each).
    select = compressed_len > self.indexer.index_topk
    if os.environ.get("DSV4_SGL_INDEXER_FULL") == "1":
        select = True
    top_k_indices = self.indexer(hidden_states, q_residual, position_ids, past_key_values, layer_idx,
                                 select=select, kv=ikv, gate=igate)
    if SECT_ON:
        t0 = _mark("c.idx", t0)
    if compressed_len == 0:
        return compressed_kv, None
    if not select:
        if not need_bias or seq_len == 1:
            # At one token every cached entry is complete, hence causal, so the
            # block bias is all zeros and the caller's null mask says the same.
            return compressed_kv, None
        threshold = (position_ids.detach().long().cpu() + 1) // self.compress_rate
        future = torch.arange(compressed_len) >= threshold.unsqueeze(-1)
        host_bias = torch.zeros(
            (batch, 1, seq_len, compressed_len), dtype=compressed_kv.dtype
        )
        host_bias.masked_fill_(future.unsqueeze(1), float("-inf"))
        return compressed_kv, _stage(host_bias, compressed_kv.device)
    valid = top_k_indices >= 0
    safe_indices = torch.where(valid, top_k_indices, torch.full_like(top_k_indices, compressed_len))
    # `scatter_` is unimplemented on device; the bias is [B,1,S,T+1] and built on
    # the host from the (small) index tensor, then moved over.
    host_bias = torch.full(
        (batch, 1, seq_len, compressed_len + 1), float("-inf"), dtype=compressed_kv.dtype
    )
    host_bias.scatter_(-1, safe_indices.unsqueeze(1), 0.0)
    block_bias = _stage(host_bias, compressed_kv.device)
    return compressed_kv, block_bias[..., :compressed_len]


def _hca_compressor_forward(self, hidden_states, q_residual, position_ids, past_key_values, layer_idx,
                            need_bias=True, kv=None, gate=None, ikv=None, igate=None):
    # Copy of the reference; only the block bias differs, and only because the
    # reference builds it on device from a host-side `position_ids` threshold.
    batch, seq_len, _ = hidden_states.shape
    cache_layer = past_key_values.layers[layer_idx] if past_key_values is not None else None
    if kv is None:
        kv = self.kv_proj(hidden_states)
        gate = self.gate_proj(hidden_states)

    if cache_layer is None:
        usable = (kv.shape[1] // self.compress_rate) * self.compress_rate
        chunk_kv, chunk_gate, first_window_position = kv[:, :usable], gate[:, :usable], 0
    elif seq_len == 1 and _comp_hold() and cache_layer.compressed_kv["compressor"] is not None:
        # A held decode token: no window closes (return the running list) on all
        # but one step in `compress_rate`, and no bias is needed either way.
        if _hold_decode_token(cache_layer, "compressor", kv, gate, self.compress_rate):
            return cache_layer.compressed_kv["compressor"].unsqueeze(1), None
        chunk_kv, chunk_gate = _take_window(cache_layer, "compressor")
        first_window_position = cache_layer.entry_count["compressor"] * self.compress_rate
    else:
        _flush_pending(cache_layer)
        chunk_kv, chunk_gate, first_window_position = cache_layer.store_compression_weights(
            "compressor", kv, gate
        )

    if chunk_kv.shape[1] > 0:
        n_windows = chunk_kv.shape[1] // self.compress_rate
        chunk_kv = chunk_kv.view(batch, n_windows, self.compress_rate, -1)
        chunk_gate = chunk_gate.view(batch, n_windows, self.compress_rate, -1) + self.position_bias
        compressed = self.kv_norm(
            (chunk_kv * chunk_gate.softmax(dim=2, dtype=torch.float32).to(chunk_kv.dtype)).sum(dim=2)
        )
        positions = torch.arange(n_windows, device=compressed.device)
        positions = (positions * self.compress_rate + first_window_position)
        positions = positions.unsqueeze(0).expand(batch, -1)
        cos, sin = self.rotary_emb(compressed, position_ids=positions, layer_type=self.rope_layer_type)
        compressed = hf.apply_rotary_pos_emb(compressed.unsqueeze(1), cos, sin).squeeze(1)
    else:
        compressed = chunk_kv.new_zeros((batch, 0, self.head_dim))

    if cache_layer is not None:
        compressed = cache_layer.update_compressor_states("compressor", compressed)
    compressed_kv = compressed.unsqueeze(1)

    compressed_len = compressed_kv.shape[2]
    if seq_len == 1 or compressed_len == 0 or not need_bias:
        return compressed_kv, None

    # A query may see entry `w` only when `t > w * compress_rate`, decided from
    # the host-side position ids; the [B,1,S,T] bias is then moved over.
    threshold = (position_ids.detach().long().cpu() + 1) // self.compress_rate
    future = torch.arange(compressed_len) >= threshold.unsqueeze(-1)
    host_bias = torch.zeros((batch, 1, seq_len, compressed_len), dtype=compressed_kv.dtype)
    host_bias.masked_fill_(future.unsqueeze(1), float("-inf"))
    return compressed_kv, _stage(host_bias, compressed_kv.device)


def _sqrt_softplus(x):
    # `aten::softplus` is unimplemented on device; same function, computed from
    # `exp`/`log1p`, in the stable log1p(exp(-|x|)) form.
    xf = x.float()
    sp = torch.clamp_min(xf, 0) + torch.log1p(torch.exp(-xf.abs()))
    return torch.sqrt(sp).to(x.dtype)


_ROUTER_ZERO_BIAS = {}


def _router_op(gate, logits, input_ids):
    """Two fused launches around torch.topk, or None to take the torch path.

    `dsv4_router_act` computes the bf16 sqrt-softplus scores and the bias-added
    selection scores with the same fp32 math and bf16 rounding as
    `_sqrt_softplus`; `dsv4_router_weights` gathers by the picked ids,
    normalizes per row and folds in `routed_scaling_factor`. Selection stays
    with `torch.topk`: the existing `route_tokens_to_experts_forward` op's
    in-kernel topk picked the wrong experts for this model (ranks 7/11/16
    instead of 3/4/5 on layer 12), so it is not used here.

    `DSV4_SGL_ROUTER_OP=0` restores the torch chain; other activations, CPU
    tensors and expert counts above the 16-bit gather index fall back on
    their own.
    """
    if os.environ.get("DSV4_SGL_ROUTER_OP", "1") == "0":
        return None
    if gate.score_fn.__class__.__name__ != "SqrtSoftplusActivation":
        return None
    if logits.device.type not in ("tpu", "privateuseone"):
        return None
    experts = gate.num_experts
    if experts > 65535:
        return None
    act_op = getattr(torch.ops.my_ops, "dsv4_router_act", None)
    wts_op = getattr(torch.ops.my_ops, "dsv4_router_weights", None)
    if act_op is None or wts_op is None:
        return None
    n = logits.shape[0]
    k = gate.top_k
    x = logits.reshape(1, n, 1, experts).contiguous()
    is_hash = isinstance(gate, hf.DeepseekV4HashRouter)
    if is_hash:
        key = (experts, str(logits.device))
        bias = _ROUTER_ZERO_BIAS.get(key)
        if bias is None:
            bias = torch.zeros(1, 1, 1, experts, dtype=torch.bfloat16,
                               device=logits.device)
            _ROUTER_ZERO_BIAS[key] = bias
    else:
        bias = gate.e_score_correction_bias.reshape(1, 1, 1, experts).contiguous()
    scores, sel = act_op(x, bias)
    if is_hash:
        indices = gate.tid2eid[input_ids.reshape(-1)].long()
    else:
        indices = torch.topk(sel.reshape(n, experts), k, dim=-1,
                             sorted=False).indices
    idx = indices.reshape(1, n, 1, k).to(torch.int32).contiguous()
    weights = wts_op(scores, idx, float(gate.routed_scaling_factor))
    return indices, weights.reshape(n, k)


def _router_forward(self, hidden_states, input_ids=None):
    # Copy of the TopK/ Hash router with the softplus replaced. `topk` returns
    # descending values on device (sort order differs from CPU), which is fine:
    # indices and weights are gathered consistently.
    flat = hidden_states.reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight)
    fused = _router_op(self, logits, input_ids)
    if fused is not None:
        indices, weights = fused
        return logits, weights, indices
    scores = _sqrt_softplus(logits) if self.score_fn.__class__.__name__ == "SqrtSoftplusActivation" else self.score_fn(logits)
    if isinstance(self, hf.DeepseekV4HashRouter):
        indices = self.tid2eid[input_ids.reshape(-1)].long()
    else:
        indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return logits, weights * self.routed_scaling_factor, indices


_SOFTMAX_FIXED = False
_FIX_SOFTMAX = os.environ.get("DSV4_SOFTMAX_FIX", "1") == "1"
_POW_FIXED = False
_PROMOTE_FIXED = False
_MATMUL_FIXED = False
_DEV_TYPES = ("tpu", "privateuseone")


def _promote(x, y):
    """Cast a mixed-dtype device pair to one dtype before the op.

    Measured on the board: `fp32 * bf16` (and add/sub/div, either order) reads
    the operands as if they shared a dtype and returns garbage (`fp16 * bf16`
    peaks at 1.3e38), while same-dtype arithmetic is exact. Promotion is what
    PyTorch's own type rules would do, so the result is unchanged on hardware
    that implements it correctly.
    """
    if (
        isinstance(x, torch.Tensor)
        and isinstance(y, torch.Tensor)
        and x.device.type in _DEV_TYPES
        and y.device.type == x.device.type
        and x.dtype != y.dtype
        and x.is_floating_point()
        and y.is_floating_point()
    ):
        dtype = torch.promote_types(x.dtype, y.dtype)
        if x.dtype != dtype:
            x = x.to(dtype)
        if y.dtype != dtype:
            y = y.to(dtype)
    return x, y


def _fix_binary(name):
    original = getattr(torch.Tensor, name)

    def op(self, other, *args, **kwargs):
        a, b = _promote(self, other)
        return original(a, b, *args, **kwargs)

    return op


def _mm2d(a, b):
    """2-D matmul; fp32 inputs run as bf16 because the fp32 path returns NaN.

    Every fp32 matmul measured on the board comes back all-NaN (2-D or batched,
    any shape, `mm` or `matmul`, `F.linear` too), while bf16 matches the host to
    rounding. A bf16 hi/lo split does not help: the device matmul writes its
    output in bf16, so the 4e-3 output rounding dominates either way, and the
    operands here are bf16 tensors upcast to fp32 in the first place.
    """
    if a.dtype == torch.float32:
        return a.bfloat16() @ b.bfloat16()
    return a @ b


def _batch_matmul(a, b):
    """Reduce a batched matmul to the 2-D matmul, which is the only exact path.

    Measured on the board: every matmul with ndim >= 3 returns garbage (either
    operand order, any batch shape, fp32 or bf16, no abort), while the 2-D form
    matches the host to bf16 rounding.
    """
    bshape = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    m, k = a.shape[-2], a.shape[-1]
    kb, n = b.shape[-2], b.shape[-1]
    shared = all(s == 1 for s in b.shape[:-2])
    aa = a.expand(*bshape, m, k)
    bb = b.expand(*bshape, kb, n)
    if shared:
        return _mm2d(aa.contiguous().reshape(-1, k),
                     b.contiguous().reshape(kb, n)).reshape(*bshape, m, n)
    av = aa.contiguous().reshape(-1, m, k)
    bv = bb.contiguous().reshape(-1, kb, n)
    # `torch.stack` of 32+ device tensors returns garbage and 64 crashes, so
    # the batch is assembled in a preallocated buffer.
    out = torch.empty(*bshape, m, n, dtype=a.dtype, device=a.device)
    ov = out.reshape(-1, m, n)
    for i in range(av.shape[0]):
        ov[i].copy_(_mm2d(av[i], bv[i]))
    return out


def _ppl_off():
    """Context manager: run the enclosed op on the native kernels.

    The PPL matmul picks its tiling at runtime and is not bitwise repeatable
    for the small-M shapes the decode step uses (see
    test/manual/tpu/determinism_probe.py), so greedy output depends on
    allocator state; the native bf16 path is exact.
    """
    import contextlib

    @contextlib.contextmanager
    def cm():
        old = os.environ.get("USE_PPL")
        os.environ["USE_PPL"] = "0"
        try:
            yield
        finally:
            if old is None:
                os.environ.pop("USE_PPL", None)
            else:
                os.environ["USE_PPL"] = old

    return cm()


def _fix_linear(original):
    def linear(input, weight, bias=None):
        if os.environ.get("DSV4_NATIVE_LINEAR", "1") != "0":
            with _ppl_off():
                return original(input, weight, bias)
        return original(input, weight, bias)

    return linear


def _fix_matmul(original):
    def matmul(a, b, *args, **kwargs):
        if (
            isinstance(a, torch.Tensor)
            and isinstance(b, torch.Tensor)
            and a.device.type in _DEV_TYPES
            and b.device.type == a.device.type
            and a.dim() >= 2
            and b.dim() >= 2
        ):
            if max(a.dim(), b.dim()) >= 3:
                return _batch_matmul(a, b)
            if a.dtype == torch.float32 and b.dtype == torch.float32:
                with _ppl_off():
                    return _mm2d(a, b)
            if a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16:
                with _ppl_off():
                    return original(a, b, *args, **kwargs)
        return original(a, b, *args, **kwargs)

    return matmul


def _fix_matmul_everywhere():
    global _MATMUL_FIXED
    if _MATMUL_FIXED:
        return
    torch.matmul = _fix_matmul(torch.matmul)
    torch.Tensor.matmul = _fix_matmul(torch.Tensor.matmul)
    torch.Tensor.__matmul__ = _fix_matmul(torch.Tensor.__matmul__)
    torch.bmm = _fix_matmul(torch.bmm)
    torch.mm = _fix_matmul(torch.mm)
    F.linear = _fix_linear(F.linear)
    _MATMUL_FIXED = True


def _fix_promote_everywhere():
    global _PROMOTE_FIXED
    if _PROMOTE_FIXED:
        return
    for name in ("__add__", "__sub__", "__mul__", "__truediv__",
                 "__radd__", "__rsub__", "__rmul__", "__rtruediv__"):
        setattr(torch.Tensor, name, _fix_binary(name))
    _PROMOTE_FIXED = True


def _fix_pow(original):
    """`x ** 2` as `x * x`; the backend returns 0 for a negative base."""

    def pow_(input, exponent, *args, **kwargs):
        if (
            isinstance(input, torch.Tensor)
            and input.device.type in ("tpu", "privateuseone")
            and isinstance(exponent, (int, float))
            and not isinstance(exponent, bool)
            and exponent == 2
        ):
            return input * input
        return original(input, exponent, *args, **kwargs)

    return pow_


def _fix_square(original):
    def square(input, *args, **kwargs):
        if isinstance(input, torch.Tensor) and input.device.type in ("tpu", "privateuseone"):
            return input * input
        return original(input, *args, **kwargs)

    return square


def _fix_softmax_everywhere():
    # Three separate bindings (`Tensor.softmax`, `torch.softmax`, `F.softmax`),
    # and HF calls the method form from the unpatched HCA compressor too.
    global _SOFTMAX_FIXED
    if _SOFTMAX_FIXED or not _FIX_SOFTMAX:
        return
    torch.Tensor.softmax = _fix_softmax(torch.Tensor.softmax)
    torch.softmax = _fix_softmax(torch.softmax)
    F.softmax = _fix_softmax(F.softmax)
    _SOFTMAX_FIXED = True


def _fix_pow_everywhere():
    global _POW_FIXED
    if _POW_FIXED:
        return
    torch.Tensor.pow = _fix_pow(torch.Tensor.pow)
    torch.pow = _fix_pow(torch.pow)
    torch.Tensor.square = _fix_square(torch.Tensor.square)
    torch.square = _fix_square(torch.square)
    _POW_FIXED = True


def apply():
    _fix_softmax_everywhere()
    _fix_pow_everywhere()
    _fix_promote_everywhere()
    _fix_matmul_everywhere()
    hf.DeepseekV4RotaryEmbedding.forward = _rotary_forward
    hf.DeepseekV4GroupedLinear.forward = _grouped_linear_forward
    hf.DeepseekV4DecoderLayer.forward = _decoder_forward
    hf.DeepseekV4Experts.forward = _experts_forward
    hf.DeepseekV4SparseMoeBlock.forward = _moe_forward
    hf.DeepseekV4HyperConnection.forward = _hc_forward
    hf.DeepseekV4HyperHead.forward = _hc_head_forward
    hf.DeepseekV4IndexerScorer.forward = _indexer_scorer_forward
    hf.DeepseekV4CSACompressor.forward = _csa_compressor_forward
    hf.DeepseekV4HCACompressor.forward = _hca_compressor_forward
    hf.DeepseekV4Indexer.forward = _indexer_forward
    hf.DeepseekV4TopKRouter.forward = _router_forward
    hf.DeepseekV4HashRouter.forward = _router_forward
