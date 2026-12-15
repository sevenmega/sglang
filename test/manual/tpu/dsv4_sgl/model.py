"""DeepSeek-V4-Flash-FP8 served through SGLang on the SG2260E boards.

Registered with ``SGLANG_EXTERNAL_MODEL_PACKAGE=dsv4_sgl``; the class name must
be ``DeepseekV4ForCausalLM`` because the registry keys entries by class name,
and an external package shadows the in-tree GPU implementation for that key.

The model body is the HF ``modeling_deepseek_v4`` module with the device
patches from ``dsv4_tpu/patches.py`` and the TP sharding from
``dsv4_tpu/tp.py`` -- the same combination validated by ``dsv4_tp8.py``. Two
things differ from a normal SGLang model:

* Weights are read straight from the FP8 checkpoint here, not through the
  SGLang loader; ``load_weights`` therefore ignores the iterator it is given.
* The KV cache is HF's ``DynamicCache`` owned by this module (one per request
  id, since a batch can carry several), so SGLang's KV pool is allocated but
  never read. That keeps the adapter small at the cost of prefix reuse (run
  with ``--disable-radix-cache``). The body runs once per request per step, so
  a decode step costs ``batch size`` sequential forwards.

``DSV4_SGL_TINY=1`` builds two random-weight layers from a tiny config instead
of the checkpoint: the plumbing can then be exercised in seconds with
``--skip-tokenizer-init`` (token ids in the request, vocab 1024).
"""
import os
import time

import torch
import torch.nn as nn
from transformers import DeepseekV4Config
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_sliding_window_causal_mask
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.runtime_context import get_parallel, get_server_args

from dsv4_tpu import checkpoint, loader, patches, retain, tp

patches.apply()
tp.apply()

_CKPT_DEFAULT = "/data/models/DeepSeek-V4-Flash-FP8"

_TRACE = os.environ.get("DSV4_SGL_TRACE") == "1"

if os.environ.get("DSV4_SGL_FAULTHANDLER") == "1":
    # Dump every thread's Python stack on SIGUSR1 instead of guessing where a
    # hung rank sits; the process stays alive.
    import faulthandler
    import signal

    faulthandler.register(signal.SIGUSR1, all_threads=True)


def _trace(msg):
    if _TRACE:
        from sglang.srt.runtime_context import get_parallel

        print(f"[dsv4 rank {get_parallel().tp_rank}] {msg}", flush=True)


def _tiny_config(tp_world):
    # The TP attention patch gives each rank one o-group worth of heads, so
    # the tiny model uses one head per rank and one o-group per rank; that
    # keeps the sharded per-group linear dimensions consistent (the real
    # checkpoint relies on the same equality, o_groups == tp_size == 8).
    return DeepseekV4Config(
        num_hidden_layers=2,
        hidden_size=256,
        moe_intermediate_size=128,
        num_attention_heads=tp_world,
        # The DSV4 KV pool asserts the real 448+64 split, so keep the real
        # head shape here even though the tiny model does not use the pool.
        head_dim=512,
        qk_rope_head_dim=64,
        q_lora_rank=64,
        n_routed_experts=8,
        num_experts_per_tok=2,
        o_groups=tp_world,
        o_lora_rank=32,
        index_n_heads=4,
        # Must cover the 64-channel rope slice: apply_rotary_pos_emb rotates
        # the *trailing* rope dims of the indexer head.
        index_head_dim=128,
        index_topk=8,
        hc_mult=2,
        hc_sinkhorn_iters=3,
        # The reference indexer windows the prompt by this rate; with the default
        # CSA rate of 4 a prompt shorter than 4 tokens produces zero windows and
        # the TPU matmul over the empty window set raises SIGFPE. Rate 2 keeps
        # the usual (non-degenerate) window path for the shortest warmup prompt.
        compress_rates={
            "compressed_sparse_attention": 2,
            "heavily_compressed_attention": 128,
        },
        sliding_window=16,
        vocab_size=1024,
        attention_dropout=0.0,
        layer_types=["compressed_sparse_attention", "heavily_compressed_attention"],
        mlp_layer_types=["hash_moe", "moe"],
        rope_theta=10000.0,
    )


def _tp_reduce():
    """Partial-sum reduce for ``dsv4_tpu.tp``.

    When TP spans the whole world, reduce on the default process group: that
    communicator is the one ``init_process_group`` built and the only one
    validated at 8 ranks here. A narrower TP falls back to the TP group SGLang
    built. The returned callable may return None; ``_sum_all_reduce`` ignores it.
    """
    import torch.distributed as dist

    par = get_parallel()
    if (
        par.tp_size > 1
        and dist.is_initialized()
        and dist.get_world_size(par.tp_group.device_group)
        == dist.get_world_size()
    ):
        _trace("reducing on the default group")

        def _reduce(t):
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            return t

        return _reduce
    return par.tp_group.all_reduce


def _host_ints(host_list, device_tensor):
    """Per-request lengths: SGLang usually caches them on the host, but an
    extend batch built through some paths only fills the device tensor."""
    if host_list is not None:
        return list(host_list)
    return device_tensor.cpu().tolist()


class _LenCache(DynamicCache):
    """DynamicCache reporting a fixed length, for mask construction only."""

    def __init__(self, config, seq_len):
        super().__init__(config=config)
        self._len = seq_len

    def get_seq_length(self, layer_idx=0):
        return self._len

    def get_mask_sizes(self, query_length, layer_idx):
        return self._len + query_length, 0


class DeepseekV4ForCausalLM(nn.Module):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self._tiny = os.environ.get("DSV4_SGL_TINY") == "1"
        self._tp_rank = get_parallel().tp_rank
        if os.environ.get("DSV4_SGL_TRACE"):
            import torch_tpu

            print(f"[dsv4] pid={os.getpid()} tp_rank={self._tp_rank} "
                  f"open_chip={torch_tpu.tpu.current_device()} target={self._device()}",
                  flush=True)
        self._tp_world = get_parallel().tp_size
        if self._tiny:
            config = _tiny_config(self._tp_world)
        path = get_server_args().model_path or _CKPT_DEFAULT
        if not isinstance(config, DeepseekV4Config):
            # SGLang resolves model_type "deepseek_v4" to a V3-schema alias
            # (hf_transformers/common.py); the HF V4 layers read V4-only
            # fields it never sets (layer_types, compress_rates, ...), so
            # rebuild the real config from the checkpoint's config.json.
            config = DeepseekV4Config.from_pretrained(path)
        self.config = config
        config._attn_implementation_internal = "eager"
        tp.set_all_reduce(_tp_reduce())
        ck = None
        if not self._tiny:
            ck = checkpoint.Checkpoint(path)
        # The loader holds a device context; build on the host and upload the
        # shards explicitly (`model.to(device)` corrupts weights here).
        with torch.device("cpu"):
            self._build(ck)
        # Per-request KV, keyed by SGLang request id: a batch can hold several
        # requests, and each needs its own `DynamicCache`.
        self._caches = {}
        self._breakdown = {}

    # -- construction -------------------------------------------------
    def _build(self, ck):
        dtype = torch.bfloat16
        self._embed = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        self._embed = self._embed.eval().to(dtype)
        if ck is not None:
            ck.assign(self._embed, "weight", "embed.weight")
        loader.upload(self._embed, self._device())

        self._layers = []
        for idx in range(self.config.num_hidden_layers):
            layer = hf.DeepseekV4DecoderLayer(self.config, idx).eval().to(dtype)
            if ck is not None:
                tp.load_layer(ck, layer, idx, self.config, self._tp_rank, self._tp_world)
            tp.shard_layer(layer, self.config, self._tp_rank, self._tp_world)
            loader.upload(layer, self._device())
            if os.environ.get("DSV4_SGL_BREAKDOWN") == "1":
                self._time_module(layer.self_attn, "attn")
                self._time_module(layer.mlp, "mlp")
            self._layers.append(layer)

        self._rotary = hf.DeepseekV4RotaryEmbedding(self.config).eval()
        self._norm = hf.DeepseekV4RMSNorm(
            self.config.hidden_size, eps=self.config.rms_norm_eps
        ).eval().to(dtype)
        self._hc_head = hf.DeepseekV4HyperHead(self.config).eval()
        self._head = nn.Linear(
            self.config.hidden_size, self.config.vocab_size, bias=False
        ).eval().to(dtype)
        if ck is not None:
            ck.assign(self._norm, "weight", "norm.weight")
            ck.assign(self._hc_head, "hc_fn", "hc_head_fn")
            ck.assign(self._hc_head, "hc_base", "hc_head_base")
            ck.assign(self._hc_head, "hc_scale", "hc_head_scale")
            ck.assign(self._head, "weight", "head.weight")
        for m in (self._rotary, self._norm, self._hc_head, self._head):
            loader.upload(m, self._device())

    def _time_module(self, mod, name):
        """Accumulate `mod`'s wall time into ``self._breakdown[name]``."""
        orig = mod.forward

        def timed(*args, **kwargs):
            tic = time.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                self._breakdown[name] = (
                    self._breakdown.get(name, 0.0) + time.perf_counter() - tic
                )

        mod.forward = timed

    def _device(self):
        return f"tpu:{self._tp_rank}"

    def load_weights(self, weights=None):
        # Nothing to read: every parameter was filled from the FP8 checkpoint
        # in __init__, and the SGLang iterator would only re-read 274 GB.
        pass

    # -- forward ------------------------------------------------------
    def forward(self, input_ids, positions, forward_batch, **kwargs):
        mode = forward_batch.forward_mode
        rids = forward_batch.rids
        if rids is None:
            rids = [f"slot{i}" for i in range(len(forward_batch.seq_lens))]
        ids_flat = input_ids.view(-1)
        if ids_flat.device.type != "cpu":
            # Split per request on the host: the TPU backend need not support
            # slicing a device tensor, and `_stage` re-uploads each row.
            ids_flat = ids_flat.cpu()
        # The scheduler's own per-token positions are the only authority on where
        # a request is. The fused decode keeps its keys in the op's window and
        # never calls cache.update, so DynamicCache.get_seq_length() stalls at
        # the prefill length and decodes every token at the same position.
        if positions is None:
            raise RuntimeError("forward needs positions to place each token")
        pos_host = positions.cpu().tolist()
        if mode.is_decode():
            lens = [1] * len(rids)
            fresh = [False] * len(rids)
        elif mode.is_extend():
            lens = _host_ints(forward_batch.extend_seq_lens_cpu,
                              forward_batch.extend_seq_lens)
            prefix = _host_ints(forward_batch.extend_prefix_lens_cpu,
                                forward_batch.extend_prefix_lens)
            # A prefill with no prefix starts the request's cache over; a chunked
            # continuation (prefix > 0) appends to the cache built by earlier
            # chunks.
            fresh = [p == 0 for p in prefix]
        else:
            # Idle batches never sample; run one dummy step per slot.
            lens = [1] * len(rids)
            fresh = [True] * len(rids)
        _trace(f"forward mode={mode} rids={rids} lens={lens} fresh={fresh}")

        logits_rows = []
        with retain.Guard() as guard:
            self._probe_collective()
            if mode.is_decode() and len(rids) > 1:
                caches = [self._cache_for(rid) for rid in rids]
                if tp.batch_decode_ok(self._layers, caches):
                    logits = self._forward_batch(ids_flat, caches, guard, pos_host)
                    self._prune_caches(rids)
                    return LogitsProcessorOutput(next_token_logits=logits)
            if mode.is_extend() and len(rids) > 1 and all(fresh):
                rows = []
                off = 0
                for n in lens:
                    rows.append(ids_flat[off : off + n])
                    off += n
                caches = [DynamicCache(config=self.config) for _ in rids]
                if tp.batch_prefill_ok(self._layers, lens, caches):
                    for rid, c in zip(rids, caches):
                        self._caches[rid] = c
                    rows_out = self._forward_extend_batch(rows, caches, guard, pos_host)
                    logits = torch.cat([r.unsqueeze(0) for r in rows_out], 0).to(
                        self._device()
                    )
                    self._prune_caches(rids)
                    return LogitsProcessorOutput(next_token_logits=logits)
            off = 0
            for rid, n, is_fresh in zip(rids, lens, fresh):
                row = ids_flat[off : off + n]
                past_r = int(pos_host[off])
                off += n
                logits_rows.append(self._forward_seq(rid, row, is_fresh, guard, past_r))
        self._prune_caches(rids)
        # A one-request batch is the common case and needs no copy. For several,
        # concatenate on the host: the TPU op set this stack validates does not
        # include a device-side cat, and the round trip is negligible beside the
        # body itself.
        if len(logits_rows) == 1:
            logits = logits_rows[0]
        else:
            logits = torch.cat([r.cpu() for r in logits_rows], 0).to(self._device())
        return LogitsProcessorOutput(next_token_logits=logits)

    def _cache_for(self, rid):
        cache = self._caches.get(rid)
        if cache is None:
            cache = DynamicCache(config=self.config)
            self._caches[rid] = cache
        return cache

    def _forward_batch(self, ids_flat, caches, guard, pos_host):
        """One pass for the whole decode batch, one row per request.

        Every request keeps its own cache; the layers take the list and each
        attention row comes from its own request's window and compressed
        entries, so a decode step costs one traversal instead of one per
        request.
        """
        b = len(caches)
        ids = patches._stage(ids_flat.view(b, 1), self._device())
        past = torch.tensor(pos_host[:b], dtype=torch.long)
        pos = patches._stage(past.unsqueeze(1), self._device())
        hs = self._embed(ids)
        hs = hs.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()
        hs = self._run_layers(hs, ids, pos, None, caches, guard)
        logits = self._head(self._norm(self._hc_head(hs)))
        return logits[:, -1].float()

    def _forward_extend_batch(self, rows, caches, guard, pos_host):
        """One pass for several fresh prefills, packed end to end.

        Attention runs per request segment (each needs its own cache and mask);
        the projections, MoE and stream mixes run once for every packed token,
        which is what makes a layer read its expert weights once instead of
        once per request. Returns each request's last-position logits.
        """
        lens = [r.numel() for r in rows]
        ids = patches._stage(torch.cat(rows).view(1, -1), self._device())
        offs, off = [], 0
        for n in lens:
            offs.append(int(pos_host[off]))
            off += n
        pos = torch.cat([torch.arange(n) + p for n, p in zip(lens, offs)])
        pos_dev = patches._stage(pos.view(1, -1), self._device())
        masks = [self._make_mask(n, p)[1] for n, p in zip(lens, offs)]
        segs, off = [], 0
        for n in lens:
            segs.append((off, off + n))
            off += n
        hs = self._embed(ids)
        hs = hs.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()
        packed = tp.PackedBatch(caches, segs, masks)
        hs = self._run_layers(hs, ids, pos_dev, masks, packed, guard)
        logits = self._head(self._norm(self._hc_head(hs)))
        return [logits[0, e - 1].float() for _s, e in segs]

    def _forward_seq(self, rid, row, fresh, guard, past):
        """Run one request's `row` new tokens at position `past`; returns its
        last-position logits."""
        ids = patches._stage(row.view(1, -1), self._device())
        cache = self._cache_for(rid)
        if fresh:
            cache = DynamicCache(config=self.config)
            self._caches[rid] = cache
        hs = self._embed(ids)
        hs = hs.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()
        pos, mask = self._make_mask(ids.shape[1], past)
        hs = self._run_layers(hs, ids, pos, mask, cache, guard)
        logits = self._head(self._norm(self._hc_head(hs)))
        _trace(f"head done rid={rid} logits={tuple(logits.shape)}")
        return logits[:, -1].float()

    def _prune_caches(self, rids):
        # Nothing tells the adapter when a request finishes (``DynamicCache`` is
        # ours, not SGLang's pool), so bound the dict and keep the live batch.
        if len(self._caches) <= 16:
            return
        live = set(rids)
        self._caches = {
            k: v for k, v in self._caches.items() if k in live
        }

    _probed = False

    def _probe_collective(self):
        """One all-reduce of ones on first call: separates "SCCL group is
        unusable here" from "some op inside the model hangs". The sum must come
        back as the TP world size on every rank."""
        if self._probed or self._tp_world == 1:
            return
        self._probed = True
        # SCCL binds its comm to the process-wide current device, so a mismatch
        # here is the difference between a working reduce and a silent hang.
        _trace(
            f"probe device {self._device()} current={torch.tpu.current_device()}"
        )
        t = torch.ones(4, dtype=torch.float32, device=self._device())
        _trace("probe all_reduce begin")
        tp._sum_all_reduce(t)
        # The collective enqueues and returns; the wait happens on the tensor's
        # own device, which is where test_all_reduce.py also waits (via .cpu()).
        _trace("probe reduce enqueued")
        vals = t.cpu().tolist()
        _trace(f"probe all_reduce done {vals}")

    def _make_mask(self, seq, past):
        pos = torch.arange(seq).unsqueeze(0) + past
        mask = create_sliding_window_causal_mask(
            config=self.config,
            inputs_embeds=torch.zeros(1, seq, self.config.hidden_size),
            attention_mask=None,
            past_key_values=_LenCache(self.config, past),
            position_ids=pos,
        )
        return pos, mask

    def _run_layers(self, hs, ids, pos, mask, cache, guard):
        pe = {
            k: self._rotary(hs, position_ids=pos, layer_type=k)
            for k in ("main", "compress")
        }
        _trace("pe done")
        if isinstance(mask, list):
            mask_dev = [patches._stage(m, hs.device) for m in mask]
        else:
            mask_dev = None if mask is None else patches._stage(mask, hs.device)
        timing = os.environ.get("DSV4_SGL_TIMING") == "1"
        # Draining the retain guard every layer is worth 5x on a decode step
        # (13.5 s -> 2.7 s at TP=8). Without it every intermediate of the
        # whole 43-layer step stays allocated, and the allocator's cost grows
        # with the live set -- per-layer time ramped 79 ms -> 677 ms down the
        # stack. Measured on serving, per-layer also beats every-4: 11.3 s vs
        # 13.4 s single-request, 23.5 s vs 28.4 s two concurrent (4 tokens).
        # `DSV4_SGL_FLUSH_LAYERS=0` restores the old behaviour.
        flush_every = int(os.environ.get("DSV4_SGL_FLUSH_LAYERS", "1"))
        self._breakdown = {}
        layer_ms = []
        for i, layer in enumerate(self._layers):
            _trace(f"layer {i} begin")
            tic = time.perf_counter() if timing else 0.0
            hs = layer(
                hs,
                input_ids=ids,
                position_embeddings=pe,
                position_ids=pos,
                attention_mask=mask_dev,
                past_key_values=cache,
            )
            if flush_every and (i + 1) % flush_every == 0:
                guard.flush()
            if timing:
                layer_ms.append((time.perf_counter() - tic) * 1000)
            _trace(f"layer {i} done")
        if timing:
            total = sum(layer_ms)
            print(
                f"[dsv4 rank {self._tp_rank}] forward {ids.shape[1]} tok: "
                f"layers {total:.0f} ms, avg {total / len(layer_ms):.0f} ms, "
                f"max {max(layer_ms):.0f} ms, "
                f"first {layer_ms[0]:.0f}, last {layer_ms[-1]:.0f}",
                flush=True,
            )
            if self._tp_rank == 0:
                # The per-layer spread is what says whether the cost tracks the
                # attention type or is uniform launch overhead.
                print(
                    "  per-layer ms: "
                    + " ".join(f"{v:.0f}" for v in layer_ms),
                    flush=True,
                )
                if self._breakdown:
                    print(
                        "  breakdown ms: "
                        + " ".join(
                            f"{k} {v * 1000:.0f}"
                            for k, v in sorted(self._breakdown.items())
                        ),
                        flush=True,
                    )
                if patches.SECT:
                    print(
                        "  sections ms: "
                        + " ".join(
                            f"{k} {v * 1000:.0f}"
                            for k, v in sorted(patches.SECT.items())
                        ),
                        flush=True,
                    )
                    patches.SECT.clear()
        return hs


EntryClass = DeepseekV4ForCausalLM
