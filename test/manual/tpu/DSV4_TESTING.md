# DeepSeek-V4-Flash-FP8 on the SG2260E boards: tests and entry points

Companion to the bring-up README. Everything below runs by hand; nothing is
wired into pytest. The golden reference is always stock HF `transformers` in
bf16 on the CPU; the TPU side imports `dsv4_tpu/patches.py` first, which
rewrites every device op the backend gets wrong (the catalog is in that
module's docstring).

## Run commands

Qwen3-0.6B (in-process `sgl.Engine`, one board):

```bash
cd /workspace/sglang/test/manual/tpu
source tpu_env.sh
python tpu_lp16.py                       # --model-path defaults to /workspace/Qwen3-0.6B
```

DeepSeek-V4-Flash-FP8 (PP=8, one process per board; `tpu_lp16.py` is
single-device only and must not be used for this checkpoint):

```bash
cd /workspace/sglang/test/manual/tpu
source tpu_env.sh
torchrun --nproc_per_node 8 --nnodes 1 dsv4_pp8.py \
    --model /data/models/DeepSeek-V4-Flash-FP8 \
    --prompt "The capital of France is" --max-new 16
```

Budget: ~15-18 min to stream and dequantize each rank's layer slice, then
~20-110 s per decode step (the per-batch matmul fallback dominates).
All eight boards are busy for the whole run; the last run gave
`The capital of France is Paris.",\n    "The capital of France is Paris.` at
22.6 s/step.

## Tensor parallel through SGLang (Qwen3-0.6B, TP=2)

The engine's TP path (`sgl.Engine(tp_size=2)` and `sglang.launch_server --tp 2`)
now runs on the boards: each scheduler rank binds to `base_gpu_id + tp_rank`
and the ranks join one SCCL process group.

```bash
cd /workspace/sglang/test/manual/tpu
source tpu_env.sh
USE_PPL=0 python tpu_tp.py --tp-size 2          # in-process Engine
USE_PPL=0 python -m sglang.launch_server --model-path /data/models/Qwen3-0.6B \
    --tp 2 --port 30001 --mem-fraction-static 0.6 --max-running-requests 1
```

`The capital of France is` -> ` Paris. The capital` at TP=2, identical to TP=1.
Decode step 385 ms (TP=2) vs 424 ms (TP=1) for batch 1 on this small model.

What had to change (all in `python/sglang/srt/`):

- `platforms/device_mixin.py`, `distributed/parallel_state.py`: the device
  backend is `sccl`, and every `new_group` needs a
  `torch_tpu.ProcessGroupSCCLOptions()` (the creator rejects `None`).
- `distributed/parallel_state.py`: `GroupCoordinator.all_reduce` /
  `all_gather_into_tensor` fall back to the plain c10d entry points; the
  custom `sglang::inplace_all_reduce` / `reg_all_gather_into_tensor` ops are
  CUDA-only.
- `platforms/tpu.py`: `torch._dynamo.config.disable = True` in `init_backend`
  (inductor has no `tpu` backend, and a compile attempt aborts the scheduler).
- `layers/vocab_parallel_embedding.py`: `get_masked_input_and_mask` must not
  multiply by a bool mask. On this device `int * [True, False]` returns
  unrelated values while the comparisons themselves are correct, so the
  out-of-shard ids are zeroed with `torch.where` instead
  (`unittest/tpu_embed_mask.py` is the standalone check).
- `entrypoints/openai/{audio_chunking,streaming_asr}.py`,
  `openai/realtime/session.py`: `soundfile` is imported lazily; it is not a
  declared dependency, and the server entrypoint failed to import without it.

Collective behaviour was checked separately with
`unittest/tpu_sccl_group.py` (subgroup `all_reduce` over 20 fresh inputs and
`all_gather_into_tensor`, both exact). SCCL's `Work::wait()` is a no-op, but
stream ordering was enough here: adding `torch.tpu.synchronize()` after every
collective changed neither the tokens nor the step time.

## Tensor parallel (TP=8)

Same eight boards, but every rank holds a slice of every layer instead of a
different set of layers, so a decode step needs no pipelining and the whole
model is resident (`dsv4_tpu/tp.py`):

```bash
cd /workspace/sglang/test/manual/tpu
source tpu_env.sh
torchrun --nproc_per_node 8 --nnodes 1 dsv4_tp8.py --prompt "The capital of France is" --max-new 16
```

Sharding plan: rank `r` owns 8 of the 64 query heads plus o-group `r` (the
`o_a` row block and the `o_b` column block of that group), 32 of the 256
routed experts (expert-parallel: routing is replicated, each rank keeps only
its own assignments), and a row/column slice of the shared expert. The single
KV head, compressors, indexer, router, HC mixers, norms and the embed/head
matrices are replicated. Each sub-layer ends in one `all_reduce` of the two
partial sums.

| file | coverage | run |
|---|---|---|
| `unittest/dsv4_tp8_layer.py [idx]` | one real layer, sharded and all-reduced, against the unsharded CPU reference. Layer 2 (hash-MoE + CSA): cos 0.999910; layer 3 (top-k MoE + HCA): cos 0.997152 | `torchrun --nproc_per_node 8 ... unittest/dsv4_tp8_layer.py 2` |
| `unittest/dsv4_tp8_layer_diag.py [idx]` | same layer split into attention / routed experts / shared expert / HC mix, with per-rank routed rms. `DSV4_DIAG_SKIP_CPU=1` skips the CPU reference | `... unittest/dsv4_tp8_layer_diag.py 2` |
| `unittest/dsv4_tp8_smoke.py [idx]` | tiny random model (no checkpoint I/O, seconds): exercises pure sharding mechanics, never `load_layer` | `... unittest/dsv4_tp8_smoke.py` |
| `unittest/dsv4_tp8_allreduce3.py` | SCCL `all_reduce(SUM)` over the widths the TP path sums, bf16 and fp32, with dtype-sized tolerances | `... unittest/dsv4_tp8_allreduce3.py` |

Measured 2026-12-08: 43 layers on every board at ~55 s each (~31 min to build,
against 15-18 min for a PP stage), then ~145 s per decode step -- slower per
step than PP=8's 22.6 s, because PP already split the layers eight ways while
TP runs all 43 on every board and adds two collectives with a full device sync
each per layer (86 per step). The first tokens are identical to the PP golden
output: `The capital of France is Paris.",`.

Summing the partials in fp32 instead of bf16 was tried and does not help
(layer 2: cos 0.999899 vs 0.999910), so the residual error is not in the
collective accumulation.

Two failure modes worth knowing, both of which look like "the collective is
broken":

- **A killed rank poisons the group.** Ranks that are SIGTERMed mid-run leave
  the surviving processes reading `-inf`/NaN and per-rank-diverging values out
  of later collectives. `import torch_tpu` and `device_count` still work, and
  a fresh *single*-rank test still passes. Check `unittest/dsv4_board_ping.py`
  before believing an `all_reduce` result; recovery is a hardware reset, which
  only the operator can do.
- **A silent zero is a loading bug, not a math bug.** `tp.load_layer` writes
  into the full-size tensors and `tp.shard_layer` narrows them afterwards, so
  a slice must be written at the *global* offset (`q_b` rows `r*8*hd`, expert
  `e` at row `e`, shared rows `r*256`, ...). Writing the expert block at local
  rows `0..31` on every rank left ranks 1-7 with uninitialized rows: routing
  still matched, the kernels still ran, and the `all_reduce` still summed
  correctly, so the only symptom was a layer at cos 0.89. Set
  `DSV4_TP_EXP_DEBUG=1` to print each rank's base/row count and the max
  absolute value of its first expert weight.

## Layer-level comparison (real checkpoint weights)

These load one layer out of the FP8 checkpoint (`dsv4_tpu/checkpoint.py`),
run it on CPU and on `tpu:0` with identical inputs, and print cosine/maxdiff
per stage. They are the main tools when changing `patches.py`.

| file | coverage | run |
|---|---|---|
| `dsv4_layer_real.py [idx]` | whole decoder layer, 3 repeats, asserts cos > 0.99. Layer 0 = hash-MoE + sliding window, 2 = hash-MoE + CSA, 3 = top-k MoE + HCA | `python dsv4_layer_real.py 2` |
| `dsv4_decoder_ops.py [idx]` | every stage of the decoder block (`attn_hc` -> `input_layernorm` -> `self_attn` -> `mix1` -> `ffn_hc` -> ... -> `mix2`) | `python dsv4_decoder_ops.py 2` |
| `dsv4_csa_ops.py [idx]` | CSA attention internals (`q_res` ... `kv`, compressor `ckv`/`bias`) plus the attention core step by step (q@kv, mask, softmax, p@o) | `python dsv4_csa_ops.py 2` |
| `dsv4_layer2_ops.py [idx]` | per-submodule output comparison, the earlier coarser version of `dsv4_decoder_ops.py` | `python dsv4_layer2_ops.py 2` |

Known-good reference numbers: layer 0 cos 0.99993, layer 2 cos 0.99988,
layer 3 cos 0.9968 (bf16 top-k routing differences); every stage of layer 2
matches CPU. A stage that drops below ~0.99 points at the patch covering it;
the printed `maxdiff` says whether it is a rounding issue (1e-2) or a broken
op (1e2+ or NaN).

## Operator validation

| file | what it proves |
|---|---|
| `dsv4_tpu_test.py` | tiny random model, prefill and decode vs CPU: argmax match, cos above bf16 tolerance, and bit-identical repeats (the `retain.Guard` allocator-lifetime check) |
| `dsv4_smoke.py` | first, smallest CPU-vs-TPU model comparison |
| `dsv4_opcheck.py <op>` | availability of each needed op; one op per child process because some failures are hard aborts |
| `dsv4_opnum.py` | numerical correctness (not just availability) of candidate ops |
| `dsv4_patch_verify.py` | the patch rewrites themselves on device: batched matmul, dtype promotion, pow/square, softmax dim |
| `dsv4_patch_cpu_check.py` | host-only: patched forward vs reference forward, both on CPU; isolates bugs in the patches from bugs in the board |
| `dsv4_softmax_probe.py` | which softmax forms the backend gets right (`dim=-1` vs interior dims) |
| `dsv4_rotary_probe.py` | `apply_rotary_pos_emb` and its parts vs host |
| `dsv4_strided_probe.py` | RMSNorm and rotary on non-contiguous inputs |
| `dsv4_board_ping.py` | two-line device sanity check per board (use after a wedge/reset) |

## Kernel mode (USE_PPL) is per-path

`torch_tpu` reads `USE_PPL` at process start; on sg2260e the default is 1.

- **SGLang/Qwen path: run with `USE_PPL=0`.** Under the PPL kernels,
  Qwen3-0.6B greedy decoding returns garbage and is nondeterministic; on the
  tpudnn path it is bit-exact against the CPU golden.
- **DSV4 HF path: the default `USE_PPL=1` is what the layer suite was
  validated on.** Measured on `dsv4_raw_ops.py` (same probe in both modes):
  under tpudnn, mixed-dtype binary ops, batched/bmm/broadcast matmul, plain
  fp32 matmul, `stack` of 32/64 and all unary ops (incl. the `_sqrt_softplus`
  chain) are exact, while interior-dim softmax is still wrong and `F.linear`
  with a transposed fp32 weight hard-asserts (`transpose == 0`). Negative-base
  `pow` is wrong under PPL=1; its tpudnn behaviour has not been re-measured on
  a clean board yet (the first attempt ran on a wedged one).
- Beware a wedged board: after any process is killed inside a device op, the
  next process hangs at its first device call. That was once mistaken for a
  `pow` hang; check `dsv4_board_ping.py` before trusting a new failure.
- Do not export `USE_PPL` globally in `tpu_env.sh`; pass it per run.

`dsv4_raw_ops.py` groups: `binary softmax matmul fp32 stack topk pow`; `pow`
runs last because a negative base wedges the board on tpudnn.

## Reproducing a PP stage without eight ranks

`dsv4_stage_repro.py` builds stage 7 (layers 38..42, last rank) in a single
process via `dsv4_pp8.build_stage`, stages random activations, and runs
`forward_stage`. It can optionally join a one-rank SCCL group and replay the
broadcast that precedes the stage; that mode is what exposed the routing
readback hazard (`.cpu()` issued while the `topk` kernel was still running
returns allocator poison as expert ids -> `IndexError: index 0x08080808...`).

## Determinism and lifetime debugging

These exist because device tensors do not keep host sources alive during async
H2D copies (`patches._stage`) and because the allocator reuses buffers across
ops (`retain.Guard`). Keep them around when a result drifts run to run.

- `dsv4_det.py` - first module whose output differs between two identical forwards
- `dsv4_chain_det.py` - full chain walked manually twice, per-stage diff
- `dsv4_depth_det.py` - bisect drift by truncating the model to k layers
- `dsv4_layer_det.py` - is a single decoder layer repeatable on fixed inputs
- `dsv4_layer2_det.py` - layer 0 twice with layer 1 work in between
- `dsv4_mod_probe.py` / `dsv4_leftover_probe.py` - per-module churn and A/B/A tests
- `dsv4_trace.py` - print before each module to name the one that aborts

`dsv4_smoke_cfg.py` builds the tiny config shared by the probes in this group.

## Suggested loop when optimizing

1. Edit `dsv4_tpu/patches.py` (or the eventual C++ `aten` fix).
2. `python dsv4_patch_cpu_check.py` - free, catches patch logic bugs.
3. `python dsv4_patch_verify.py` - the rewritten ops on device.
4. `python dsv4_decoder_ops.py 2 && python dsv4_layer_real.py 0` - stage-level
   and layer-level exactness.
5. `torchrun --nproc_per_node 8 ... dsv4_pp8.py --max-new 3` - end-to-end smoke
   (~18 min, prints the three greedy tokens).
