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
