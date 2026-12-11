"""Exercise the DSV4 SGLang adapter on random tiny weights (no checkpoint I/O).

    source tpu_env.sh
    USE_PPL=1 DSV4_SGL_TINY=1 SGLANG_EXTERNAL_MODEL_PACKAGE=dsv4_sgl \
      python tpu_tiny_engine.py --tp-size 1

The model is two random layers behind the class name SGLang resolves, so this
only checks the plumbing (registry, ModelRunner, sampling, KV bookkeeping), not
numerics. Token ids go straight in, so the tokenizer is skipped.
"""
import argparse
import os
import time

import sglang as sgl

TINY_MODEL = "/tmp/dsv4tiny"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=TINY_MODEL)
    ap.add_argument("--tp-size", type=int, default=1)
    # Under torchrun each rank owns the chip named by LOCAL_RANK; tpu_env.sh
    # exports SGLANG_TPU_DEVICE_ID=0, which would otherwise pin every rank to
    # chip 0.
    ap.add_argument("--device-id", type=int,
                    default=int(os.environ.get(
                        "LOCAL_RANK",
                        os.environ.get("SGLANG_TPU_DEVICE_ID", "0"))))
    ap.add_argument("--watchdog-timeout", type=float, default=300.0)
    # SGLang sizes its own KV pool from this; the DSV4 adapter keeps the cache in
    # HF objects, but the pool must still fit beside the sharded weights (the
    # real checkpoint needs ~0.62 here).
    ap.add_argument("--mem-fraction-static", type=float,
                    default=float(os.environ.get("DSV4_MEM_FRACTION_STATIC", "0.02")))
    # Text mode exercises the tokenizer and prints decoded text, so the output
    # can be compared against the validated dsv4_tp8.py golden.
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=4)
    ap.add_argument("--input-ids", default=None,
                    help="comma-separated token ids for the tokenizer-free path")
    ap.add_argument("--overlap", action="store_true",
                    help="keep the overlap scheduler (default: disabled for TPU)")
    ap.add_argument("--trials", type=int, default=2,
                    help="repeat the same request; greedy ids must not change")
    ap.add_argument("--logprob", action="store_true",
                    help="also print the picked tokens' logprobs")
    args = ap.parse_args()

    if args.tp_size > 1:
        # tpudnnSetupC2CTopology() reads the rank table from LOCAL_WORLD_SIZE,
        # which the spawned schedulers inherit from us. torchrun sets it; a
        # bare sgl.Engine launch does not, and the C2C topology then has no
        # chip map, so the first collective hangs on every rank.
        os.environ.setdefault("LOCAL_WORLD_SIZE", str(args.tp_size))

    engine = sgl.Engine(
        model_path=args.model_path,
        tp_size=args.tp_size,
        mem_fraction_static=args.mem_fraction_static,
        max_running_requests=1,
        context_length=64,
        base_gpu_id=args.device_id,
        skip_tokenizer_init=args.prompt is None,
        disable_radix_cache=True,
        # The overlap scheduler runs the forward on a second stream; torch_tpu
        # has no event/stream interplay with SCCL, so keep it single-threaded.
        disable_overlap_schedule=not args.overlap,
        watchdog_timeout=args.watchdog_timeout,
        log_level="info",
    )
    if args.prompt is not None:
        request = {"prompt": args.prompt}
    else:
        ids = [1, 7, 42, 100, 3]
        if args.input_ids:
            ids = [int(t) for t in args.input_ids.split(",")]
        request = {"input_ids": ids}
    for trial in range(args.trials):
        tic = time.perf_counter()
        out = engine.generate(
            **request,
            sampling_params={
                "temperature": 0.0,
                "max_new_tokens": args.max_new_tokens,
            },
            return_logprob=args.logprob,
        )
        elapsed = time.perf_counter() - tic
        # With skip_tokenizer_init there is no decoded text to report.
        print(f"trial{trial} TEXT: {out.get('text')!r}", flush=True)
        print(f"trial{trial} IDS : {out.get('output_ids')}", flush=True)
        if args.logprob:
            lps = out["meta_info"]["output_token_logprobs"]
            print(f"trial{trial} LPS : {[(round(t[0], 3), t[1]) for t in lps]}", flush=True)
        print(f"trial{trial} STEP: {elapsed / args.max_new_tokens * 1000:.1f} ms", flush=True)
    engine.shutdown()
    print("EXIT=0", flush=True)


if __name__ == "__main__":
    main()
