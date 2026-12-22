"""Multi-rank (tensor parallel) inference on the SG2260E boards.

    source tpu_env.sh
    python tpu_tp.py --tp-size 2

Each TP rank is a scheduler subprocess that must bind to its own board, and
the ranks must join one SCCL process group (see /workspace/test_all_reduce.py
for the standalone form of the same collective).
"""
import argparse
import os
import time

# The TPU platform plugin activates on SGLANG_USE_TPU=1 (or a PPL_PROJECT_ROOT
# in the environment); without it SGLang reports "No accelerator ... or platform
# plugin is available" before any TPU code runs. Default it here, before
# sglang resolves the platform at import time.
os.environ.setdefault("SGLANG_USE_TPU", "1")

import sglang as sgl

DEFAULT_MODEL = "/data/models/Qwen3-0.6B"
DEFAULT_PROMPT = "The capital of France is"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--tp-size", type=int, default=2)
    ap.add_argument("--device-id", type=int,
                    default=int(os.environ.get(
                        "LOCAL_RANK",
                        os.environ.get("SGLANG_TPU_DEVICE_ID", "0"))))
    # SGLang sizes its KV pool from this; the pool must fit beside the sharded
    # weights (DSV4's checkpoint needs ~0.62 here).
    ap.add_argument("--mem-fraction-static", type=float, default=0.6)
    ap.add_argument("--overlap", action="store_true",
                    help="keep the overlap scheduler (default: disabled for TPU)")
    # DeepSeek-V4 routes experts per rank; the in-tree port keeps the routed
    # experts expert-parallel, so ep_size defaults to tp_size for it.
    ap.add_argument("--ep-size", type=int, default=None)
    ap.add_argument("--context-length", type=int, default=2048)
    ap.add_argument("--disable-radix-cache", action="store_true")
    ap.add_argument(
        "--disable-chunked-prefix-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="chunked prefix cache is auto-disabled on TPU; pass explicitly to "
        "avoid hanging",
    )
    ap.add_argument("--watchdog-timeout", type=float, default=1800)
    ap.add_argument(
        "--loader-extra-config",
        default=None,
        help="JSON dict passed as --model-loader-extra-config; defaults to a "
        "single-threaded loader for Large checkpoints (every TP rank walks "
        "the whole checkpoint, and N ranks x (threads+1) shards of host RAM "
        "overflows the host).",
    )
    args = ap.parse_args()
    if args.loader_extra_config is None:
        import json

        extra = json.dumps({"enable_multithread_load": False})
    else:
        extra = args.loader_extra_config
    if args.ep_size is None:
        args.ep_size = args.tp_size if "DeepSeek-V4" in os.path.basename(
            args.model_path.rstrip("/")
        ) else 1
    # The platform reconciles base_gpu_id with SGLANG_TPU_DEVICE_ID (which
    # tpu_env.sh exports as 0); pin it to the chip this run asks for so a
    # sourced env file cannot move a --device-id 2 job onto chip 0.
    os.environ["SGLANG_TPU_DEVICE_ID"] = str(args.device_id)

    if args.tp_size > 1:
        # tpudnnSetupC2CTopology() reads the rank table from LOCAL_WORLD_SIZE,
        # which the spawned schedulers inherit from us. torchrun sets it; a
        # bare sgl.Engine launch does not, and the C2C topology then has no
        # chip map, so the first collective hangs on every rank.
        os.environ.setdefault("LOCAL_WORLD_SIZE", str(args.tp_size))

    engine = sgl.Engine(
        model_path=args.model_path,
        tp_size=args.tp_size,
        ep_size=args.ep_size,
        mem_fraction_static=args.mem_fraction_static,
        max_running_requests=1,
        context_length=args.context_length,
        base_gpu_id=args.device_id,
        disable_radix_cache=args.disable_radix_cache,
        disable_chunked_prefix_cache=args.disable_chunked_prefix_cache,
        # The overlap scheduler runs the forward on a second stream; torch_tpu
        # has no event/stream interplay with SCCL, so keep it single-threaded.
        disable_overlap_schedule=not args.overlap,
        watchdog_timeout=args.watchdog_timeout,
        model_loader_extra_config=extra,
        log_level="info",
    )
    for trial in range(2):
        tic = time.perf_counter()
        out = engine.generate(
            args.prompt,
            {"temperature": 0.0, "max_new_tokens": args.max_new_tokens},
            return_logprob=True,
        )
        elapsed = time.perf_counter() - tic
        ids = [t[1] for t in out["meta_info"]["output_token_logprobs"]]
        print(f"trial{trial} TEXT: {out['text']!r}", flush=True)
        print(f"trial{trial} IDS : {ids}", flush=True)
        from sglang.srt.environ import envs

        if envs.SGLANG_DSV4_TPU_DEBUG.get():
            with open("/tmp/real_dbg.log", "a") as f:
                f.write(f"trial{trial} TEXT: {out['text']!r}\n")
                f.write(f"trial{trial} IDS : {ids}\n")
        print(
            f"trial{trial} DECODE STEP: "
            f"{elapsed / args.max_new_tokens * 1000:.1f} ms",
            flush=True,
        )
    engine.shutdown()
    print("EXIT=0", flush=True)


if __name__ == "__main__":
    main()
