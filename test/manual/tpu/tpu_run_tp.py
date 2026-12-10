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
                    default=int(os.environ.get("SGLANG_TPU_DEVICE_ID", "0")))
    args = ap.parse_args()

    engine = sgl.Engine(
        model_path=args.model_path,
        tp_size=args.tp_size,
        mem_fraction_static=0.6,
        max_running_requests=1,
        context_length=2048,
        base_gpu_id=args.device_id,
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
        print(
            f"trial{trial} DECODE STEP: "
            f"{elapsed / args.max_new_tokens * 1000:.1f} ms",
            flush=True,
        )
    engine.shutdown()
    print("EXIT=0", flush=True)


if __name__ == "__main__":
    main()
