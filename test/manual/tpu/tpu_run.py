"""Single-device inference smoke test on the SG2260E board.

Runs ``sgl.Engine`` on one TPU with greedy decoding and prints the generated
text, token ids and per-token latency.

    python tpu_run.py
    python tpu_run.py --model-path /data/models/Qwen3-0.6B --prompt "Hello"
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
    ap.add_argument("--device-id", type=int,
                    default=int(os.environ.get("SGLANG_TPU_DEVICE_ID", "0")))
    args = ap.parse_args()

    engine = sgl.Engine(
        model_path=args.model_path,
        tp_size=1,
        mem_fraction_static=0.6,
        max_running_requests=1,
        context_length=2048,
        base_gpu_id=args.device_id,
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
