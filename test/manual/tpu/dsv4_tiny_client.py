"""Fire concurrent /generate requests at a DSV4 adapter server.

The serving bug this guards against: the adapter used to treat a forward's
whole ``input_ids`` as one sequence, so once two requests were in flight a
decode step returned one logits row for two requests and the scheduler raised
``IndexError`` in ``process_batch_result_decode``. One request at a time never
triggered it.

Token ids exercise the tokenizer-free (``--skip-tokenizer-init``) tiny server;
``--prompt`` exercises the real checkpoint's text path.

    python dsv4_client.py --port 30078
    python dsv4_client.py --port 30077 --prompt "The capital of France is" \
        --prompt "The capital of Italy is" --max-new-tokens 4
"""
import argparse
import json
import threading
import urllib.request

ID_PROMPTS = [[1, 7, 42, 100, 3], [9, 11, 13, 17, 19, 23, 29]]


def call(url, tag, body, out):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            out[tag] = json.load(r)
    except Exception as exc:  # noqa: BLE001 - report, don't mask
        out[tag] = f"{type(exc).__name__}: {exc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=30078)
    ap.add_argument("--prompt", action="append", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=4)
    args = ap.parse_args()

    url = f"http://127.0.0.1:{args.port}/generate"
    sampling = {"max_new_tokens": args.max_new_tokens, "temperature": 0.0}
    if args.prompt:
        bodies = [{"text": p, "sampling_params": sampling} for p in args.prompt]
    else:
        bodies = [{"input_ids": [ids], "sampling_params": sampling}
                  for ids in ID_PROMPTS]

    out = {}
    threads = [
        threading.Thread(target=call, args=(url, i, body, out))
        for i, body in enumerate(bodies)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for i in sorted(out):
        res = out[i]
        if not isinstance(res, dict):
            print(f"req{i}: FAILED {res}", flush=True)
            continue
        text = res.get("text")
        ids = res.get("output_ids")
        meta = res.get("meta_info") or {}
        print(
            f"req{i}: text={text!r} ids={ids} "
            f"e2e={meta.get('e2e_latency')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
