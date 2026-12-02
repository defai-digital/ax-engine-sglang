"""Measure fixed-output Tendem throughput on an OpenAI-compatible completions endpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen


def measure(prompts, indices, clients, url, model, *, send_seed=True):
    def complete(index):
        payload = dict(model=model, prompt=prompts[index], max_tokens=128, temperature=0,
                       ignore_eos=True, stream=False)
        if send_seed:
            payload["seed"] = 42
        request = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        start = time.perf_counter()
        with urlopen(request, timeout=360) as response:
            result = json.load(response)
        elapsed = time.perf_counter() - start
        choice = result["choices"][0]
        tokens = result["usage"]["completion_tokens"]
        if tokens != 128 or choice["finish_reason"] != "length" or not choice["text"]:
            raise ValueError(f"Prompt {index} returned {tokens} tokens, finish reason {choice['finish_reason']}")
        digest = hashlib.sha256(choice["text"].encode()).hexdigest()
        return dict(index=index, tokens=tokens, seconds=elapsed, text_sha256=digest)

    with ThreadPoolExecutor(clients) as pool:
        start = time.perf_counter()
        rows = list(pool.map(complete, indices))
        wall = time.perf_counter() - start
    return dict(c=clients, wall_s=wall, tok_s=sum(row["tokens"] for row in rows) / wall, requests=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, help="directory containing release-prompts.{ids,meta}.json")
    parser.add_argument("out", type=Path, help="per-pass timings, token counts and output hashes (JSON)")
    parser.add_argument("--url", default="http://127.0.0.1:30517/v1/completions")
    parser.add_argument("--clients", type=int, choices=(2, 4), default=4,
                        help="concurrent clients for the grouped passes (default: 4)")
    parser.add_argument("--model", default="qwen", help="served model name")
    parser.add_argument("--calibration", action="store_true", help="use four separate prompts per family")
    parser.add_argument("--omit-request-seed", action="store_true",
                        help="omit seed for servers that reject it on greedy completions")
    args = parser.parse_args()
    prompts = json.loads((args.receipts / "release-prompts.ids.json").read_bytes())
    families = json.loads((args.receipts / "release-prompts.meta.json").read_bytes())["families"]
    groups = [[i for i, label in enumerate(families) if label == name] for name in ("code", "math", "chat")]
    if len(prompts) != len(families) or min(map(len, groups)) < 20:
        parser.error("expected aligned prompt IDs and at least 20 examples per family")
    selected = slice(16, 20) if args.calibration else slice(0, 8)
    indices = [index for trio in zip(*(group[selected] for group in groups)) for index in trio]
    warm = [group[8] for group in groups] + [groups[0][9]]
    for clients in (1, args.clients):
        measure(prompts, warm, clients, args.url, args.model, send_seed=not args.omit_request_seed)
    passes = []
    for clients in (1, args.clients, args.clients, 1):
        result = measure(prompts, indices, clients, args.url, args.model, send_seed=not args.omit_request_seed)
        passes.append(result)
        args.out.write_text(json.dumps(passes) + "\n")
        print(f"{clients} client(s), {result['tok_s']:.2f} output tok/s", flush=True)


if __name__ == "__main__":
    main()
