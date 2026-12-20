"""Compare greedy decoding during normal turnover and real streaming HTTP disconnects.

Use a dedicated local server with four or eight slots, one rank, speculation on
and the radix cache disabled. Each wave keeps one 512-token reply in flight.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import threading
import time
from urllib.request import Request, urlopen

from bench_tree_core import stream
from compare_27b_runs import valid_ids


TOPICS = ("stable sorting", "topological sorting", "LRU caches", "prefix sums",
          "sliding windows", "priority queues", "integer arithmetic", "hash tables")


def load(base):
    with urlopen(base + "/v1/loads", timeout=15) as response:
        rank, = json.load(response)["loads"]
    return {k: rank[k] for k in ("num_running_reqs", "num_waiting_reqs", "num_used_tokens")}


def idle(base):
    deadline = time.perf_counter() + 90
    empty = 0
    while time.perf_counter() < deadline:
        status = load(base)
        if not status["num_running_reqs"] and not status["num_waiting_reqs"]:
            empty += 1
            if empty == 3:
                return status
        else:
            empty = 0
        time.sleep(.08)
    raise TimeoutError("scheduler did not return to idle")


def peer(base, model, index, drop, ready, release, sampled=False):
    """Read two nonempty deltas. Either close immediately or finish the short control."""
    budget = 512 if drop else 64
    text = (f"Explain {TOPICS[index]} using simple examples. Walk through 24 different inputs in order. "
            "Include the intermediate values of each calculation.")
    body = dict(model=model, messages=[dict(role="user", content=text)], temperature=0, max_tokens=budget,
                ignore_eos=True, stream=True, stream_options={"include_usage": True},
                chat_template_kwargs={"enable_thinking": False})
    if sampled:
        body.update(temperature=.8, top_p=.9, top_k=20)
    request = Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    identity = finish = usage = None
    count = 0
    try:
        with urlopen(request, timeout=120) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    if (not drop and count >= 2 and finish == "length" and usage
                            and usage.get("completion_tokens") == budget):
                        return identity
                    raise ValueError("peer stream finished unexpectedly")
                chunk = json.loads(data)
                if "error" in chunk:
                    raise ValueError("server error on the peer stream")
                usage = chunk.get("usage") or usage
                if not chunk["choices"]:
                    continue
                if not chunk.get("id") or identity not in (None, chunk["id"]):
                    raise ValueError("invalid chat stream identity")
                identity = chunk["id"]
                choice, = chunk["choices"]
                finish = choice.get("finish_reason") or finish
                delta = choice["delta"]
                if not (delta.get("content") or delta.get("reasoning_content")):
                    continue
                count += 1
                if count == 2:
                    if drop and finish:
                        raise ValueError("peer already finished at disconnect")
                    ready.wait(timeout=60)
                    if not release.wait(timeout=30):
                        raise TimeoutError("peer release timed out")
                    if drop:
                        # No /abort_request. The HTTP response closes on leaving the context.
                        return identity
        raise ValueError("chat stream ended without [DONE]")
    except Exception:
        ready.abort()
        raise


def raw(base, prompt, tokens):
    start = time.perf_counter()
    row = stream(base, prompt, tokens, 0)
    finished = time.perf_counter()
    if (not valid_ids(row["output_ids"], tokens) or not 0 < row["ttft_s"] <= finished - start
            or type(row["spec_verify_ct"]) is not int or row["spec_verify_ct"] <= 0):
        raise ValueError("invalid raw stream output, first-token time or verification count")
    return row["output_ids"], start + row["ttft_s"], finished


def compare(rows, reference):
    diffs = []
    for index, ((ids, _, _), expected) in enumerate(zip(rows, reference, strict=True)):
        if len(ids) != len(expected):
            raise ValueError("inconsistent generation length")
        if ids != expected:
            first = next(i for i, pair in enumerate(zip(ids, expected)) if pair[0] != pair[1])
            diffs.append(dict(index=index, position=first))
    return dict(differences=diffs, output_sha256=sha256(json.dumps([row[0] for row in rows]).encode()).hexdigest())


def wave(base, model, prompts, reference, mode, sampled_peers=False):
    slots = len(prompts)
    ready = threading.Barrier(slots)
    release = threading.Event()
    snapshot = None
    with ThreadPoolExecutor(slots) as pool:
        active = pool.submit(raw, base, prompts[0], 512)
        if mode != "direct":
            tasks = [pool.submit(peer, base, model, i, mode == "drop", ready, release, sampled_peers)
                     for i in range(1, slots)]
            try:
                ready.wait(timeout=65)
                # The first two chat deltas can precede admission of the raw
                # request. Bound the wait so the short controls stay in flight.
                snapshot = load(base)
                for _ in range(15):
                    if snapshot["num_running_reqs"] == slots:
                        break
                    time.sleep(.025)
                    snapshot = load(base)
            finally:
                release.set()
            if len({task.result() for task in tasks}) != slots - 1:
                raise ValueError("duplicate peer stream IDs")
        submitted = time.perf_counter()
        replacements = list(pool.map(lambda prompt: raw(base, prompt, 64), prompts[1:]))
        survivor = active.result()
    returned = idle(base)
    return dict(mode=mode, at_barrier=snapshot, idle=returned,
                first_ms=[round(1000 * (r[1] - submitted), 3) for r in replacements],
                active_before_submission=survivor[1] <= submitted < survivor[2],
                before_survivor_ended=sum(r[1] < survivor[2] for r in replacements),
                **compare([survivor, *replacements], reference))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path, help="JSON token-ID lists, using rows starting at index 8")
    parser.add_argument("out", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:30517")
    parser.add_argument("--model", default="qwen")
    parser.add_argument("--require-exact", action="store_true", help="also require all live outputs to match C1")
    parser.add_argument("--sampled-peers", action="store_true",
                        help="use temperature 0.8, top-k 20, top-p 0.9 on the short and dropped chats")
    args = parser.parse_args(argv)
    if args.out.resolve() == args.prompts.resolve():
        parser.error("output must differ from the prompt file")
    base = args.base_url.rstrip("/")
    with urlopen(base + "/server_info", timeout=30) as response:
        info = json.load(response)
    slots = info["max_running_requests"]
    if (slots not in (4, 8) or not info["disable_radix_cache"]
            or info["speculative_algorithm"] not in ("DFLASH", "FC1_DFLASH_TREE")):
        parser.error("expected four or eight slots, DFLASH or FC1_DFLASH_TREE, and no radix cache")
    data = json.loads(args.prompts.read_text())
    if not isinstance(data, list) or len(data) < slots + 8:
        parser.error("too few token-ID prompts")
    prompts = data[8:8 + slots]
    if any(not isinstance(p, list) or not p or not valid_ids(p, len(p)) for p in prompts):
        parser.error("invalid token-ID prompt")

    def alone():
        return [raw(base, prompt, 64 if i else 512) for i, prompt in enumerate(prompts)]

    initial = idle(base)
    before = alone()
    reference = [r[0] for r in before]
    waves = []
    for mode in ("direct", "short", "drop", "drop", "short", "direct") * 2:
        row = wave(base, args.model, prompts, reference, mode, args.sampled_peers)
        waves.append(row)
        print(mode, "before survivor ended", row["before_survivor_ended"], "changed", len(row["differences"]))
    after = compare(alone(), reference)
    final = idle(base)
    ok = (not after["differences"] and all(r["before_survivor_ended"] == slots - 1 for r in waves)
          and final["num_used_tokens"] == initial["num_used_tokens"]
          and all(r["idle"]["num_used_tokens"] == initial["num_used_tokens"] for r in waves)
          and all(r["mode"] == "direct" or (r["active_before_submission"]
                  and r["at_barrier"]["num_running_reqs"] == slots) for r in waves)
          and (not args.require_exact or not any(r["differences"] for r in waves)))
    keys = ("max_running_requests", "speculative_algorithm", "speculative_num_draft_tokens",
            "enable_deterministic_inference", "chunked_prefill_size", "page_size", "attention_backend")
    result = dict(server={key: info.get(key) for key in keys}, sampled_peers=args.sampled_peers,
                  prompt_sha256=sha256(json.dumps(prompts).encode()).hexdigest(), require_exact=args.require_exact,
                  before=compare(before, reference), after=after, initial=initial, final=final, waves=waves, passed=ok)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
