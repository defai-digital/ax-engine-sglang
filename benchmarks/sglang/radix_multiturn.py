"""Multi-turn check of the radix cache on a hybrid Gated-DeltaNet target with speculative decoding.

    python benchmarks/sglang/radix_multiturn.py --url http://127.0.0.1:30517 --model MODEL_DIR \
        --prompts prompts.json --out radix.json --concurrency 1 2 8

The server must run without --disable-radix-cache. A hybrid target keeps a recurrent state next to the
KV cache, so a cached prefix is usable only up to a state checkpoint. Checkpoints inside generated text
are written by the decode rounds, every `--mamba-track-interval` tokens (256): by the tree, the batched
tree or the chain commit, depending on how many requests are running. For each client count the tool runs:

1. turn one: `--conversations` prompts at that client count, `--turn-tokens` greedy tokens each, long
   enough to cross a checkpoint;
2. turn two, cache warm: each conversation continued (prompt + answer + a follow-up question), one at a
   time: a one-token request with log-probabilities, then `--probe-tokens` greedy tokens. `cached_tokens`
   past the prompt length means the server restored a checkpoint written during decode;
3. turn two, cache flushed: the same two requests, each after /flush_cache, so both prefill the whole
   conversation (`cached_tokens` must be 0).

A wrong checkpoint (state of another position or request) shows as a different first token or a large
log-probability difference between 2 and 3. The NVFP4 GEMMs pick tactics by row count, so a warm request
(short prefill) and a flushed one (long prefill) can differ in the last bits and drift on near-ties:
compare the differences with a stock SGLang server (SGLANG_PLUGINS=none) on the same prompts.

A client count passes when every conversation whose first turn crossed a checkpoint was served from one
(the last multiple of `--checkpoint-interval` its committed tokens reached), no flushed request reported
cached tokens, and the first-token distributions agree within `--tolerance`: the log-probabilities of the
plausible candidates (log-probability at least -6 in either request) among both requests' top five, which
must include both first tokens. A near-tie between two first tokens passes, another distribution does not.
Calibrate the tolerance on the server under test: stock SGLang's own warm and flushed requests differ,
because a checkpoint written by decode and a state computed by prefill come from different kernels.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import statistics
import time
import urllib.request

# The empty thinking block of the template (enable_thinking=False) is part of the prompt, so the first
# generated token is the first word of the answer and not a tag the model is certain of.
FOLLOW_UP = ("<|im_end|>\n<|im_start|>user\nSummarize your answer in one sentence.<|im_end|>\n<|im_start|>assistant\n"
             "<think>\n\n</think>\n\n")
FAMILIES = ("code", "math", "chat")
TOP = 5         # first-token candidates compared between the warm and the flushed request
PLAUSIBLE = -6  # ... those either request gives at least this log-probability


def post(url, path, body=None, timeout=600):
    request = urllib.request.Request(url + path, data=json.dumps(body or {}).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        text = response.read().decode()
    try:
        return json.loads(text)
    except ValueError:
        return text


def generate(url, input_ids, tokens, logprobs=False):
    body = {"input_ids": input_ids,
            "sampling_params": {"temperature": 0, "max_new_tokens": tokens, "ignore_eos": True}}
    if logprobs:
        body.update(return_logprob=True, top_logprobs_num=TOP)
    started = time.perf_counter()
    result = post(url, "/generate", body)
    seconds = time.perf_counter() - started
    meta = result["meta_info"]
    finish = (meta.get("finish_reason") or {}).get("type")
    if len(result["output_ids"]) != tokens or finish != "length":
        raise RuntimeError(f"expected {tokens} tokens, got {len(result['output_ids'])}: {meta.get('finish_reason')}")
    row = {"output_ids": result["output_ids"], "cached_tokens": meta.get("cached_tokens", 0),
           "prompt_tokens": meta.get("prompt_tokens"), "seconds": seconds}
    if logprobs:
        logprob, token = meta["output_token_logprobs"][0][:2]
        candidates = {entry[1]: entry[0] for entry in meta["output_top_logprobs"][0]}
        candidates[token] = logprob
        row.update(logprob=logprob, token=token, candidates=candidates)
    return row


def logprob_difference(warm, cold):
    """Largest log-probability difference over the candidates both requests rank in their top `TOP`;
    infinite when a first token is not among the other request's candidates."""
    shared = warm["candidates"].keys() & cold["candidates"].keys()
    if not {warm["token"], cold["token"]} <= shared:
        return math.inf
    return max(abs(warm["candidates"][token] - cold["candidates"][token]) for token in shared
               if max(warm["candidates"][token], cold["candidates"][token]) >= PLAUSIBLE)


def second_turn(url, conversation, probe_tokens, flush):
    """The one-token request and the probe. Warm, the probe continues from what the first request cached,
    which rests on the same decode checkpoint; flushed, each request starts from an empty cache."""
    if flush:
        post(url, "/flush_cache")
    first = generate(url, conversation, 1, logprobs=True)
    if flush:
        post(url, "/flush_cache")
    probe = generate(url, conversation, probe_tokens)
    return {"cached_tokens": first["cached_tokens"], "token": first["token"], "logprob": first["logprob"],
            "candidates": first["candidates"], "first_seconds": first["seconds"],
            "probe_ids": probe["output_ids"], "probe_cached_tokens": probe["cached_tokens"]}


def run_level(url, prompts, follow_up, concurrency, args):
    post(url, "/flush_cache")
    with ThreadPoolExecutor(concurrency) as pool:
        turns = list(pool.map(lambda ids: generate(url, ids, args.turn_tokens), prompts))
    conversations = [ids + turn["output_ids"] + follow_up for ids, turn in zip(prompts, turns)]
    warm = [second_turn(url, conversation, args.probe_tokens, False) for conversation in conversations]
    cold = [second_turn(url, conversation, args.probe_tokens, True) for conversation in conversations]
    rows = []
    for ids, turn, conversation, hit, miss in zip(prompts, turns, conversations, warm, cold):
        # The last generated token is not committed until the next round; the checkpoint a finished turn
        # leaves is the last multiple of the interval its committed tokens reached.
        committed = len(ids) + args.turn_tokens - 1
        checkpoint = committed // args.checkpoint_interval * args.checkpoint_interval
        rows.append({
            "prompt_tokens": len(ids), "conversation_tokens": len(conversation),
            "turn_cached_tokens": turn["cached_tokens"], "cached_tokens": hit["cached_tokens"],
            "flushed_cached_tokens": max(miss["cached_tokens"], miss["probe_cached_tokens"]),
            "expected_checkpoint": checkpoint if checkpoint > len(ids) else None,
            "decode_checkpoint": hit["cached_tokens"] > len(ids),
            "first_token_equal": hit["token"] == miss["token"],
            "logprob_difference": logprob_difference(hit, miss),
            "shared_candidates": len(hit["candidates"].keys() & miss["candidates"].keys()),
            "logprob": hit["logprob"], "flushed_logprob": miss["logprob"],
            "probe_equal": hit["probe_ids"] == miss["probe_ids"],
            "probe_common_prefix": next((i for i, (a, b) in enumerate(zip(hit["probe_ids"], miss["probe_ids"]))
                                         if a != b), len(hit["probe_ids"])),
            "first_seconds": hit["first_seconds"], "flushed_first_seconds": miss["first_seconds"],
            "turn_output_ids": turn["output_ids"], "probe_ids": hit["probe_ids"],
            "flushed_probe_ids": miss["probe_ids"]})
    return rows


def summarize(concurrency, rows, tolerance):
    hits = [row for row in rows if row["decode_checkpoint"]]
    expected = [row for row in rows if row["expected_checkpoint"]]
    served = [row for row in expected if row["cached_tokens"] >= row["expected_checkpoint"]]
    differences = [row["logprob_difference"] for row in rows]
    summary = {
        "concurrency": concurrency, "conversations": len(rows), "decode_checkpoint_hits": len(hits),
        "checkpoints_expected": len(expected), "checkpoints_served": len(served),
        "cached_fraction": sum(r["cached_tokens"] for r in rows) / sum(r["conversation_tokens"] for r in rows),
        "flushed_cached_tokens": sum(r["flushed_cached_tokens"] for r in rows),
        "first_token_equal": sum(r["first_token_equal"] for r in rows),
        "logprob_difference_max": max(differences), "logprob_difference_median": statistics.median(differences),
        "shared_candidates_min": min(r["shared_candidates"] for r in rows),
        "probe_equal": sum(r["probe_equal"] for r in rows),
        "probe_common_prefix_mean": statistics.mean(r["probe_common_prefix"] for r in rows),
        "first_seconds_median": statistics.median(r["first_seconds"] for r in rows),
        "flushed_first_seconds_median": statistics.median(r["flushed_first_seconds"] for r in rows)}
    summary["passed"] = bool(expected and len(served) == len(expected) and not summary["flushed_cached_tokens"]
                             and all(difference <= tolerance for difference in differences))   # a NaN fails
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:30517")
    parser.add_argument("--model", type=Path, required=True, help="target model directory (tokenizer)")
    parser.add_argument("--prompts", type=Path, required=True, help="prompts.json: {family: [text, ...]}")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 8])
    parser.add_argument("--conversations", type=int, default=16, help="per client count, spread over the families")
    parser.add_argument("--checkpoint-interval", type=int, default=256,
                        help="the server's --mamba-track-interval (with page size 1)")
    parser.add_argument("--turn-tokens", type=int, default=320)
    parser.add_argument("--probe-tokens", type=int, default=48)
    parser.add_argument("--tolerance", type=float, default=0.25, help="first-token log-probability difference")
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    texts = json.loads(args.prompts.read_text())
    per_family = -(-args.conversations // len(FAMILIES))
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=True, return_dict=False,
                                             add_generation_prompt=True, enable_thinking=False)
               for family in FAMILIES for text in texts[family][:per_family]][:args.conversations]
    follow_up = tokenizer.encode(FOLLOW_UP, add_special_tokens=False)
    report = {"url": args.url, "turn_tokens": args.turn_tokens, "probe_tokens": args.probe_tokens,
              "tolerance": args.tolerance, "checkpoint_interval": args.checkpoint_interval, "levels": []}
    for concurrency in args.concurrency:
        rows = run_level(args.url, prompts, follow_up, concurrency, args)
        summary = summarize(concurrency, rows, args.tolerance)
        report["levels"].append({"summary": summary, "rows": rows})
        args.out.write_text(json.dumps(report, indent=1))
        print(json.dumps(summary), flush=True)
    report["passed"] = all(level["summary"]["passed"] for level in report["levels"])
    args.out.write_text(json.dumps(report, indent=1))
    print("PASSED" if report["passed"] else "FAILED", flush=True)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
