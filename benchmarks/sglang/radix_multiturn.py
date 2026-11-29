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

A client count passes when every conversation whose first turn crossed a checkpoint was served from one
(the last multiple of `--checkpoint-interval` its committed tokens reached), no flushed request reported
cached tokens, and the first-token distributions of 2 and 3 agree within `--tolerance`: the probabilities
of both requests' top-five candidates, which must include both first tokens. A near-tie between two
first tokens passes, another distribution does not.

That comparison is coarse: it finds a checkpoint that was not written or belongs to another request, not
one that is slightly wrong. A warm request is not bit-equal to a flushed one on stock SGLang either (a
checkpoint written by decode and a state computed by prefill come from different kernels, and the NVFP4
GEMMs pick tactics by row count): on Qwen3.8-27B NVFP4 stock's top-token probability moved by up to 0.25
on an RTX PRO 6000 and 0.33 on a B200, and a tree checkpoint deliberately written one position early
moved it by no more (0.26).

The sharp comparison is `--reference REPORT`, a report of this tool from another server on the same
prompts: a stock SGLang server (SGLANG_PLUGINS=none), or an earlier build of the same launch. On every
conversation whose first turn gave the same tokens on both servers, the two warm requests have the same
input and differ only in the checkpoint each server restored, so their first-token log-probabilities
must agree within `--reference-tolerance` (default 0: on an RTX PRO 6000 chain rounds reproduced stock's
checkpoint exactly, and two servers of one launch each other's). A tree checkpoint written one position
early differed from the correct build's by up to 0.13-0.49 nats, a replay fold stopped one token early
by up to 0.38. Where the launch defaults change the prefill kernels (SM100), stock SGLang's first turns
and flushed requests differ too, and only another build of the same launch is a reference. A client
count with no such conversation, or one the reference did not run, is reported and does not fail.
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


def probability_difference(warm, cold):
    """Largest probability difference over the candidates both requests rank in their top `TOP`; infinite
    when a first token is not among the other request's candidates. Probabilities, not log-probabilities:
    a candidate at -5 against -6 nats is noise, a top token at 0.9 against 0.5 is not."""
    shared = warm["candidates"].keys() & cold["candidates"].keys()
    if not {warm["token"], cold["token"]} <= shared:
        return math.inf
    differences = [abs(math.exp(warm["candidates"][token]) - math.exp(cold["candidates"][token])) for token in shared]
    return math.nan if any(math.isnan(d) for d in differences) else max(differences)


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
            "probability_difference": probability_difference(hit, miss),
            "shared_candidates": len(hit["candidates"].keys() & miss["candidates"].keys()),
            "token": hit["token"], "logprob": hit["logprob"], "flushed_logprob": miss["logprob"],
            "candidates": {str(token): value for token, value in hit["candidates"].items()},
            "probe_equal": hit["probe_ids"] == miss["probe_ids"],
            "probe_common_prefix": next((i for i, (a, b) in enumerate(zip(hit["probe_ids"], miss["probe_ids"]))
                                         if a != b), len(hit["probe_ids"])),
            "first_seconds": hit["first_seconds"], "flushed_first_seconds": miss["first_seconds"],
            "turn_output_ids": turn["output_ids"], "probe_ids": hit["probe_ids"],
            "flushed_probe_ids": miss["probe_ids"]})
    return rows


def against_reference(rows, reference, tolerance):
    """The warm requests of this server and of the reference on the conversations whose first turn gave
    the same tokens on both and restored a decode checkpoint on both: the same input, another server's
    checkpoint. Conversations are paired by position, so both reports must come from the same prompts."""
    if reference and [row["prompt_tokens"] for row in rows] != [row["prompt_tokens"] for row in reference]:
        raise SystemExit("the reference report was run on other prompts")
    pairs = [(row, other) for row, other in zip(rows, reference)
             if row["turn_output_ids"] == other["turn_output_ids"] and row["decode_checkpoint"]
             and other["decode_checkpoint"]]
    differences = [abs(row["logprob"] - other["logprob"]) for row, other in pairs]
    equal = sum(row["token"] == other["token"] for row, other in pairs)
    return {"reference_conversations": len(pairs), "reference_first_token_equal": equal,
            "reference_probe_equal": sum(row["probe_ids"] == other["probe_ids"] for row, other in pairs),
            "reference_logprob_difference_max": max(differences, default=None),
            "reference_passed": equal == len(pairs) and all(d <= tolerance for d in differences)}   # a NaN fails


def summarize(concurrency, rows, tolerance, reference=None, reference_tolerance=0.0):
    hits = [row for row in rows if row["decode_checkpoint"]]
    expected = [row for row in rows if row["expected_checkpoint"]]
    served = [row for row in expected if row["cached_tokens"] >= row["expected_checkpoint"]]
    differences = [row["probability_difference"] for row in rows]
    summary = {
        "concurrency": concurrency, "conversations": len(rows), "decode_checkpoint_hits": len(hits),
        "checkpoints_expected": len(expected), "checkpoints_served": len(served),
        "cached_fraction": sum(r["cached_tokens"] for r in rows) / sum(r["conversation_tokens"] for r in rows),
        "flushed_cached_tokens": sum(r["flushed_cached_tokens"] for r in rows),
        "first_token_equal": sum(r["first_token_equal"] for r in rows),
        "probability_difference_max": max(differences),
        "probability_difference_median": statistics.median(differences),
        "shared_candidates_min": min(r["shared_candidates"] for r in rows),
        "probe_equal": sum(r["probe_equal"] for r in rows),
        "probe_common_prefix_mean": statistics.mean(r["probe_common_prefix"] for r in rows),
        "first_seconds_median": statistics.median(r["first_seconds"] for r in rows),
        "flushed_first_seconds_median": statistics.median(r["flushed_first_seconds"] for r in rows)}
    summary["passed"] = bool(expected and len(served) == len(expected) and not summary["flushed_cached_tokens"]
                             and all(difference <= tolerance for difference in differences))   # a NaN fails
    if reference is not None:
        summary.update(against_reference(rows, reference, reference_tolerance))
        summary["passed"] = summary["passed"] and summary["reference_passed"]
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
    parser.add_argument("--tolerance", type=float, default=0.5,
                        help="first-token probability difference, warm against flushed")
    parser.add_argument("--reference", type=Path, help="a report of this tool from another server, same prompts")
    parser.add_argument("--reference-tolerance", type=float, default=0.0,
                        help="first-token log-probability difference between the two servers' warm requests")
    args = parser.parse_args()
    reference = {}
    if args.reference:
        reference = {level["summary"]["concurrency"]: level["rows"]
                     for level in json.loads(args.reference.read_text())["levels"]}
        if any(not {"token", "logprob", "turn_output_ids", "probe_ids", "decode_checkpoint"} <= row.keys()
               for rows in reference.values() for row in rows):
            raise SystemExit(f"{args.reference}: written by an older version of this tool; rerun the reference server")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    texts = json.loads(args.prompts.read_text())
    per_family = -(-args.conversations // len(FAMILIES))
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=True, return_dict=False,
                                             add_generation_prompt=True, enable_thinking=False)
               for family in FAMILIES for text in texts[family][:per_family]][:args.conversations]
    follow_up = tokenizer.encode(FOLLOW_UP, add_special_tokens=False)
    report = {"url": args.url, "turn_tokens": args.turn_tokens, "probe_tokens": args.probe_tokens,
              "tolerance": args.tolerance, "checkpoint_interval": args.checkpoint_interval,
              "reference": str(args.reference) if args.reference else None,
              "reference_tolerance": args.reference_tolerance, "levels": []}
    for concurrency in args.concurrency:
        rows = run_level(args.url, prompts, follow_up, concurrency, args)
        # a client count the reference did not run is reported with no comparable conversation
        summary = summarize(concurrency, rows, args.tolerance,
                            reference.get(concurrency, []) if args.reference else None, args.reference_tolerance)
        report["levels"].append({"summary": summary, "rows": rows})
        args.out.write_text(json.dumps(report, indent=1))
        print(json.dumps(summary), flush=True)
    report["passed"] = all(level["summary"]["passed"] for level in report["levels"])
    args.out.write_text(json.dumps(report, indent=1))
    print("PASSED" if report["passed"] else "FAILED", flush=True)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
