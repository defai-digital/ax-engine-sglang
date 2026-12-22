"""Benchmark Qwen4 with fixed token IDs on an OpenAI-compatible completions endpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from math import ceil
from pathlib import Path
import time
from urllib.request import Request, urlopen

from bench_tendem import measure

PASS_CONCURRENCY = (1, 8, 8, 1, 1, 8)
MEASURED = range(8, 32)


def generate_prompts(model):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    subjects = ("a binary tree", "a customer queue", "a calendar", "a log file", "a checksum",
                "a survey", "a sensor", "a library")
    tasks = ("Design a compact Python solution for scheduling", "Explain the tradeoffs in evaluating",
             "Write a thorough worked example of managing", "Give validation cases for a system that processes")
    return [tokenizer.encode(f"{task} {subject}. Include a numbered list and show every assumption.",
                             add_special_tokens=False)
            for subject in subjects for task in tasks]


def valid_token_ids(ids):
    return isinstance(ids, list) and all(type(token) is int and token >= 0 for token in ids)


def valid_prompt(prompt, *, token_ids):
    """A nonempty token-ID list; without token_ids, a nonempty text prompt is also accepted."""
    if not prompt:
        return False
    return valid_token_ids(prompt) or (not token_ids and isinstance(prompt, str))


def stream_request(url, model, prompt, length, seed, *, verify_counts=False):
    body = dict(model=model, prompt=prompt, max_tokens=length, temperature=0, top_p=1,
                ignore_eos=True, stream=True, return_token_ids=True, stream_options={"include_usage": True})
    if seed is not None:
        body["seed"] = seed
    if verify_counts:
        body["return_spec_tokens_details"] = True
    request = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    output_ids = []
    ttft = last_token_s = finish = completion_tokens = None
    verify_count = None
    first_chunk_tokens = 0
    done = False
    with urlopen(request, timeout=360) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            received = time.perf_counter() - started
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            chunk = json.loads(payload)
            if not isinstance(chunk, dict):
                raise ValueError("completion stream event must be an object")
            if chunk.get("error") or chunk.get("object") == "error":
                error = chunk.get("error") or chunk.get("message")
                raise ValueError(f"completion stream returned an error: {error}")
            if verify_counts and chunk.get("sglext") is not None:
                extra = chunk["sglext"]
                if not isinstance(extra, dict):
                    raise ValueError("expected an SGLang extension object")
                details = extra.get("spec_tokens_details")
                if details is not None:
                    count = details.get("spec_verify_ct") if isinstance(details, dict) else None
                    if type(count) is not int or count <= 0 or verify_count is not None:
                        raise ValueError("expected a single positive spec_verify_ct per request")
                    verify_count = count
            usage = chunk.get("usage")
            if usage is not None:
                if not isinstance(usage, dict):
                    raise ValueError("completion stream usage must be an object")
                completion_tokens = usage.get("completion_tokens")
            choices = chunk.get("choices", [])
            if not isinstance(choices, list):
                raise ValueError("completion stream choices must be a list")
            for choice in choices:
                if not isinstance(choice, dict) or choice.get("index") != 0:
                    raise ValueError("unexpected choice in a single completion stream")
                delta = choice.get("token_ids")
                if finish is not None:
                    # Some servers send a trailing choice after the finish; only new tokens or a
                    # different finish reason make the stream inconsistent.
                    if delta or choice.get("finish_reason") not in (None, finish):
                        raise ValueError(f"tokens or a new finish reason after finish={finish!r}")
                    continue
                if "token_ids" not in choice and choice.get("text"):
                    raise ValueError("server returned text without token_ids; "
                                     "it does not support return_token_ids")
                prompt_ids = choice.get("prompt_token_ids")
                if prompt_ids is not None and prompt_ids != prompt:
                    raise ValueError("server reported different input token IDs")
                if delta is not None:
                    if not valid_token_ids(delta):
                        raise ValueError("invalid token IDs in the completion stream")
                    output_ids.extend(delta)
                if delta:
                    last_token_s = received
                    if ttft is None:
                        ttft = received
                        first_chunk_tokens = len(delta)
                finish = choice.get("finish_reason")
    if not done or finish != "length" or completion_tokens != length or len(output_ids) != length:
        raise ValueError(f"incomplete token stream: finish={finish!r}, usage={completion_tokens}, "
                         f"received IDs={len(output_ids)}, expected={length}, done={done}")
    seconds = time.perf_counter() - started
    # The first SSE message can contain several tokens, especially with speculative decoding.
    # Only the tokens delivered in later messages have an observed delivery interval.
    tpot = (last_token_s - ttft) / (length - first_chunk_tokens) if length > first_chunk_tokens else None
    result = dict(seconds=seconds, tokens=length, output_ids=output_ids, ttft_s=ttft,
                  first_chunk_tokens=first_chunk_tokens, tpot_s=tpot)
    if verify_counts:
        if verify_count is None:
            raise ValueError("missing spec_verify_ct in completion stream, check server support for speculative details")
        result["spec_verify_ct"] = verify_count
    return result


def stream_pass(prompts, indices, clients, url, model, *, length, seed, verify_counts=False):
    def complete(index):
        try:
            row = stream_request(url, model, prompts[index], length, seed, verify_counts=verify_counts)
            return dict(index=index, **row)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            # A malformed chunk can surface as KeyError, TypeError or AttributeError; name its type.
            raise ValueError(f"prompt {index}: {type(error).__name__}: {error}") from error

    with ThreadPoolExecutor(clients) as pool:
        start = time.perf_counter()
        rows = list(pool.map(complete, indices))
        wall = time.perf_counter() - start
    summary = {}
    for field in ("ttft_s", "tpot_s"):
        samples = sorted(row[field] for row in rows if row[field] is not None)
        summary[field + "_p95"] = samples[ceil(0.95 * len(samples)) - 1] if samples else None
    total = sum(row["tokens"] for row in rows)
    if verify_counts:
        # A single batched verification can contribute to several requests.
        count = sum(row["spec_verify_ct"] for row in rows)
        summary.update(request_verifications=count, tokens_per_verify=total / count)
    return dict(c=clients, wall_s=wall, tok_s=total / wall, requests=rows, **summary)


def compare_tokens(reference, candidate):
    """Report the first unequal generated token for each matched request."""
    if any(reference[key] != candidate[key] for key in ("c", "prompt_sha256", "max_tokens", "seed")):
        raise ValueError("reference used different concurrency, prompts, token limit or seed")
    left, right = reference["requests"], candidate["requests"]
    if [row["index"] for row in left] != [row["index"] for row in right]:
        raise ValueError("reference used a different request list")
    differences = []
    for expected, actual in zip(left, right):
        ref_ids, out_ids = expected["output_ids"], actual["output_ids"]
        if any(not valid_token_ids(ids) or len(ids) != candidate["max_tokens"] for ids in (ref_ids, out_ids)):
            raise ValueError("cannot compare invalid or incomplete token sequences")
        for position, (ref_token, out_token) in enumerate(zip(ref_ids, out_ids)):
            if ref_token != out_token:
                differences.append(dict(index=actual["index"], output_position=position,
                                        reference_token_id=ref_token, candidate_token_id=out_token))
                break
    return dict(identical=len(right) - len(differences), total=len(right), differences=differences)


def validate_reference(reference, concurrency, prompt_sha, length, seed):
    if not isinstance(reference, list) or len(reference) != len(concurrency):
        raise ValueError(f"receipt must record the complete pass order {list(concurrency)}")
    keys = ("c", "prompt_sha256", "max_tokens", "seed")
    for number, (clients, result) in enumerate(zip(concurrency, reference), 1):
        if not isinstance(result, dict):
            raise ValueError(f"expected a pass object at pass {number}")
        for key, value in zip(keys, (clients, prompt_sha, length, seed)):
            if key not in result or type(result[key]) is not type(value) or result[key] != value:
                raise ValueError(f"missing or mismatched {key} at pass {number}")
        pass_number = result.get("pass_number", number)
        if type(pass_number) is not int or pass_number != number:
            raise ValueError(f"incorrect pass number at pass {number}")
        rows = result.get("requests")
        if not isinstance(rows, list) or len(rows) != len(MEASURED):
            raise ValueError(f"missing measured requests at pass {number}")
        for index, row in zip(MEASURED, rows):
            if not isinstance(row, dict) or type(row.get("index")) is not int or row["index"] != index:
                raise ValueError(f"incorrect request index at prompt {index}, pass {number}")
            ids = row.get("output_ids")
            if not valid_token_ids(ids) or len(ids) != length:
                raise ValueError(f"invalid token data at prompt {index}, pass {number}")


def load_reference(path, concurrency, prompt_sha, length, seed):
    reference = json.loads(path.read_text())
    validate_reference(reference, concurrency, prompt_sha, length, seed)
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path, help="JSON array of at least 32 prompts: token-ID lists, or text without --stream-token-ids")
    parser.add_argument("out", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:30000/v1/completions")
    parser.add_argument("--model", default="qwen")
    parser.add_argument("--tokenizer", help="build the prompt file from this checkpoint if it is missing")
    parser.add_argument("--concurrency", type=int, nargs="+", default=PASS_CONCURRENCY,
                        help="sequence of timed passes (default: 1 8 8 1 1 8)")
    parser.add_argument("--stream-token-ids", action="store_true",
                        help="record generated IDs, first differences, TTFT and TPOT from completion streams")
    parser.add_argument("--verify-counts", action="store_true",
                        help="require SGLang's per-request speculative verification counts in token streams")
    parser.add_argument("--max-tokens", type=int, help="output length in token stream mode (default: 128)")
    parser.add_argument("--seed", type=int, help="request seed in token stream mode")
    parser.add_argument("--reference", type=Path, help="prior token stream receipt with a matching pass order")
    args = parser.parse_args()
    if min(args.concurrency) < 1 or (args.max_tokens is not None and args.max_tokens < 1):
        parser.error("concurrency and output length must be positive")
    if not args.stream_token_ids and (args.max_tokens is not None or args.seed is not None
                                      or args.reference or args.verify_counts):
        parser.error("--max-tokens, --seed, --reference and --verify-counts require --stream-token-ids")
    if any(path and path.resolve() == args.out.resolve() for path in (args.prompts, args.reference)):
        parser.error("output must differ from the prompt and reference paths")
    length = args.max_tokens or 128
    if args.tokenizer and not args.prompts.exists():
        args.prompts.write_text(json.dumps(generate_prompts(args.tokenizer)) + "\n")
    prompts = json.loads(args.prompts.read_text())
    if not isinstance(prompts, list) or len(prompts) < 32 or any(
            not valid_prompt(prompt, token_ids=args.stream_token_ids) for prompt in prompts[:32]):
        kind = "token-ID" if args.stream_token_ids else "text or token-ID"
        parser.error(f"expected at least 32 nonempty {kind} prompts (8 warmup and 24 measured)")
    prompt_sha = hashlib.sha256(json.dumps(prompts[:32]).encode()).hexdigest()
    reference = None
    if args.reference:
        try:
            reference = load_reference(args.reference, args.concurrency, prompt_sha, length, args.seed)
        except (OSError, ValueError) as error:
            parser.error(str(error))

    if args.stream_token_ids:
        def run(indices, clients):
            return stream_pass(prompts, indices, clients, args.url, args.model, length=length,
                               seed=args.seed, verify_counts=args.verify_counts)
    else:
        def run(indices, clients):
            return measure(prompts, indices, clients, args.url, args.model, send_seed=False)
    passes = []
    first_at_concurrency = {}
    for i, clients in enumerate(args.concurrency):
        run(range(8), clients)
        result = run(MEASURED, clients)
        if args.stream_token_ids:
            result.update(pass_number=i + 1, prompt_sha256=prompt_sha, max_tokens=length, seed=args.seed)
            if clients in first_at_concurrency:
                result["repeat"] = compare_tokens(first_at_concurrency[clients], result)
            else:
                first_at_concurrency[clients] = result
            if reference is not None:
                result["reference"] = compare_tokens(reference[i], result)
        passes.append(result)
        args.out.write_text(json.dumps(passes) + "\n")
        print(f"C{clients}: {result['tok_s']:.2f} output tok/s", flush=True)


if __name__ == "__main__":
    main()
