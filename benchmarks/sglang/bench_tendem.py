"""Measure Tendem with the release completions workload or SGLang token-ID workloads."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import time
from urllib.request import Request, urlopen

from compare_27b_runs import valid_ids


# Groups span the aggregate prefill budget, individual chunk boundaries
# and the upper end of the Thor server context.
THOR_CONTEXT = 4096
PREFILL_GROUPS = (
    (64, 65, 63, 64, 79, 125, 106, 96),
    (509, 510, 511, 512, 513, 514, 1023, 1025),
    (1512, 2047, 2048, 2049, 2559, 3072, 3583, 3872),
    (3776, 3814, 3828, 3840, 3856, 3872, 3888, 3904),
)


def measure(prompts, indices, clients, url, model, *, send_seed=True, length=128):
    def complete(index):
        payload = dict(model=model, prompt=prompts[index], max_tokens=length, temperature=0,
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
        if tokens != length or choice["finish_reason"] != "length" or not choice["text"]:
            raise ValueError(f"Prompt {index} returned {tokens} tokens, finish reason {choice['finish_reason']}")
        digest = hashlib.sha256(choice["text"].encode()).hexdigest()
        return dict(index=index, tokens=tokens, seconds=elapsed, text_sha256=digest)

    with ThreadPoolExecutor(clients) as pool:
        start = time.perf_counter()
        rows = list(pool.map(complete, indices))
        wall = time.perf_counter() - start
    return dict(c=clients, wall_s=wall, tok_s=sum(row["tokens"] for row in rows) / wall, requests=rows)


def select_indices(families, start, stop, max_clients=4):
    groups = [[i for i, label in enumerate(families) if label == name] for name in ("code", "math", "chat")]
    shortest = min(map(len, groups))
    if not 0 <= start < stop <= shortest or shortest < 20:
        raise ValueError("expected the requested slice and at least 20 examples per family")
    indices = [index for trio in zip(*(group[start:stop] for group in groups)) for index in trio]
    # Keep the original four warmups and fill a complete batch on larger servers.
    warm = [group[j] for j in (8, 9, 10) for group in groups][:max(4, max_clients)]
    if set(warm).intersection(indices):
        raise ValueError("timed range overlaps warmup examples")
    return warm, indices


def boundary_inputs(prompts, indices, *, fill_length=None):
    """Repeat or truncate held-out inputs without changing the release prompts or the warmups."""
    expanded = prompts.copy()
    if fill_length is None:
        lengths = [length for group in PREFILL_GROUPS for length in group]
    elif 0 < fill_length < THOR_CONTEXT:
        lengths = [fill_length] * len(PREFILL_GROUPS[0])
    else:
        raise ValueError("the prompt and reply must both fit in the 4,096-token context")
    selected = indices[:len(lengths)]
    for index, length in zip(selected, lengths, strict=True):
        ids = prompts[index]
        if not isinstance(ids, list) or not ids or not valid_ids(ids, len(ids)):
            raise ValueError(f"invalid source prompt at index {index}")
        expanded[index] = (ids * ((length + len(ids) - 1) // len(ids)))[:length]
    return expanded, selected


def measure_ids(prompts, indices, clients, base_url, mode, length=128, *, speculative=True, boundary_order=None):
    """Time independently refilled streams or fixed, non-overlapping request groups."""
    from bench_27b_nvfp4 import request_generation
    from bench_tree_core import checked_row, stream

    inputs = [prompts[i] for i in indices]
    if boundary_order == "reverse":
        inputs.reverse()
    start = time.perf_counter()
    if mode == "stream":
        # Refill within a length group, then drain before the next group.
        group_size = len(PREFILL_GROUPS[0]) if boundary_order else len(inputs)
        rows = []
        with ThreadPoolExecutor(clients) as pool:
            for offset in range(0, len(inputs), group_size):
                group = inputs[offset:offset + group_size]
                rows.extend(pool.map(lambda ids: stream(base_url, ids, length, 0, speculative=speculative,
                                                        group_start=start), group))
    elif mode == "fixed":
        rows = []
        for offset in range(0, len(inputs), clients):
            group = inputs[offset:offset + clients]
            results, elapsed = request_generation(base_url, group, length, check_order=True)
            if not isinstance(results, list) or len(results) != len(group):
                raise ValueError("unexpected number of /generate responses")
            rows.extend(checked_row(result, elapsed, prompt, length, 0, speculative=speculative)
                        for result, prompt in zip(results, group, strict=True))
    else:
        raise ValueError(f"unknown request mode {mode!r}")
    elapsed = time.perf_counter() - start
    if boundary_order == "reverse":
        rows.reverse()  # compare the two submission orders by original prompt index
    for index, row in zip(indices, rows, strict=True):
        count = row["spec_verify_ct"]
        if speculative and (type(count) is not int or count <= 0):
            raise ValueError(f"Prompt {index} returned invalid spec_verify_ct {count!r}")
        if not speculative and count is not None and (type(count) is not int or count != 0):
            raise ValueError(f"Prompt {index} reported verification on an autoregressive run")
        if not valid_ids(row["output_ids"], length):
            raise ValueError(f"Prompt {index} returned invalid output IDs")
        row["index"] = index
    tokens = len(rows) * length
    result = dict(c=clients, mode=mode, wall_s=elapsed, tok_s=tokens / elapsed, output_tokens=tokens,
                  requests=rows)
    if speculative:
        result["tokens_per_verify"] = tokens / sum(row["spec_verify_ct"] for row in rows)
    else:
        result["autoregressive"] = True
    return result


def load_reference(path, indices, prompts, digest, length):
    """Validate the first token-ID pass before running any warmups."""
    passes = json.loads(path.read_bytes())
    if not isinstance(passes, list) or not passes or not isinstance(passes[0], dict):
        raise ValueError("expected a nonempty list of reference passes")
    first = passes[0]
    rows = first.get("requests")
    if (type(first.get("c")) is not int or first["c"] < 1
            or first.get("mode") not in ("fixed", "stream") or first.get("prompt_ids_sha256") != digest
            or type(first.get("max_tokens")) is not int or first["max_tokens"] != length
            or not isinstance(rows, list) or not rows or len(rows) != len(indices)):
        raise ValueError("reference has a different workload or token budget")
    for index, row in zip(indices, rows, strict=True):
        if (not isinstance(row, dict) or type(row.get("index")) is not int or row["index"] != index
                or type(row.get("prompt_tokens")) is not int or row["prompt_tokens"] != len(prompts[index])
                or type(row.get("cached_tokens")) is not int or row["cached_tokens"] != 0
                or not valid_ids(row.get("output_ids"), length)):
            raise ValueError(f"invalid reference or different request order at prompt {index}")
    counts = [row.get("spec_verify_ct") for row in rows]
    if first.get("autoregressive") is True:
        if "tokens_per_verify" in first or any(n is not None and (type(n) is not int or n != 0) for n in counts):
            raise ValueError("unexpected verification on an autoregressive reference")
    elif "tokens_per_verify" in first or any("spec_verify_ct" in row for row in rows):
        if any(type(n) is not int or n <= 0 for n in counts):
            raise ValueError("invalid reference verification counts")
        ratio = first.get("tokens_per_verify")
        if (type(ratio) not in (int, float) or not 0 < ratio <= length
                or not math.isclose(ratio, len(rows) * length / sum(counts))):
            raise ValueError("inconsistent reference tokens_per_verify")
    return first


def paired_verifications(reference, candidate):
    """Compare validated, prompt-aligned rows even when opposite changes cancel."""
    differences, deltas = [], []
    for old, new in zip(reference["requests"], candidate["requests"], strict=True):
        if old["index"] != new["index"]:
            raise ValueError("different request order")
        before, after = old.get("spec_verify_ct"), new.get("spec_verify_ct")
        if type(before) is not int or type(after) is not int or min(before, after) <= 0:
            raise ValueError(f"invalid verification counts at prompt {old['index']}")
        deltas.append(after - before)
        if before != after:
            differences.append(dict(index=new["index"], reference=before, candidate=after))
    return dict(median_paired_verification_delta=median(deltas), verification_differences=differences)


def compare_ids(reference, result):
    """Report only the first differing position per request in the comparison."""
    differences = []
    for old, new in zip(reference["requests"], result["requests"], strict=True):
        if old["index"] != new["index"]:
            raise ValueError("different request order")
        for position, (a, b) in enumerate(zip(old["output_ids"], new["output_ids"], strict=True)):
            if a != b:
                differences.append(dict(index=new["index"], output_position=position))
                break
    count = len(result["requests"])
    ids = [row["output_ids"] for row in reference["requests"]]
    counts = (paired_verifications(reference, result)
              if "tokens_per_verify" in reference and "tokens_per_verify" in result else {})
    return dict(identical=count - len(differences), total=count, differences=differences,
                reference_c=reference["c"], reference_mode=reference["mode"],
                reference_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(), **counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, help="directory containing release-prompts.{ids,meta}.json")
    parser.add_argument("out", type=Path, help="per-pass timings, token counts and output hashes or token IDs (JSON)")
    parser.add_argument("--url", default="http://127.0.0.1:30517/v1/completions")
    parser.add_argument("--clients", type=int, choices=(2, 4), default=4,
                        help="concurrent clients for the grouped passes (default: 4)")
    parser.add_argument("--model", default="qwen", help="served model name")
    parser.add_argument("--max-tokens", type=int, default=128,
                        help="greedy output tokens per timed request (default: 128)")
    parser.add_argument("--mode", choices=("completion", "stream", "fixed"), default="completion",
                        help="stream and fixed use /generate with the radix cache disabled and server seed 42")
    parser.add_argument("--sequence", type=int, nargs="+", choices=range(1, 9),
                        help="timed client counts in order, overriding --clients")
    parser.add_argument("--autoregressive", action="store_true",
                        help="measure a target-only server in stream or fixed mode")
    parser.add_argument("--reference", type=Path,
                        help="compare all timed ID passes with the first pass in this receipt")
    parser.add_argument("--require-exact", action="store_true",
                        help="fail after all passes on any ID difference vs the reference or first timed pass")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--calibration", action="store_true", help="use four separate prompts per family")
    selection.add_argument("--family-range", type=int, nargs=2, metavar=("START", "STOP"),
                           help="half-open slice per family, excluding warmups 8–9 (8–10 at seven or eight clients)")
    selection.add_argument("--prefill-boundaries", choices=("forward", "reverse"),
                           help="32 synthetic lengths up to 3,904 tokens in four groups, with canonical output order")
    selection.add_argument("--fill-context", choices=("forward", "reverse"),
                           help="eight held-out prompts resized so prompt plus reply fills 4,096 tokens")
    parser.add_argument("--omit-request-seed", action="store_true",
                        help="omit seed for servers that reject it on greedy completions")
    args = parser.parse_args(argv)
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.mode == "completion" and (args.autoregressive or args.reference or args.require_exact):
        parser.error("autoregressive and ID comparisons require --mode stream or fixed")
    if args.mode != "completion" and not args.autoregressive and args.max_tokens == 1:
        parser.error("--mode stream and --mode fixed require at least one verification after prefill")
    prompts = json.loads((args.receipts / "release-prompts.ids.json").read_bytes())
    families = json.loads((args.receipts / "release-prompts.meta.json").read_bytes())["families"]
    if len(prompts) != len(families):
        parser.error("expected aligned prompt IDs and family labels")
    window = args.family_range or ((16, 20) if args.calibration else (0, 8))
    sequence = args.sequence or (1, args.clients, args.clients, 1)
    order = args.prefill_boundaries or args.fill_context
    if order:
        if args.mode == "completion" or any(len(PREFILL_GROUPS[0]) % c for c in sequence):
            parser.error("boundary tests require stream or fixed mode and 1, 2, 4 or 8 clients")
        window = (32, 56)
    if args.require_exact and not args.reference and len(sequence) < 2:
        parser.error("--require-exact needs a reference or at least two timed passes")
    try:
        warm, indices = select_indices(families, *window, max_clients=max(sequence))
        if order:
            fill = THOR_CONTEXT - args.max_tokens if args.fill_context else None
            prompts, indices = boundary_inputs(prompts, indices, fill_length=fill)
    except ValueError as error:
        parser.error(str(error))
    timed_hash = hashlib.sha256(json.dumps([prompts[i] for i in indices]).encode()).hexdigest()
    reference = None
    if args.reference:
        try:
            if args.out.exists() and args.reference.samefile(args.out):
                parser.error("choose a separate output file for the candidate")
            reference = load_reference(args.reference, indices, prompts, timed_hash, args.max_tokens)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    base_url = args.url.rstrip("/").removesuffix("/v1/completions")
    settings = None
    if args.autoregressive or args.require_exact or reference is not None or args.fill_context:
        with urlopen(base_url + "/server_info", timeout=10) as response:
            info = json.load(response)
        if args.autoregressive and info.get("speculative_algorithm", "unknown") is not None:
            parser.error("--autoregressive expects a server with speculative decoding disabled")
        if args.fill_context and (info.get("context_length") != THOR_CONTEXT or not info.get("disable_radix_cache")
                                  or (info.get("max_running_requests") or 0) < max(sequence)):
            parser.error("--fill-context requires a 4,096-token context, radix cache off and enough slots")
        # Never copy the entire server_info into a benchmark receipt.
        settings = {key: info[key] for key in (
            "speculative_algorithm", "speculative_num_draft_tokens", "max_running_requests",
            "random_seed", "enable_deterministic_inference", "attention_backend", "chunked_prefill_size",
            "disable_radix_cache", "page_size", "prefill_max_requests", "max_prefill_tokens",
            "context_length", "max_total_tokens",
        ) if key in info}

    def run(selected, clients, warming=False):
        if args.mode == "completion":
            return measure(prompts, selected, clients, args.url, args.model,
                           send_seed=not args.omit_request_seed, length=args.max_tokens)
        return measure_ids(prompts, selected, clients, base_url, "fixed" if warming else args.mode,
                           length=64 if warming else args.max_tokens, speculative=not args.autoregressive,
                           boundary_order=None if warming else order)

    for clients in dict.fromkeys(sequence):
        run(warm, clients, warming=True)
    passes = []
    for clients in sequence:
        result = run(indices, clients)
        if order:
            result["fill_context" if args.fill_context else "prefill_boundaries"] = order
        if args.mode != "completion":
            result["prompt_ids_sha256"] = timed_hash
        if args.mode != "completion" or args.max_tokens != 128:
            result["max_tokens"] = args.max_tokens
        if settings is not None:
            result["settings"] = settings
        if reference is not None:
            result["comparison"] = compare_ids(reference, result)
        elif args.require_exact:
            result["is_reference"] = True
            reference = result
        passes.append(result)
        args.out.write_text(json.dumps(passes) + "\n")
        print(f"{clients} client(s), {result['tok_s']:.2f} output tok/s", flush=True)
    if args.require_exact and any(p["comparison"]["differences"] for p in passes if "comparison" in p):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
