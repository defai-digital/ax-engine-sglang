"""Compare Qwen4 greedy token IDs alone and with sampled neighbors on a running server."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
import uuid

from bench_qwen4_dflash2 import MEASURED, valid_token_ids
from bench_thor_sustained import digest
from check_qwen4_determinism import WORKLOADS
from check_stream_reuse import idle

LENGTH = 128
COMPANIONS = {
    "greedy": {},
    "sampled": dict(temperature=0.8, top_k=20, top_p=0.9),
    "plain": dict(temperature=0.8, top_k=-1, top_p=1),
    "early": dict(temperature=0.8, top_k=20, top_p=0.9, max_new_tokens=4),
    "k2": dict(temperature=0.8, top_k=2, top_p=1),
}


def output_digest(outputs):
    return digest([outputs[i] for i in MEASURED])


def companion(index):
    return [1083, 334, 311, 551] + [25 + index] * (35 + index * 10) + [198]


def generate(base, jobs, autoregressive, *, calls=None):
    ids = [uuid.uuid4().hex for _ in jobs]
    params = [dict(temperature=0, max_new_tokens=LENGTH, ignore_eos=True) | opts for _, _, opts in jobs]
    body = dict(rid=ids, input_ids=[prompt for _, prompt, _ in jobs], sampling_params=params)
    request = Request(base + "/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urlopen(request, timeout=360) as response:
        rows = json.load(response)
    elapsed = time.perf_counter() - start
    if not isinstance(rows, list) or len(rows) != len(jobs):
        raise ValueError("incomplete batch response")
    outputs = {}
    for row, rid, (idx, prompt, _), settings in zip(rows, ids, jobs, params):
        meta = row["meta_info"]
        tokens = row["output_ids"]
        expected = settings["max_new_tokens"]
        verified = meta.get("spec_verify_ct")
        valid_count = (verified in (None, 0) if autoregressive else type(verified) is int and verified > 0)
        if (meta["id"] != rid or meta["prompt_tokens"] != len(prompt) or meta["cached_tokens"] != 0
                or meta["finish_reason"]["type"] != "length" or meta["completion_tokens"] != expected
                or not valid_token_ids(tokens) or len(tokens) != expected
                or not valid_count):
            raise ValueError(f"invalid generation for request {rid}")
        if idx is not None:
            outputs[idx] = tokens
    if calls is not None:
        calls.append(dict(seconds=elapsed, tokens=sum(len(row["output_ids"]) for row in rows),
                          verifications=sum(row["meta_info"].get("spec_verify_ct") or 0 for row in rows)))
    return outputs


def audit(prompts, slots, send, *, collect_calls=False):
    """Each fixed batch has three measured greedy requests per companion."""
    width = 3 * slots // 4
    measured = MEASURED

    def batch(indices, kind):
        return ([(i, prompts[i], {}) for i in indices]
                + [(None, companion(j), COMPANIONS[kind]) for j in range(slots // 4)])

    # Warm both the truncated and full-distribution sampling paths.
    for kind in ("sampled", "plain"):
        send(batch(range(width), kind))
    reference = {i: send([(i, prompts[i], {})])[i] for i in measured}
    passes = []
    for kind, options in COMPANIONS.items():
        for reverse in (False, True):
            actual = {}
            calls = []
            start = time.perf_counter()
            for offset in range(0, len(measured), width):
                jobs = batch(measured[offset:offset + width], kind)
                ordered = jobs[::-1] if reverse else jobs
                actual.update(send(ordered, calls) if collect_calls else send(ordered))
            seconds = time.perf_counter() - start
            differences = []
            for i in measured:
                if actual[i] != reference[i]:
                    pos = next(j for j in range(LENGTH) if reference[i][j] != actual[i][j])
                    differences.append(dict(index=i, output_position=pos))
            tokens = len(measured) * LENGTH + len(measured) // 3 * options.get("max_new_tokens", LENGTH)
            passes.append(dict(companions=kind, reverse=reverse, differences=differences, seconds=seconds,
                               tokens=tokens, identical=len(measured) - len(differences), total=len(measured),
                               output_sha256=output_digest(actual)))
            if collect_calls:
                if len(calls) != len(measured) // width or sum(call["tokens"] for call in calls) != tokens:
                    raise ValueError("incomplete timed batches")
                passes[-1]["calls"] = calls
    return dict(c1_sha256=output_digest(reference),
                slots=slots, passes=passes, passed=all(not p["differences"] for p in passes))


def sampled_jobs(prompts, indices, kind):
    return [(i, prompts[i], dict(COMPANIONS[kind], sampling_seed=42 + i)) for i in indices]


def sampled_control(prompts, slots, send, *, prefixes=False):
    """Record seeded, sampled-only batches. A request seed does not reset the server RNG."""
    passes = []
    for kind in ("sampled", "plain", "k2"):
        outputs = {}
        calls = []
        start = time.perf_counter()
        for offset in range(0, len(MEASURED), slots):
            jobs = sampled_jobs(prompts, MEASURED[offset:offset + slots], kind)
            outputs.update(send(jobs, calls))
        elapsed = time.perf_counter() - start
        passes.append(dict(sampling=kind, seconds=elapsed, calls=calls, first_seed=42 + MEASURED[0],
                           digests=[digest(outputs[i]) for i in MEASURED]))
        if prefixes:
            # Keep early differences visible without writing generated IDs.
            passes[-1]["prefix_digests"] = {
                str(n): [digest(outputs[i][:n]) for i in MEASURED] for n in (1, 4, 16)
            }
    return passes


def sampled_only(prompts, slots, send, mode):
    """Compare two identical sequences of requests without running any mixed batches."""
    result = dict(mode=mode, slots=slots, passes=[], passed=True)
    if mode == "primed":
        calls = []
        indices = MEASURED[:slots]
        prime = send(sampled_jobs(prompts, indices, "sampled"), calls)
        result["prime"] = dict(calls=calls, digests=[digest(prime[i]) for i in indices])
    first = sampled_control(prompts, slots, send, prefixes=True)
    second = sampled_control(prompts, slots, send, prefixes=True)
    result.update(sampled_control=first, sampled_repeat=second)
    # Changing RNG history may change sampled replies. Report this independently
    # from protocol failures and the greedy exact-match check.
    result["same_on_repeat"] = {
        a["sampling"]: sum(x == y for x, y in zip(a["digests"], b["digests"], strict=True))
        for a, b in zip(first, second, strict=True)
    }
    print("Identical sampled replies on repeat", result["same_on_repeat"])
    return result


def server_settings(info, slots, autoregressive):
    expected = dict(max_running_requests=slots, disable_radix_cache=True,
                    enable_deterministic_inference=True, speculative_algorithm=None if autoregressive else "DFLASH")
    if not autoregressive:
        expected.update(speculative_use_block_verification=True, attention_backend="flashinfer")
        if (info.get("speculative_num_draft_tokens") not in (4, 8)
                or info.get("speculative_draft_attention_backend") not in ("triton", "flashinfer")):
            raise ValueError("expected DFlash2 width 4 or 8 and a Triton or FlashInfer draft")
    if any(key not in info or info[key] != value for key, value in expected.items()):
        raise ValueError(f"expected server settings {expected}")
    for key in ("version", "attention_backend", "speculative_draft_attention_backend",
                "speculative_num_draft_tokens", "speculative_use_block_verification"):
        expected[key] = info.get(key)
    return expected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:31857")
    parser.add_argument("--workload", choices=WORKLOADS, default="holdout")
    parser.add_argument("--slots", type=int, choices=(4, 8), default=8)
    parser.add_argument("--autoregressive", action="store_true", help="expect the target without DFlash2")
    parser.add_argument("--sampled-only", choices=("fresh", "primed"),
                        help="on a fresh server, repeat seeded sampling with or without one preceding batch")
    args = parser.parse_args(argv)
    if args.out.resolve() == args.prompts.resolve():
        parser.error("output must differ from the prompt file")
    if args.sampled_only and args.out.exists():
        parser.error("use a fresh output file for the sampling control")
    prompts = json.loads(args.prompts.read_text())
    if (not isinstance(prompts, list) or len(prompts) != 32 or any(not p or not valid_token_ids(p) for p in prompts)
            or sha256(json.dumps(prompts).encode()).hexdigest() != WORKLOADS[args.workload]):
        parser.error("expected the pinned 32 token-ID prompts for the selected workload")
    base = args.base_url.rstrip("/")
    with urlopen(base + "/server_info", timeout=30) as response:
        info = json.load(response)
    try:
        expected = server_settings(info, args.slots, args.autoregressive)
    except ValueError as exc:
        parser.error(str(exc))

    def send(jobs, calls=None):
        return generate(base, jobs, args.autoregressive, calls=calls)

    if args.sampled_only:
        if info.get("random_seed") != 42:
            parser.error("sampled controls require server seed 42")
        expected["random_seed"] = 42
        initial = idle(base)
        result = sampled_only(prompts, args.slots, send, args.sampled_only)
        final = idle(base)
        result.update(initial=initial, final=final, passed=initial == final and not final["num_used_tokens"])
    else:
        result = audit(prompts, args.slots, send)
    result.update(prompt_sha256=WORKLOADS[args.workload], server=expected, max_new_tokens=LENGTH)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for row in result["passes"]:
        order = "reverse" if row["reverse"] else "forward"
        print(f"{row['companions']} {order} matched {row['identical']}/{row['total']}")
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
