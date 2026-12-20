"""Compare Tendem greedy replies with their serial references while other requests sample."""
import argparse
import json
from pathlib import Path
import re
from urllib.request import urlopen

from bench_qwen4_dflash2 import MEASURED, valid_token_ids
from bench_tendem import select_indices
from bench_thor_sustained import digest, is_tendem_chain, server_settings, write_checkpoint
from check_qwen4_mixed import LENGTH, audit, generate, sampled_control, sampled_only
from check_stream_reuse import idle
from check_thor_capacity import TENDEM_DIGESTS, allocations, retractions


def settings(info, expect):
    algorithm = {"chain": "DFLASH", "tree": "FC1_DFLASH_TREE", "target": None}[expect]
    expected = dict(version="1.0.0", context_length=4096, random_seed=42, disable_radix_cache=True,
                    enable_deterministic_inference=True, attention_backend="triton", speculative_algorithm=algorithm)
    if expect == "tree":
        expected.update(speculative_num_draft_tokens=32, enable_linear_replayssm_spec=True)
    if (info.get("max_running_requests") not in (4, 8) or (expect == "chain" and not is_tendem_chain(info))
            or any(k not in info or info[k] != value for k, value in expected.items())):
        raise ValueError(f"expected the four- or eight-slot Tendem {expect} configuration")
    return server_settings(info)


def selector_record(log, start, enabled, sampled_only_run):
    """The server API describes the chain, but only the log records selector activation."""
    count = retractions(log, start)
    declared = False
    widths = []
    with log.open("rb") as handle:
        for line in handle:
            if b"AX_DFLASH_MIXED_GREEDY uses the greedy argmax" in line:
                declared = True
            if match := re.search(rb"AX_DFLASH_MIXED_GREEDY selected greedy rows at width (\d+)", line):
                widths.append(int(match[1]))
    expected = [8] if enabled and not sampled_only_run else []
    return dict(expected_enabled=enabled, declared=declared, widths=widths, retracted_requests=count,
                passed=declared == enabled and widths == expected and count == 0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:30517")
    parser.add_argument("--expect", choices=("chain", "tree", "target"), default="chain")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--sampled-control", action="store_true",
                          help="record three sampled passes after the mixed audit, including its RNG history")
    sampling.add_argument("--sampled-only", choices=("fresh", "primed"),
                          help="on a fresh server, repeat seeded sampling with or without one preceding batch")
    parser.add_argument("--server-log", type=Path, help="dedicated, append-only log for this chain launch")
    parser.add_argument("--expect-selector", choices=("on", "off"), help="verify the selector using --server-log")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("use a fresh output file")
    if bool(args.server_log) != bool(args.expect_selector) or (args.server_log and args.expect != "chain"):
        parser.error("provide --server-log and --expect-selector together for --expect chain")
    base = args.base_url.rstrip("/")
    with urlopen(base + "/server_info", timeout=30) as response:
        server = settings(json.load(response), args.expect)
    slots = server["max_running_requests"]
    source = json.loads((args.receipts / "release-prompts.ids.json").read_bytes())
    families = json.loads((args.receipts / "release-prompts.meta.json").read_bytes())["families"]
    warmup, indices = select_indices(families, 32, 40, max_clients=8)
    if len(source) != len(families):
        parser.error("prompt and family counts differ")
    prompts = [source[i] for i in warmup + indices]
    prompt_hash = digest([prompts[i] for i in MEASURED])
    if prompt_hash != TENDEM_DIGESTS[32] or any(not ids or not valid_token_ids(ids) for ids in prompts):
        parser.error("expected Tendem release prompt IDs")

    def send(jobs, calls=None):
        return generate(base, jobs, args.expect == "target", calls=calls)

    if args.server_log:
        allocations(args.server_log, server, True)
        start = args.server_log.stat()
    initial = idle(base)
    if args.sampled_only:
        result = sampled_only(prompts, slots, send, args.sampled_only)
    else:
        result = audit(prompts, slots, send, collect_calls=True)
    for row in result["passes"]:
        print(f"{row['companions']} reverse={row['reverse']} matched {row['identical']}/{row['total']}")
    if args.sampled_control:
        result["sampled_control"] = sampled_control(prompts, slots, send)
    final = idle(base)
    result.update(server=server, warmup=warmup, indices=indices, prompt_sha256=prompt_hash, output_length=LENGTH,
                  initial=initial, final=final, passed=result["passed"] and initial == final and not final["num_used_tokens"])
    if args.server_log:
        check = selector_record(args.server_log, start, args.expect_selector == "on", bool(args.sampled_only))
        result.update(selector=check, passed=result["passed"] and check["passed"])
        print("Selector log check", check)
    write_checkpoint(args.out, result)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
