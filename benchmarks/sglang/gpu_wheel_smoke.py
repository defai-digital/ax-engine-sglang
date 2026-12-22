import argparse
import json
from pathlib import Path
import re
import time
import urllib.request


def request_batch(base, prompts, length, temperature=0):
    body = {
        "text": prompts,
        "sampling_params": {"temperature": temperature, "max_new_tokens": length, "ignore_eos": True},
    }
    if temperature:
        body["sampling_params"]["top_p"] = 0.95
    req = urllib.request.Request(base + "/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        results = json.load(response)
    if not isinstance(results, list) or len(results) != len(prompts):
        raise AssertionError(f"expected {len(prompts)} responses, got {type(results).__name__}")
    rows = []
    for result in results:
        meta = result["meta_info"]
        if meta.get("completion_tokens") != length or meta.get("finish_reason", {}).get("type") != "length":
            raise AssertionError(f"incomplete generation: {meta}")
        if not meta.get("spec_verify_ct"):
            raise AssertionError(f"no speculative verification reported: {meta}")
        rows.append({"completion_tokens": meta["completion_tokens"], "spec_verify_ct": meta["spec_verify_ct"]})
    return rows


def server_exited(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] == "Z"
    except FileNotFoundError:
        return True


def wait_for_server(base, model_path, timeout, pid):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server_exited(pid):
            raise RuntimeError(f"server process {pid} exited during startup")
        try:
            with urllib.request.urlopen(base + "/get_server_info", timeout=2) as response:
                info = json.load(response)
            if info.get("speculative_algorithm") != "FC1_DFLASH_TREE":
                raise RuntimeError(f"unexpected server at {base}: {info.get('speculative_algorithm')}")
            if Path(info.get("model_path", "")).resolve() != model_path.resolve():
                raise RuntimeError(f"unexpected model at {base}: {info.get('model_path')}")
            return info
        except OSError:
            pass
        time.sleep(2)
    raise TimeoutError(f"server did not become ready within {timeout} seconds")


def read_rounds(path):
    lines = path.read_text().split("\n") if path.exists() else [""]
    unfinished = lines.pop()    # empty when the last line is complete
    rows = [json.loads(line) for line in lines]
    try:
        rows.append(json.loads(unfinished)) if unfinished else None
    except json.JSONDecodeError:
        pass    # the server is still writing its last line
    return rows


def wait_for_rounds(path, predicate, description):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        rounds = read_rounds(path)
        matching = [row for row in rounds if predicate(row)]
        if matching:
            return rounds, matching
        time.sleep(1)
    raise AssertionError(f"no rounds recorded for {description}")


def check_log(path):
    log = path.read_text(errors="replace")
    failures = [marker for marker in ("Scheduler hit an exception", "Capture cuda graph failed",
                                      "illegal memory access") if marker in log]
    if failures:
        raise AssertionError(f"server log contains failures: {failures}")


def check_health(base, pid):
    if server_exited(pid):
        raise AssertionError(f"server process {pid} exited during the checks")
    with urllib.request.urlopen(base + "/health", timeout=30) as response:
        if response.status != 200:
            raise AssertionError(f"server is not healthy after the checks: {response.status}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--server-pid", type=int, required=True)
    parser.add_argument("--rounds", type=Path, help="the server's AX_ROUND_DUMP file")
    parser.add_argument("--auto", action="store_true",
                        help="check an --ax-auto launch: one to eight requests, greedy and sampled, no round dump")
    parser.add_argument("--slots", type=int, default=8, help="request slots an --auto server should have")
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--ready-timeout", type=int, default=3600)   # a first B200 start took 34 minutes
    args = parser.parse_args()
    if not args.auto and args.rounds is None:
        parser.error("--rounds is required without --auto")

    info = wait_for_server(args.base, args.model_path, args.ready_timeout, args.server_pid)
    prompts = [
        "Write a Python function that returns the nth Fibonacci number.",
        "Solve 37 * 19 and explain the calculation.",
        "Summarize the benefits of tests in one paragraph.",
    ]
    if args.auto:
        if info.get("max_running_requests") != args.slots:
            raise AssertionError(f"the server should have {args.slots} slots, not {info.get('max_running_requests')}")
        sizes = re.escape(str(list(range(1, args.slots + 1))))
        if args.slots > 1 and not re.search(rf"chain graph runner width 8: .*batch sizes {sizes}",
                                            args.server_log.read_text(errors="replace")):
            raise AssertionError(f"the --ax-auto server captured no width-8 chain graphs for {args.slots} requests")
        eight = [prompts[i % len(prompts)] for i in range(8)]
        results = {"c1": request_batch(args.base, prompts[:1], 128), "c8": request_batch(args.base, eight, 128),
                   "sampled": request_batch(args.base, prompts[:2], 64, temperature=0.7)}
        finish(args, info, results)
        return
    results = {}
    for clients, nodes in ((2, 32), (3, 16)):
        rows = request_batch(args.base, prompts[:clients], 128)
        rounds, matching = wait_for_rounds(
            args.rounds,
            lambda row: row.get("kind") == "tree" and row.get("bs") == clients
            and len(row.get("nodes", ())) == nodes,
            f"batch {clients} with {nodes} nodes",
        )
        if any(row.get("graph") is not True for row in matching):
            raise AssertionError(f"batch {clients} did not consistently replay its graph: {matching}")
        results[f"c{clients}"] = {"requests": rows, "rounds": len(matching), "nodes": nodes}

    for row in rounds:
        if row.get("bs") not in (2, 3):
            continue
        expected = 32 if row["bs"] == 2 else 16
        if row.get("kind") != "tree" or len(row.get("nodes", ())) != expected or row.get("graph") is not True:
            raise AssertionError(f"unexpected greedy batched round: {row}")

    results["chain"] = {"requests": request_batch(args.base, prompts[:2], 64, temperature=0.7)}
    _, chain = wait_for_rounds(
        args.rounds,
        lambda row: row.get("kind") == "chain" and row.get("bs") == 2 and row.get("graph") is True,
        "two-request replay chain",
    )
    results["chain"]["rounds"] = len(chain)

    finish(args, info, results)


def finish(args, info, results):
    check_health(args.base, args.server_pid)
    check_log(args.server_log)
    summary = {"server": {key: info.get(key) for key in (
        "model_path", "speculative_algorithm", "attention_backend", "fp4_gemm_runner_backend")},
        "checks": results}
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
