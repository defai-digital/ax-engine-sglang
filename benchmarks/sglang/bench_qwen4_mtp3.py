"""Compare Qwen4 native MTP3 with the same prompt IDs and request budget."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

from bench_qwen4_dflash2 import MEASURED, compare_tokens, stream_pass, valid_prompt


PASS_ORDER = (1, 4, 4, 1)
LANES = ("sglang", "ax", "vllm")
LENGTH = 128
SEED = 42


def launch_config(args, lane):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("AX_", "FC1_", "SGLANG_"))}
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
    common = ["--host", "127.0.0.1", "--port", str(args.port), "--served-model-name", "qwen",
              "--trust-remote-code", "--disable-flashinfer-autotune"]
    if lane == "vllm":
        if args.vllm_site_packages is not None:
            env["PYTHONPATH"] = str(args.vllm_site_packages.resolve())
        command = [str(args.vllm_python), "-m", "vllm.entrypoints.cli.main", "serve", str(args.target),
                   *common, "--tensor-parallel-size", "1", "--max-model-len", "1792",
                   "--max-num-seqs", "4", "--gpu-memory-utilization", "0.75",
                   "--disable-prefix-caching", "--language-model-only", "--kv-cache-dtype", "bfloat16",
                   "--dtype", "bfloat16", "--seed", str(SEED),
                   "--speculative-config", '{"method":"mtp","num_speculative_tokens":3,'
                   '"index_share_for_mtp_iteration":true}']
    else:
        env["SGLANG_PLUGINS"] = "ax-engine" if lane == "ax" else "none"
        if lane == "ax":
            env["AX_QWEN4_MTP3"] = "1"
        command = [str(args.sglang_python), "-m", "sglang.launch_server", "--model-path", str(args.target),
                   *common, "--tp-size", "1", "--context-length", "1792",
                   "--max-running-requests", "4", "--mem-fraction-static", "0.75",
                   "--disable-radix-cache", "--skip-server-warmup", "--cuda-graph-max-bs-decode", "4",
                   "--kv-cache-dtype", "bf16", "--dtype", "bfloat16", "--enable-metrics",
                   "--random-seed", str(SEED), "--speculative-algorithm", "NEXTN",
                   "--speculative-num-steps", "3", "--speculative-eagle-topk", "1",
                   "--speculative-num-draft-tokens", "4"]
    env["PATH"] = os.pathsep.join((str(Path(command[0]).parent), env.get("PATH", os.defpath)))
    return command, env


def wait_for_server(process, base, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with status {process.returncode}")
        try:
            with urlopen(f"{base}/v1/models", timeout=2) as response:
                models = json.load(response)["data"]
            if any(model["id"] == "qwen" for model in models):
                return
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError("server did not become ready")


def stop_server(process):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            continue
        break


def spec_metrics(base):
    with urlopen(f"{base}/metrics", timeout=10) as response:
        return [line for line in response.read().decode().splitlines()
                if line.startswith(("sglang:spec_", "vllm:spec_decode_"))]


def run_lane(args, lane, prompts, prompt_sha):
    output = args.out / lane
    output.mkdir(parents=True, exist_ok=False)
    base = f"http://127.0.0.1:{args.port}"
    url = base + "/v1/completions"
    command, env = launch_config(args, lane)
    flags = {key: env[key] for key in ("SGLANG_PLUGINS", "AX_QWEN4_MTP3") if key in env}
    (output / "launch.json").write_text(json.dumps({"command": command, "flags": flags}, indent=2) + "\n")
    with (output / "server.log").open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_for_server(process, base, args.ready_timeout)
            passes = []
            for clients in PASS_ORDER:
                stream_pass(prompts, range(8), clients, url, "qwen", length=LENGTH, seed=SEED)
                before = spec_metrics(base)
                result = stream_pass(prompts, MEASURED, clients, url, "qwen", length=LENGTH, seed=SEED)
                result.update(prompt_sha256=prompt_sha, max_tokens=LENGTH, seed=SEED,
                              metrics_before=before, metrics_after=spec_metrics(base))
                prior = next((p for p in passes if p["c"] == clients), None)
                if prior is not None:
                    result["repeat"] = compare_tokens(prior, result)
                passes.append(result)
                (output / "passes.json").write_text(json.dumps(passes) + "\n")
                print(f"{lane} C{clients}: {result['tok_s']:.2f} output tok/s", flush=True)
            print(f"{lane} completed", flush=True)
        finally:
            stop_server(process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True, help="local checkpoint with its native MTP head")
    parser.add_argument("--prompts", type=Path, required=True, help="32 frozen token lists, the first 8 for warm-up")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lanes", nargs="+", choices=LANES, default=LANES)
    parser.add_argument("--sglang-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--vllm-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--vllm-site-packages", type=Path)
    parser.add_argument("--port", type=int, default=30271)
    parser.add_argument("--ready-timeout", type=float, default=1800)
    args = parser.parse_args()
    args.target = args.target.resolve()
    prompts = json.loads(args.prompts.read_text())
    if (not isinstance(prompts, list) or len(prompts) != 32
            or any(not valid_prompt(p, token_ids=True) or len(p) + LENGTH > 1792 for p in prompts)):
        parser.error("expected 32 nonempty token-ID lists that fit the 1792-token context with their output")
    if len(set(args.lanes)) != len(args.lanes):
        parser.error("lanes must be distinct")
    prompt_sha = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
    for lane in args.lanes:
        run_lane(args, lane, prompts, prompt_sha)


if __name__ == "__main__":
    main()
