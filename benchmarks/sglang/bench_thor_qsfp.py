"""Measure a dedicated Thor link, or run a stock SGLang PP2 path A/B over SSH."""
import argparse
from contextlib import contextmanager
import ipaddress
import json
from pathlib import Path
import re
import shlex
import signal
import statistics
import subprocess
import time

SSH = ("ssh", "-oBatchMode=yes", "-oConnectTimeout=5", "-oStrictHostKeyChecking=yes")


def ssh(host, *args, check=True, timeout=20):
    return subprocess.run([*SSH, host, shlex.join(args)], text=True, capture_output=True,
                          check=check, timeout=timeout)


def addresses(host, interface):
    items = json.loads(ssh(host, "ip", "-j", "-4", "address", "show", "dev", interface).stdout)
    return [entry["local"] for item in items for entry in item["addr_info"]
            if entry["scope"] == "global"]


@contextmanager
def isolated_link(hosts, interface, network):
    added = []
    results = [str(ip) for ip in network.hosts()]
    for host in hosts:
        link = json.loads(ssh(host, "ip", "-j", "link", "show", "dev", interface).stdout)[0]
        if "LOWER_UP" not in link["flags"] or addresses(host, interface):
            raise RuntimeError(f"{host} {interface} must be up with no global IPv4")
        routes = json.loads(ssh(host, "ip", "-j", "-4", "route", "show", "table", "all").stdout)
        if any(network.overlaps(ipaddress.ip_network(route["dst"], strict=False))
               for route in routes if route.get("dst", "default") != "default"):
            raise RuntimeError(f"test prefix overlaps an existing IPv4 route on {host}")
    try:
        for host, address in zip(hosts, results):
            cidr = f"{address}/{network.prefixlen}"
            ssh(host, "sudo", "-n", "ip", "address", "add", cidr, "dev", interface)
            added.append((host, cidr))
        yield results
    finally:
        failures = []
        for host, cidr in reversed(added):
            try:
                ssh(host, "sudo", "-n", "ip", "address", "del", cidr, "dev", interface)
            except (OSError, subprocess.SubprocessError) as error:
                failures.append(f"{host} {cidr} {interface}: {error}")
        if failures:
            raise RuntimeError("could not remove test addresses: " + "; ".join(failures))


def verify_route(host, local, peer, interface):
    route = json.loads(ssh(host, "ip", "-j", "route", "get", peer, "from", local).stdout)[0]
    if route["dev"] != interface:
        raise RuntimeError(f"expected path via {interface}, got {route['dev']}")

def pings(host, local, peer, interface, samples):
    verify_route(host, local, peer, interface)
    result = ssh(host, "ping", "-n", "-I", local, "-c", str(samples), "-i", "0.1",
                 "-W", "1", peer, timeout=25)
    rtts = [float(n) for n in re.findall(r"time[=<]([0-9.]+)", result.stdout)]
    if len(rtts) != samples:
        raise RuntimeError(f"expected {samples} RTT samples, got {len(rtts)}")
    return {"samples": samples, "median_ms": statistics.median(rtts), "max_ms": max(rtts)}


def throughput(hosts, ips, port, reverse, seconds):
    server = subprocess.Popen([*SSH, hosts[1], shlex.join(
        ["timeout", str(seconds + 20), "iperf3", "-s", "-1", "-B", ips[1], "-p", str(port)])],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        for _ in range(10):
            if server.poll() is not None:
                raise RuntimeError(f"iperf server exited: {server.stderr.read()}")
            if f"{ips[1]}:{port}" in ssh(hosts[1], "ss", "-ltnH").stdout:
                break
            time.sleep(0.3)
        else:
            raise RuntimeError(f"iperf server not listening on port {port}")
        cmd = ["iperf3", "-c", ips[1], "-B", ips[0], "-p", str(port),
               "-t", str(seconds), "-J"]
        if reverse:
            cmd.append("-R")
        result = ssh(hosts[0], *cmd, timeout=seconds + 15, check=False)
        raw = json.loads(result.stdout)
        if result.returncode or raw.get("error"):
            raise RuntimeError(raw.get("error") or result.stderr)
        return {"tcp_gbps": raw["end"]["sum_received"]["bits_per_second"] / 1e9,
                "retransmits": raw["end"]["sum_sent"].get("retransmits", 0)}
    finally:
        if server.poll() is None:
            server.terminate()
        server.communicate(timeout=5)


def probe(hosts, ips, interface, port, seconds):
    rtts = [pings(host, ips[i], ips[1-i], interface, 20) for i, host in enumerate(hosts)]
    rates = [throughput(hosts, ips, port+i, bool(i), seconds) for i in range(2)]
    speed = [int(ssh(host, "cat", f"/sys/class/net/{interface}/speed").stdout)
             for host in hosts]
    return {"interface": interface, "link_mbps": speed, "rtt": rtts, "tcp": rates}


def socket_evidence(log, sockets, interface, local, peer):
    bootstrap = rf"\bBootstrap\s*:\s*Using\s+{re.escape(interface)}:"
    return {
        "bootstrap_on_interface": re.search(bootstrap, log) is not None,
        "socket_transport_on_interface": any("NET/Socket" in line and f"{interface}:" in line
                                             for line in log.splitlines()),
        "peer_tcp_on_interface": any(
            (f"{local}:" in line or f"{local}]:" in line) and
            (f"{peer}:" in line or f"{peer}]:" in line)
            for line in sockets.splitlines()),
    }


def run_pp(args, ips, interface, suffix):
    run = args.out / suffix
    run.mkdir()
    name = f"ax-thor-pp2-{suffix}-{args.port}"
    cache_mount = f' -v "$HOME/{args.cache_subdir}:/root/.cache" ' if args.cache_subdir else ""
    processes, handles = [], []
    port = args.port
    cli = [
        "--model-path", "/weights", "--served-model-name", "qwen", "--trust-remote-code",
        "--tp-size", "1", "--pp-size", "2", "--nnodes", "2", "--dist-init-addr",
        f"{ips[0]}:{port + 1}", "--disable-overlap-schedule", "--scheduler-recv-interval", "1",
        "--host", "127.0.0.1", "--port", str(port), "--context-length", "4096",
        "--max-total-tokens", "8192", "--mem-fraction-static", "0.7",
        "--chunked-prefill-size", "512", "--max-running-requests", "8",
        "--skip-server-warmup", "--disable-radix-cache", "--disable-flashinfer-autotune",
        "--random-seed", "42", "--kv-cache-dtype", "bfloat16", "--attention-backend", "triton",
        "--fp4-gemm-backend", "flashinfer_cutlass",
        "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph",
    ]
    py = "python3 -u -m sglang.launch_server"
    (run / "launch.json").write_text(json.dumps({"image": args.image, "cli": cli,
                                                 "interface": interface}, indent=2) + "\n")
    for i, host in enumerate(args.hosts):
        verify_route(host, ips[i], ips[1-i], interface)
    try:
        for i, host in enumerate(args.hosts):
            start = ("docker run --pull=never --rm --runtime=nvidia --network host "
                     "--shm-size=16g --entrypoint /bin/bash "
                     + shlex.join(["--name", name, "-e", "SGLANG_PLUGINS=none", "-e",
                                   f"NCCL_SOCKET_IFNAME=={interface}", "-e",
                                   f"GLOO_SOCKET_IFNAME={interface}", "-e", "NCCL_IB_DISABLE=1",
                                   "-e", "NCCL_SOCKET_FAMILY=AF_INET", "-e", "NCCL_NET=Socket",
                                   "-e", "NCCL_DEBUG=INFO",
                                   "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1"])
                     + ' -v "$HOME/' + args.model_subdir + ':/weights:ro" ' + cache_mount
                     + shlex.join([args.image, "-lc", py + " " + shlex.join(
                         [*cli, "--node-rank", str(i)])]))
            log = (run / f"rank{i}.log").open("w")
            handles.append(log)
            processes.append(subprocess.Popen([*SSH, host, start], stdout=log, stderr=log))
        deadline = time.monotonic() + args.startup_timeout
        while time.monotonic() < deadline:
            if any(p.poll() is not None for p in processes):
                raise RuntimeError(f"{suffix} rank exited before readiness")
            if ssh(args.hosts[0], "curl", "-fsS", "--noproxy", "*", "--max-time", "2",
                   f"http://127.0.0.1:{port}/ready", check=False).returncode == 0:
                break
            time.sleep(3)
        else:
            raise TimeoutError(f"{suffix} readiness timed out")
        info = json.loads(ssh(args.hosts[0], "curl", "-fsS", "--noproxy", "*", "--max-time", "5",
                              f"http://127.0.0.1:{port}/server_info").stdout)
        (run / "server_info.json").write_text(json.dumps(info, indent=2) + "\n")
        if (info.get("version"), info.get("pp_size"), info.get("tp_size"), info.get("nnodes"),
                info.get("speculative_algorithm")) != ("1.0.0", 2, 1, 2, None):
            raise RuntimeError("expected stock SGLang 1.0.0 PP2/TP1 AR on two nodes")
        # Drive HTTP from rank 0 to keep SSH or management RTT out of timing.
        # Read the same frozen prompts on rank 0 for both link conditions.
        script = r"""
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, statistics, sys, time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener
opener = build_opener(ProxyHandler({}))
receipts, port = sys.argv[1:]
root = Path.home() / receipts
raw = (root / 'release-prompts.ids.json').read_bytes()
prompts = json.loads(raw)
families = json.loads((root / 'release-prompts.meta.json').read_bytes())['families']
groups = [[i for i, label in enumerate(families) if label == family]
          for family in ('code', 'math', 'chat')]
indices = [i for group in zip(*(group[:3] for group in groups)) for i in group][:8]
warm = [group[8] for group in groups] + [groups[0][9]]

def complete(i):
    payload = json.dumps(dict(model='qwen', prompt=prompts[i], max_tokens=64,
                              temperature=0, ignore_eos=True, seed=42)).encode()
    req = Request(f'http://127.0.0.1:{port}/v1/completions', data=payload,
                  headers={'Content-Type': 'application/json'})
    start = time.perf_counter()
    with opener.open(req, timeout=180) as response:
        result = json.load(response)
    elapsed = time.perf_counter() - start
    choice = result['choices'][0]
    if result['usage']['completion_tokens'] != 64 or choice['finish_reason'] != 'length':
        raise ValueError(f'prompt {i} did not produce exactly 64 output tokens')
    return {'index': i, 'seconds': elapsed,
            'text_sha256': hashlib.sha256(choice['text'].encode()).hexdigest()}

def run(which, clients):
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=clients) as pool:
        rows = list(pool.map(complete, which))
    wall = time.perf_counter() - start
    return dict(c=clients, wall_s=wall, tok_s=64 * len(rows) / wall,
                request_p50_s=statistics.median(row['seconds'] for row in rows), requests=rows)

for c in (1, 4):
    run(warm, c)
passes = [run(indices, c) for c in (1, 4, 4, 1)]
print(json.dumps({'passes': passes, 'prompt_indices': indices, 'output_tokens': 64, 'seed': 42,
                  'prompt_sha256': hashlib.sha256(raw).hexdigest()}))
"""
        def counters():
            ports = (args.management, args.qsfp)
            counters = [f"/sys/class/net/{port}/statistics/{key}" for port in ports
                        for key in ("rx_bytes", "tx_bytes")]
            return [[int(value) for value in ssh(host, "cat", *counters).stdout.split()]
                    for host in args.hosts]

        before = counters()
        result = subprocess.run([*SSH, args.hosts[0], shlex.join(
            ["python3", "-c", script, args.receipts_subdir, str(port)])],
            text=True, capture_output=True, timeout=900)
        (run / "client.log").write_text(result.stdout + result.stderr)
        result.check_returncode()
        after = counters()
        data = json.loads(result.stdout)
        data["interface"] = interface
        data["interface_bytes"] = [
            {port: dict(rx=a[2*j] - b[2*j], tx=a[2*j+1] - b[2*j+1])
             for j, port in enumerate((args.management, args.qsfp))}
            for a, b in zip(after, before)]
        evidence = []
        for i in range(2):
            log = (run / f"rank{i}.log").read_text()
            sockets = ssh(args.hosts[i], "ss", "-ntH", "state", "established").stdout
            evidence.append(socket_evidence(log, sockets, interface, ips[i], ips[1-i]))
        data["path_evidence"] = evidence
        if not all(all(rank.values()) for rank in evidence):
            raise RuntimeError("PP2 ran, but the socket data path could not be verified on both ranks")
        return data
    finally:
        try:
            for host in args.hosts:
                try:
                    ssh(host, "docker", "rm", "-f", name, check=False, timeout=45)
                except (OSError, subprocess.SubprocessError) as error:
                    print(f"cleanup of {name} on {host}: {error}", flush=True)
            for process in processes:
                if process.poll() is None:
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        finally:
            for log in handles:
                log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("network", "pp2"))
    parser.add_argument("--hosts", nargs=2, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--management", default="enP2p1s0")
    parser.add_argument("--qsfp", default="mgbe0_0")
    parser.add_argument("--network", type=ipaddress.IPv4Network, default="198.18.17.0/30")
    parser.add_argument("--port", type=int, default=30670)
    parser.add_argument("--seconds", type=int, default=5)
    parser.add_argument("--reverse-order", action="store_true", help="run QSFP before management")
    parser.add_argument("--cache-subdir", help="optional existing home-relative container cache path")
    parser.add_argument("--startup-timeout", type=int, default=600)
    parser.add_argument("--image", default=("lmsysorg/sglang@sha256:"
                                            "02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97"))
    parser.add_argument("--model-subdir", default="ax-engine-sglang-models/27b-nvfp4")
    parser.add_argument("--receipts-subdir", default="ax-tendem-20261202/bf/receipts")
    args = parser.parse_args()
    if (args.network.prefixlen != 30 or not args.network.subnet_of(ipaddress.ip_network("198.18.0.0/15"))
            or not 1024 <= args.port <= 65530 or not 1 <= args.seconds <= 30
            or not all(re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", path)
                       and not {"..", "."}.intersection(path.split("/"))
                       for path in (args.model_subdir, args.cache_subdir or args.model_subdir))):
        parser.error("need a /30 inside 198.18.0.0/15, a user port, 1–30 seconds and a simple model path")
    if len(set(args.hosts)) != 2 or args.management == args.qsfp:
        parser.error("require two distinct hosts and separate management and QSFP interfaces")
    args.out.mkdir(parents=True)
    if any(ssh(host, "docker", "ps", "-q").stdout.strip() for host in args.hosts):
        parser.error("reserve both hosts before running the network or PP2 measurement")
    management = [addresses(host, args.management) for host in args.hosts]
    if any(len(ips) != 1 for ips in management):
        parser.error("each host must have exactly one global IPv4 on the management interface")
    paths = {}
    order = ("qsfp", "management") if args.reverse_order else ("management", "qsfp")
    for label in order:
        try:
            if label == "management":
                ips = [entry[0] for entry in management]
                paths[label] = (probe(args.hosts, ips, args.management, args.port, args.seconds)
                                if args.phase == "network" else run_pp(args, ips, args.management, label))
            else:
                with isolated_link(args.hosts, args.qsfp, args.network) as ips:
                    if args.phase == "network":
                        paths[label] = probe(args.hosts, ips, args.qsfp, args.port, args.seconds)
                    else:
                        for i, host in enumerate(args.hosts):
                            pings(host, ips[i], ips[1-i], args.qsfp, 3)
                        paths[label] = run_pp(args, ips, args.qsfp, label)
            print(f"{label}: measured", flush=True)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            paths[label] = {"error": str(exc)}
            print(f"{label}: {type(exc).__name__}: {exc}", flush=True)
        (args.out / "results.json").write_text(json.dumps(paths, indent=2) + "\n")
    raise SystemExit(int(any("error" in item for item in paths.values())))


if __name__ == "__main__":
    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    main()
