"""At which context length does a tree round stop paying against a chain round? One client, tree and chain by turns.

    # both routes on one server; use another --seed on a second host
    python benchmarks/sglang/bench_tree_crossover.py run --out results/tree_context_crossover/raw/full \\
        --prompts prompts.ids.json --families prompts.meta.json
    # sampled chain rounds as the default server runs them, to check the first run's chain cost
    python benchmarks/sglang/bench_tree_crossover.py run --native --per-family 3 --out .../native --prompts ... --families ...
    # what a default launch does: `*-tree` is then the route the server picks for the length
    python benchmarks/sglang/bench_tree_crossover.py run --defaults --out .../defaults --prompts ... --families ...
    # the tables again, without a GPU
    python benchmarks/sglang/bench_tree_crossover.py summarize .../full/result.json

The server is `ax-engine-sglang serve --ax-auto` with AX_TREE_SAMPLING=1 and AX_TREE_MAX_CONTEXT=0, which gives sampled
and greedy requests the tree at every length. A sampled request with min_p gets chain rounds there, and so does a greedy one that asks for logprobs, so every
prompt runs as tree and as chain on one server, back to back, and the order alternates. min_p is 1e-6, which drops no
token that top_k 20 keeps in practice. It also turns off SGLang's fast path for sampled verification: compare
`sampled-chain` with `sampled-native` of a --native run before trusting a small difference.

Every length is a prefix of one text of Python source. It is loaded first, and a prompt behind it must read at least
90% of it from the cache. Times are decode times: the first streamed tokens and their verifications do not count.
--prompts holds lists of token IDs with the chat template, --families {"families": [...]} with one name for each."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_agent_context as agent  # noqa: E402

SAMPLED, GREEDY = agent.SETTINGS["axcode"], agent.SETTINGS["greedy"]
MODES = {"sampled-tree": (SAMPLED, {}), "sampled-chain": ({**SAMPLED, "min_p": 1e-6}, {}),
         "sampled-native": (SAMPLED, {}),   # chain rounds on a server with AX_TREE_SAMPLING=0
         "greedy-tree": (GREEDY, {}), "greedy-chain": (GREEDY, {"return_logprob": True})}
PAIRS = (("sampled-tree", "sampled-chain"), ("greedy-tree", "greedy-chain"))
NATIVE_PAIRS = (("sampled-native",), ("greedy-tree", "greedy-chain"))
LENGTHS = (0, 4096, 16384, 32768, 65536, 98304)


# ---- measurement ----

def ask(base_url, ids, mode, tokens, rid):
    sampling, extra = MODES[mode]
    body = {"input_ids": ids, "stream": True, "rid": rid, **extra,
            "sampling_params": {**sampling, "max_new_tokens": tokens, "ignore_eos": True}}
    request = urllib.request.Request(base_url + "/generate", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    first = last = None
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=1800) as response:
        for line in response:
            data = line[5:].strip() if line.startswith(b"data:") else b"[DONE]"
            if data == b"[DONE]":
                continue
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(f"{rid}: {event['error']}")
            if event["meta_info"].get("completion_tokens"):
                last = (time.perf_counter(), event["meta_info"])
                first = first or last
    if last is None or last[1]["completion_tokens"] != tokens:
        raise RuntimeError(f"{rid}: expected {tokens} tokens, got {last and last[1]['completion_tokens']}")
    return {"prompt": len(ids), "cached": last[1].get("cached_tokens") or 0, "tokens": tokens,
            "ttft": first[0] - started, "decode": last[0] - first[0], "first_tokens": first[1]["completion_tokens"],
            "verifications": last[1].get("spec_verify_ct") or 0,
            "first_verifications": first[1].get("spec_verify_ct") or 0}


def choose(families, per_family, seed):
    rng, chosen = random.Random(100 + seed), []
    for family in dict.fromkeys(families):
        pool = [index for index, name in enumerate(families) if name == family]
        if len(pool) < per_family:
            raise SystemExit(f"--per-family {per_family}: only {len(pool)} prompts are {family}")
        rng.shuffle(pool)
        chosen += pool[:per_family]
    rng.shuffle(chosen)
    return chosen


def schedule(chosen, pairs, seed):
    """(prompt index, mode) in the order they run: the route that goes first alternates."""
    return [(index, mode) for turn, index in enumerate(chosen) for pair in pairs
            for mode in (pair if (turn + seed) % 2 else pair[::-1])]


def run_length(base_url, encode, context, prompts, families, order, tokens):
    agent.flush(base_url)
    if context:
        agent.generate(base_url, context, GREEDY, 1, f"load-{len(context)}")
    rows, end = [], encode(agent.END + "\n")
    for index, mode in order:
        ids = context + end + prompts[index] if context else prompts[index]
        row = ask(base_url, ids, mode, tokens, f"{mode}-{len(context)}-{index}")
        if row["cached"] < 0.9 * len(context):
            raise RuntimeError(f"{mode}, {len(context)} tokens: only {row['cached']} came from the cache")
        rows.append({"mode": mode, "length": len(context), "index": index, "family": families[index], **row})
    return rows


def server_env(args):
    if args.defaults:
        return {}
    return {"AX_TREE_SAMPLING": "0" if args.native else "1", "AX_TREE_MAX_CONTEXT": "0"}


def run(args):
    from transformers import AutoTokenizer
    prompts, families = json.loads(args.prompts.read_text()), json.loads(args.families.read_text())["families"]
    tokenizer = AutoTokenizer.from_pretrained(args.target)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    shape = argparse.Namespace(seed=20261225 + args.seed, sessions=1, context_tokens=max(*args.lengths, 256), tool_tokens=1, turns=1)
    text = agent.build_sessions(encode, args.corpus or agent.default_corpus(), shape)[0]["base"]
    pairs = NATIVE_PAIRS if args.native else PAIRS
    order = schedule(choose(families, args.per_family, args.seed), pairs, args.seed)
    args.out.mkdir(parents=True)
    agent.LANES["crossover"] = (None, server_env(args))
    command, flags = agent.launch("crossover", args)
    agent.write_json(args.out / "launch.json", {"command": command, "flags": flags, "order": order, "seed": args.seed})
    env = {key: value for key, value in os.environ.items() if not key.startswith(("FC1_", "AX_", "SGLANG_"))}
    env.update(flags, CUDA_VISIBLE_DEVICES=str(args.gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               PATH=str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", os.defpath))
    limit = 12000 if agent.wait_for_idle_gpu(args.gpu) else 0     # a Jetson shares its memory with the host
    base_url = f"http://127.0.0.1:{args.port}"
    with (args.out / "server.log").open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        guard = agent.MemoryGuard(process, limit, args.out / "memory.log") if limit else None
        try:
            if guard:
                guard.start()
            info, rows = agent.wait_until_ready(process, base_url, "crossover", args.ready_timeout), []
            for mode in dict.fromkeys(mode for pair in pairs for mode in pair):       # not recorded
                ask(base_url, prompts[0], mode, 64, f"warm-{mode}")
            for length in sorted(args.lengths, reverse=bool(args.seed % 2)):
                rows += run_length(base_url, encode, text[:length], prompts, families, order, args.output_tokens)
                agent.write_json(args.out / "result.json", {"server": info, "rows": rows})
                print(f"{length} tokens of context done", flush=True)
        finally:
            if guard:
                guard.done.set()
            agent.stop_server(process)
    show(rows)


# ---- summary ----

def cost(rows):
    """(milliseconds per verification, tokens per verification) after the first streamed tokens."""
    rounds = sum(row["verifications"] - row["first_verifications"] for row in rows)
    return (1000 * sum(row["decode"] for row in rows) / rounds,
            sum(row["tokens"] - row["first_tokens"] for row in rows) / rounds)


def gain(tree, chain):
    """How much faster the tree decodes, in percent."""
    (tree_ms, tree_tokens), (chain_ms, chain_tokens) = cost(tree), cost(chain)
    return 100 * (tree_tokens / tree_ms * chain_ms / chain_tokens - 1)


def interval(tree, chain, seed=0):
    """95% bootstrap interval of the gain. A prompt's tree and chain requests are drawn together."""
    rng, pairs = random.Random(seed), list(zip(tree, chain))
    draws = sorted(gain(*zip(*rng.choices(pairs, k=len(pairs)))) for _ in range(4000))
    return draws[100], draws[3899]


def compare(rows):
    """One entry for each pair of routes and context length."""
    cells = defaultdict(dict)
    for row in rows:
        cells[row["mode"], row["length"]][row["index"]] = row
    result = []
    for tree, chain in PAIRS:
        for length in sorted({length for mode, length in cells if mode == tree}):
            left, right = cells[tree, length], cells.get((chain, length), {})
            shared = sorted(left.keys() & right.keys())
            if not shared:
                continue
            a, b = [left[index] for index in shared], [right[index] for index in shared]
            families = {name: gain([row for row in a if row["family"] == name], [row for row in b if row["family"] == name])
                        for name in sorted({row["family"] for row in a})}
            result.append({"sampling": tree.partition("-")[0], "length": length, "prompts": len(shared), "tree": cost(a),
                           "chain": cost(b), "gain": gain(a, b), "interval": interval(a, b), "families": families})
    return result


def show(rows):
    for cell in compare(rows):
        (tree_ms, tree_tokens), (chain_ms, chain_tokens), (low, high) = cell["tree"], cell["chain"], cell["interval"]
        families = ", ".join(f"{name} {value:+.1f}" for name, value in cell["families"].items())
        print(f"{cell['sampling']:7} {cell['length']:6d}: tree {tree_ms:.1f} ms x {tree_tokens:.2f}, chain {chain_ms:.1f} ms x "
              f"{chain_tokens:.2f}, tree {cell['gain']:+.1f}% [{low:+.1f}, {high:+.1f}] ({families})")
    for length in sorted({row["length"] for row in rows if row["mode"] == "sampled-native"}):
        ms, tokens = cost([row for row in rows if (row["mode"], row["length"]) == ("sampled-native", length)])
        print(f"native  {length:6d}: chain {ms:.1f} ms x {tokens:.2f}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("summarize", help="print the table of finished runs").add_argument("results", type=Path, nargs="+")
    command = commands.add_parser("run", help="start a server and measure")
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--prompts", type=Path, required=True)
    command.add_argument("--families", type=Path, required=True)
    command.add_argument("--target", default=agent.TARGET)
    command.add_argument("--draft", default=agent.DRAFT)
    command.add_argument("--corpus", type=Path, help="directory of Python files (default: the installed SGLang)")
    command.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS), help="0 is the prompt alone")
    command.add_argument("--per-family", type=int, default=12, help="prompts of each family at every length")
    command.add_argument("--output-tokens", type=int, default=256)
    server = command.add_mutually_exclusive_group()
    server.add_argument("--native", action="store_true", help="the server with AX_TREE_SAMPLING=0")
    server.add_argument("--defaults", action="store_true", help="the server with the launch defaults alone")
    command.add_argument("--seed", type=int, default=0, help="prompts and text; an odd one starts at the longest context")
    command.add_argument("--slots", type=int, default=8)
    command.add_argument("--context-length", type=int, default=131072)
    command.add_argument("--server-arg", action="append", default=[])
    command.add_argument("--gpu", type=int, default=0)
    command.add_argument("--port", type=int, default=30517)
    command.add_argument("--ready-timeout", type=float, default=3600)
    args = parser.parse_args(argv)
    if args.command == "run" and (min(args.lengths) < 0 or args.per_family < 1 or args.output_tokens < 32):
        parser.error("--lengths must not be negative, --per-family at least 1 and --output-tokens at least 32")
    return args


if __name__ == "__main__":
    options = parse_args()
    if options.command == "run":
        run(options)
    else:
        for path in options.results:
            print(path)
            show(json.loads(path.read_text())["rows"])
