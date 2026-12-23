"""Time numerical or unscored questions on Thor with normal EOS stopping, fixed groups and continuous refill."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
from pathlib import Path
import re
from time import perf_counter
from urllib.request import urlopen
from uuid import uuid4

from bench_thor_sustained import digest, is_tendem_chain, server_settings
from check_stream_reuse import idle
from stress_multiuser import generation_result, post


INSTRUCTION = ("\n\nSolve the problem. Show only the calculation or reasoning needed to answer it. "
               "On the final line write #### followed by the numeric answer, without units.")
NUMBER = r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
CAP = 1536


def answer_key_digest(prompts):
    """Hash exact numeric values without rounding to the current decimal precision."""
    def canonical(value):
        if not value:
            return "0"
        sign, digits, _ = value.as_tuple()
        return sign, "".join(map(str, digits)).rstrip("0"), value.adjusted()

    return digest([canonical(p["expected"]) for p in prompts])


def score(text, expected):
    """Use the same permissive and strict scores as the numerical comparison."""
    text = text.strip()
    last = text.split("\n")[-1]
    strict = text.count("####") == 1 and re.fullmatch(r"####\s*" + NUMBER, last.strip())
    numbers = (re.findall(r"####\s*\$?\s*" + NUMBER, text)
               or re.findall(r"(?i)\b(?:final\s+)?answer\s*(?:is|=|:)\s*\$?\s*" + NUMBER, text)
               or re.findall(r"^\s*\$?\s*" + NUMBER + r"\.?\s*$", last))
    correct = bool(numbers) and Decimal(numbers[-1].replace(",", "")) == expected
    return correct, bool(correct and strict)


def prepare(items, tokenizer, *, unscored=False):
    prompts = []
    for item in items:
        if not unscored and item["task"] not in ("gsm8k", "python-trace"):
            continue
        question = item["question"]
        if not isinstance(question, str) or not question.strip():
            raise ValueError("expected a nonempty question")
        messages = [dict(role="user", content=question if unscored else question + INSTRUCTION)]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError("expected nonempty prompt IDs")
        prompt = dict(id=item["id"], task="open" if unscored else item["task"], ids=ids)
        if not unscored:
            expected = Decimal(str(item["expected"]))
            if not expected.is_finite():
                raise ValueError("expected a finite numeric answer")
            prompt["expected"] = expected
        prompts.append(prompt)
    if not prompts or len({p["id"] for p in prompts}) != len(prompts):
        raise ValueError("expected questions with distinct IDs")
    return prompts


def request(base, items, limit, ar):
    names = [uuid4().hex for _ in items]
    payload = dict(rid=names, input_ids=[item["ids"] for item in items],
                   sampling_params=dict(temperature=0, max_new_tokens=limit, ignore_eos=False))
    start = perf_counter()
    replies = post(base + "/generate", payload, timeout=600)
    elapsed = perf_counter() - start
    if not isinstance(replies, list) or len(replies) != len(items):
        raise ValueError("expected one response per prompt")
    rows = []
    for item, name, reply in zip(items, names, replies, strict=True):
        meta = reply["meta_info"]
        ids, finish = generation_result(reply, limit)
        count = meta["completion_tokens"]
        # Some endpoints count a final stop token but omit it from the
        # returned IDs. Keep timings and comparisons tied to visible IDs.
        omitted_stop = finish == "stop" and count == len(ids) + 1
        verify = meta.get("spec_verify_ct", 0)
        if verify is None:
            verify = 0
        # An immediate stop can finish at prefill without a speculative step.
        valid_count = (type(verify) is int and verify >= 0
                       and (verify == 0 if ar else verify > 0 or count == 1))
        if (meta["id"] != name or meta["prompt_tokens"] != len(item["ids"]) or meta["cached_tokens"] != 0
                or type(count) is not int or count > limit or (count != len(ids) and not omitted_stop)
                or not valid_count):
            raise ValueError("unexpected request ID, cache, token count or speculative verification count")
        row = dict(id=item["id"], task=item["task"], tokens=len(ids), finish=finish, verify=verify,
                   sha256=digest(ids))
        if omitted_stop:
            row["omitted_stop"] = True
        if "expected" in item:
            row["correct"], row["strict"] = score(reply["text"], item["expected"])
        rows.append(row)
    return rows, elapsed


def measure(base, prompts, info, reverse=False, *, cap=CAP):
    slots = info["max_running_requests"]
    algorithm = info["speculative_algorithm"]
    if (slots not in (4, 8) or info.get("random_seed") != 42 or not info.get("disable_radix_cache")
            or algorithm not in (None, "DFLASH", "FC1_DFLASH_TREE")):
        raise ValueError("expected a Thor launch with four or eight slots, seed 42 and the radix cache disabled")
    # SGLang can report only speculative_num_draft_tokens for the native
    # replay chain. The Qwen4 day-0 server resolves both width fields.
    if algorithm == "DFLASH" and not is_tendem_chain(info):
        width = info.get("speculative_dflash_block_size")
        if (type(width) is not int or width < 2 or width != info.get("speculative_num_draft_tokens")
                or not info.get("speculative_draft_attention_backend")
                or type(info.get("enable_deterministic_inference")) is not bool):
            raise ValueError("expected resolved DFlash2 width, draft attention and deterministic mode")
    elif algorithm == "FC1_DFLASH_TREE":
        # The resolved server reports verification nodes, not draft positions.
        nodes = info.get("speculative_num_draft_tokens")
        if (type(nodes) is not int or nodes not in (16, 32, 64)
                or type(info.get("enable_deterministic_inference")) is not bool):
            raise ValueError("expected resolved tree node count and deterministic mode")
    if type(cap) is not int or cap < 2:
        raise ValueError("use a cap of at least two tokens to exercise verification")
    if not prompts or len(prompts) % slots or max(len(p["ids"]) for p in prompts) + cap > info["context_length"]:
        raise ValueError("questions must fit the context and form complete groups for this server")
    scored = "expected" in prompts[0]
    if any(("expected" in p) != scored for p in prompts):
        raise ValueError("use separate runs for numerical and unscored questions")
    ar = algorithm is None
    record = dict(prompt_sha256=digest([p["ids"] for p in prompts]), seed=42, cap=cap, slots=slots, scored=scored,
                  server=server_settings(info), ar=ar, results=[])
    if scored:
        # The rendered prompts omit the expected answers. Keep the two
        # fingerprints separate so earlier prompt digests remain comparable.
        record["answer_key_sha256"] = answer_key_digest(prompts)
    print(json.dumps(record["server"], sort_keys=True))
    for fixed in ((False, True) if reverse else (True, False)):
        def run(items, limit):
            if fixed:
                return [request(base, items[i:i + slots], limit, ar) for i in range(0, len(items), slots)]
            with ThreadPoolExecutor(max_workers=slots) as pool:
                return list(pool.map(lambda item: request(base, [item], limit, ar), items))

        run(prompts[:slots], min(cap, 64))
        idle(base)
        start = perf_counter()
        tests = run(prompts, cap)
        seconds = perf_counter() - start
        idle(base)
        rows = [row for group, _ in tests for row in group]
        mode = "fixed" if fixed else "refill"
        record["results"].append(dict(mode=mode, seconds=seconds, rpc_s=[t for _, t in tests], rows=rows))
        metric = (f"{sum(r['strict'] for r in rows)}/{len(rows)} strict" if scored
                  else f"{sum(r['finish'] == 'length' for r in rows)}/{len(rows)} capped")
        print(f"{mode} {seconds:.3f} s, {60 * len(rows) / seconds:.2f} requests/min, "
              f"{sum(r['tokens'] for r in rows) / seconds:.2f} output tok/s, {metric}")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("items", type=Path, help="local array of id, task, question and expected values")
    parser.add_argument("target", type=Path, help="local target tokenizer directory")
    parser.add_argument("out", type=Path, help="new file for timings, scores and token hashes")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--reverse", action="store_true", help="run continuous refill first")
    parser.add_argument("--unscored", action="store_true",
                        help="use every id and question as supplied, without numerical instructions or grading")
    parser.add_argument("--max-tokens", type=int, default=CAP, help="per-answer output limit (default 1536)")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="allow tokenizer code from the local checkpoint (needed on Qwen4 day-0)")
    args = parser.parse_args(argv)
    if args.out.exists() or not args.out.parent.is_dir() or not args.target.is_dir():
        parser.error("use a local tokenizer directory and a new output file")
    from transformers import AutoTokenizer

    base = args.base_url.rstrip("/")
    with urlopen(base + "/server_info", timeout=30) as response:
        info = json.load(response)
    tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True,
                                             trust_remote_code=args.trust_remote_code)
    prompts = prepare(json.loads(args.items.read_bytes()), tokenizer, unscored=args.unscored)
    result = measure(base, prompts, info, args.reverse, cap=args.max_tokens)
    with args.out.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
