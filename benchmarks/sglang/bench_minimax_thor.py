"""Small fixed-workload clients for the Thor MiniMax serving comparison."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import time
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

PROMPTS = [
    "Explain why a database index speeds up lookup but can make updates slower. Give one concrete example.",
    "Write a clear Python function that returns the first non-repeated character in a string, then explain its complexity.",
    "Compare a breadth-first search and a depth-first search on a graph with cycles. Explain when to use each.",
    "A workshop makes 18 widgets per hour. After a 25 percent speed improvement, how many widgets will it produce in four hours? Show your work.",
    "Describe three reliable ways to make automated tests less flaky without removing coverage.",
    "A small company stores 60 GB of files and adds 8 GB each week. With 100 GB available, when does it run out? Explain what changes if data is compressed.",
    "Explain the differences between RAM, disk storage, and cache to a new computer science student.",
    "Write a short, professional note explaining that a scheduled software release needs another day for validation.",
    "Summarize what happens when a web browser opens an HTTPS URL.",
    "Explain what happens when a program attempts to divide a positive integer by zero.",
]
# Four measured prompts include the same medium-size fixture to exercise prefill
# as well as decode. Four stay short. The final two prompts are warmup only.
_CONTEXT = "Consider these fictional weekly service records.\n" + "\n".join(
    f"Week {i}: {20 + i * 3} incidents. The team fixed {18 + i * 2} of them, "
    f"closed {5 + i} maintenance tickets and spent {16 + i * 2} hours on validation."
    for i in range(1, 14)
)
for i in (4, 5, 6, 7, 9):
    PROMPTS[i] = f"{_CONTEXT}\n\nNow answer this request: {PROMPTS[i]}"

VIDEO_PROMPTS = [
    "One steady wide camera shot of a sunlit harbor. A small sailboat drifts left to right. Gentle waves and quiet distant gulls.",
    "One steady wide camera shot of a wooden windmill on a hill. Its blades turn slowly. A soft breeze moves the grass."
]

# Independent, objectively scored questions. Leave EOS and the model's normal
# chat template enabled so this checks answers, not truncated decode prefixes.
QUALITY_CASES = [
    ("A box has 40 parts. Four packages of six are removed. How many parts remain?", ("16", "24", "34", "36"), "A"),
    ("What does Python's len(set([3, 1, 3, 2, 1])) return?", ("2", "3", "4", "5"), "B"),
    ("In a graph with unit-cost edges, which search finds a shortest path without a heuristic?",
     ("Depth-first search", "Random walk", "Breadth-first search", "Greedy best-first search"), "C"),
    ("The alert started at 09:03, the retry at 09:07, and the incident ended at 09:21. Which event was last?",
     ("The alert", "The retry", "The start of the incident", "The end of the incident"), "D"),
    ("A table has prices 4, 9 and 12. What is the sum after dropping the smallest price?",
     ("21", "16", "25", "13"), "A"),
    ("In Python, what is the result of 'abcde'[1:4]?", ("abc", "bcd", "bcde", "cde"), "B"),
    ("Only Ada and Lin were on shift. Ada filed the report before Lin took over. Who filed it?",
     ("Lin", "Both", "Ada", "Neither"), "C"),
    ("A rate grows from 20 to 25 units per hour. What is the percent increase?",
     ("5%", "20%", "80%", "25%"), "D"),
]

OPEN_QUALITY_CASES = [
    ("explanation", "Explain why an index can speed up a database lookup yet slow down inserts. "
     "Give an example involving a specific column and keep it accessible to a beginner."),
    ("trace", "A service tries an operation at time 0. A failed attempt takes 2 seconds. "
     "It then waits 3 seconds after the first failure and 6 seconds after the second failure. "
     "The third attempt succeeds in 1 second. Give the start and end times of all three attempts."),
    ("grounding", "Use only this note: The Sunday backup finished at 03:42. Monday's restore drill "
     "recovered the orders table but did not test attachments. The team will test attachments next Friday. "
     "Write a three-sentence status update that does not assume what happened to the untested data."),
    ("instructions", "Draft a short message moving a Wednesday 14:00 review to Thursday 10:30. "
     "Keep the same meeting link, ask people to flag conflicts, and don't invent a reason for the change."),
    ("tradeoff", "A small team wants to cache a profile page that can show a newly changed email address. "
     "Compare a fixed expiration time with invalidation on write. Explain one failure mode for each."),
    ("traditional-chinese", "請用繁體中文解釋為什麼兩個人同時修改同一筆庫存可能遺失其中一次修改。"
     "請用一個有數字的小例子，並解釋其中一種預防方法。"),
]

OPEN_SAMPLING = {
    "greedy": {"temperature": 0, "top_p": 1},
    "minimax-m27": {"temperature": 1.0, "top_p": 0.95, "top_k": 40},
}


def request(url, payload=None, timeout=120):
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    data = json.dumps(payload).encode() if payload is not None else None
    return build_opener(ProxyHandler({})).open(Request(url, data=data, headers=headers), timeout=timeout)


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


SPEC_COUNTS = ("spec_verify_ct", "spec_num_proposed_drafts", "spec_num_correct_drafts")


def text_request(base, model, tokens, index, prompt, capture_output=False, capture_spec=False):
    payload = {
        "model": model, "prompt": prompt, "seed": 42, "max_tokens": tokens,
        "temperature": 0, "top_p": 1.0, "repetition_penalty": 1.0,
        "ignore_eos": True, "stream": True,
        "stream_options": {"include_usage": True},
    }
    if capture_spec:
        payload["return_spec_tokens_details"] = True
    start = time.monotonic()
    first = usage = finish = spec = None
    parts = []
    with request(base + "/v1/completions", payload, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            value = line[5:].strip()
            if value == b"[DONE]":
                break
            chunk = json.loads(value)
            if chunk.get("error"):
                raise RuntimeError(chunk["error"])
            if chunk.get("usage"):
                usage = chunk["usage"]
            if capture_spec:
                details = (chunk.get("sglext") or {}).get("spec_tokens_details")
                if details is not None:
                    if not isinstance(details, dict) or any(type(details.get(k)) is not int for k in SPEC_COUNTS):
                        raise RuntimeError(f"Prompt {index} got invalid speculative counters")
                    spec = {key: details[key] for key in SPEC_COUNTS}
            for choice in chunk.get("choices", []):
                if choice.get("text"):
                    if first is None:
                        first = time.monotonic() - start
                    parts.append(choice["text"])
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
    if not usage or usage["completion_tokens"] != tokens or finish != "length" or first is None:
        raise RuntimeError(f"Prompt {index} expected {tokens} output tokens, got {usage}, {finish}")
    if capture_spec and (spec is None or spec["spec_verify_ct"] <= 0
                         or not 0 <= spec["spec_num_correct_drafts"] <= spec["spec_num_proposed_drafts"]):
        raise RuntimeError(f"Prompt {index} did not report valid speculative counters")
    output = "".join(parts)
    result = {"index": index, "ttft_s": first, "duration_s": time.monotonic() - start,
              "prompt_tokens": usage["prompt_tokens"], "completion_tokens": tokens,
              "output_sha256": hashlib.sha256(output.encode()).hexdigest()}
    if capture_output:
        result["output"] = output
    if capture_spec:
        result["spec"] = spec
    return result


def text_pass(args, prompts, indices, clients):
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=clients) as workers:
        rows = list(workers.map(
            lambda i: text_request(args.url, args.model, args.output_tokens, i, prompts[i],
                                   args.capture_output, args.capture_spec),
            indices,
        ))
    wall = time.monotonic() - started
    return {"c": clients, "wall_s": wall, "requests": rows, "output_tok_s": len(rows) * args.output_tokens / wall,
            "ttft_p50_s": statistics.median(row["ttft_s"] for row in rows)}


def run_text(args):
    prompts = json.loads(args.token_ids.read_text())
    if len(prompts) != len(PROMPTS) or any(not row or any(type(t) is not int for t in row) for row in prompts):
        raise ValueError("need token IDs for all frozen prompts")
    args.out.mkdir(parents=True)
    for clients in args.clients:
        indices = [8 + i % 2 for i in range(max(2, clients))]
        text_pass(args, prompts, indices, clients)
    passes = []
    for clients in (*args.clients, *reversed(args.clients)):
        row = text_pass(args, prompts, range(8), clients)
        passes.append(row)
        write(args.out / "passes.json", passes)
        print(f"C{clients}: {row['output_tok_s']:.2f} tok/s, TTFT p50 {row['ttft_p50_s']:.3f} s",
              flush=True)
    summary = {
        str(c): {
            "pooled_output_tok_s": sum(r["completion_tokens"] for p in passes if p["c"] == c for r in p["requests"])
                                   / sum(p["wall_s"] for p in passes if p["c"] == c),
            "ttft_p50_s": statistics.median(r["ttft_s"] for p in passes if p["c"] == c for r in p["requests"]),
        } for c in args.clients
    }
    if getattr(args, "capture_spec", False):
        for clients in args.clients:
            rows = [r for p in passes if p["c"] == clients for r in p["requests"]]
            counts = {key: sum(row["spec"][key] for row in rows) for key in SPEC_COUNTS}
            verifications, proposals, accepted = (counts[key] for key in SPEC_COUNTS)
            summary[str(clients)]["spec"] = {
                **counts,
                "accept_rate": accepted / proposals if proposals else None,
                "output_tokens_per_verify": sum(row["completion_tokens"] for row in rows) / verifications,
            }
    write(args.out / "summary.json", summary)


def read_json(url, payload=None, timeout=120):
    with request(url, payload, timeout=timeout) as response:
        return json.load(response)


def visible_answer(content):
    # Some servers split reasoning out of message.content, while others
    # return the thought block inline. Never grade the thought block.
    _, end, visible = content.rpartition("</think>")
    return "" if not end and visible.lstrip().startswith("<think>") else visible.strip()


def final_choice(content):
    match = re.fullmatch(r"([A-D])(?:[.)])?", visible_answer(content), flags=re.IGNORECASE)
    return match[1].upper() if match else None


def chat_reply(url, model, prompt, max_tokens, *, sampling="greedy", seed=42):
    response = read_json(url + "/v1/chat/completions", {
        "model": model, "seed": seed, **OPEN_SAMPLING[sampling],
        "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}],
    }, timeout=360 if max_tokens > 256 else 120)
    choice = response["choices"][0]
    return (
        (choice["message"].get("content") or "").strip(),
        choice.get("finish_reason"),
        (response.get("usage") or {}).get("completion_tokens"),
    )


def chat_answer(url, model, prompt, max_tokens, *, sampling="greedy"):
    return chat_reply(url, model, prompt, max_tokens, sampling=sampling)[:2]


def quality_request(url, model, row):
    index, (question, options, correct) = row
    prompt = question + "\n" + "\n".join(f"{letter}. {answer}" for letter, answer in zip("ABCD", options))
    content, finish = chat_answer(url, model, prompt + "\nReply with only the correct option letter.", 256)
    answer = final_choice(content)
    complete = finish == "stop"
    return {"index": index, "answer": answer, "expected": correct, "content": content,
            "complete": complete, "correct": complete and answer == correct}


def run_quality(args):
    args.out.mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=args.clients) as workers:
        rows = list(workers.map(lambda row: quality_request(args.url, args.model, row), enumerate(QUALITY_CASES)))
    result = {"clients": args.clients, "correct": sum(row["correct"] for row in rows),
              "complete": sum(row["complete"] for row in rows), "total": len(rows), "rows": rows}
    write(args.out / "quality.json", result)
    print(f"C{args.clients}: {result['correct']}/{result['total']} correct, {result['complete']} complete")


def run_open_quality(args):
    args.out.mkdir(parents=True)
    cases = [(case_id, prompt) for case_id, prompt in OPEN_QUALITY_CASES if case_id in args.cases]
    jobs = [(case_id, prompt, seed) for seed in args.seeds for case_id, prompt in cases]

    def collect(job):
        case_id, prompt, seed = job
        row = {"id": case_id, "prompt": prompt, "seed": seed}
        try:
            content, finish, completion_tokens = chat_reply(
                args.url, args.model, prompt, args.max_tokens, sampling=args.sampling, seed=seed,
            )
        except (HTTPError, URLError, TimeoutError) as error:
            # Retain every other answer if one request cannot finish.
            failure = {"type": type(error).__name__}
            if isinstance(error, HTTPError):
                failure["status"] = error.code
                error.close()
            return {**row, "answer": "", "finish_reason": "error", "complete": False,
                    "completion_tokens": None, "request_error": failure}
        # The MiniMax template may emit <think> in the prompt, leaving no
        # opening marker in the returned text. Don't give a truncated response
        # to judges as a final answer, even if its prefix is nonempty.
        answer = visible_answer(content) if finish == "stop" else ""
        return {**row, "answer": answer, "finish_reason": finish,
                "complete": finish == "stop" and bool(answer), "completion_tokens": completion_tokens}

    with ThreadPoolExecutor(max_workers=args.clients) as workers:
        rows = list(workers.map(collect, jobs))
    complete = sum(row["complete"] for row in rows)
    failures = sum("request_error" in row for row in rows)
    seeds = {"seed": args.seeds[0]} if len(args.seeds) == 1 else {"seeds": list(args.seeds)}
    write(args.out / "open-quality.json", {
        "clients": args.clients, "max_tokens": args.max_tokens,
        "sampling": {**seeds, **OPEN_SAMPLING[args.sampling]}, "complete": complete,
        "request_errors": failures, "rows": rows,
    })
    print(f"C{args.clients}: {complete}/{len(rows)} open answers complete, {failures} request errors")


def run_video(args):
    args.out.mkdir(parents=True)
    sizes = {
        "short_edge": args.short_edge, "aspect_ratio": "16:9", "duration_seconds": 4.0,
    }
    rows = []
    indices = [0, 1] if not args.smoke else [0]
    for index in indices:
        body = {"model": args.model, "prompt": VIDEO_PROMPTS[index], "task": "t2va", "target": sizes,
                "num_outputs_per_prompt": 1, "num_inference_steps": args.steps,
                "flow_shift": 12.0, "audio_flow_shift": 3.0, "seed": 42 + index}
        started = time.monotonic()
        job = read_json(args.url + "/v1/videos", body)
        uid = job["id"]
        deadline = started + 3600
        while time.monotonic() < deadline:
            job = read_json(f"{args.url}/v1/videos/{uid}")
            if job["status"] == "completed":
                break
            if job["status"] in ("failed", "cancelled"):
                raise RuntimeError(job)
            time.sleep(2)
        else:
            raise TimeoutError("video generation did not finish in an hour")
        elapsed = time.monotonic() - started
        with request(f"{args.url}/v1/videos/{uid}/content") as response:
            blob = response.read()
        output = args.out / f"clip{index}.mp4"
        output.write_bytes(blob)
        probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams",
                                                    "-show_format", "-of", "json", str(output)], text=True))
        streams = {stream["codec_type"]: stream for stream in probe["streams"]}
        duration = float(probe["format"]["duration"])
        video = streams.get("video", {})
        audio = streams.get("audio", {})
        if (not video or not audio or abs(duration - 4) > 0.35
                or min(video["width"], video["height"]) < args.short_edge * 0.85):
            raise ValueError("the completed job did not contain the requested video and audio")
        row = {"body": body, "elapsed_s": elapsed, "video_duration_s": duration,
               "width": video["width"], "height": video["height"], "audio_channels": audio["channels"],
               "video_sha256": hashlib.sha256(blob).hexdigest()}
        rows.append(row)
        write(args.out / "clips.json", rows)
        print(f"Clip {index}: {elapsed:.2f} s for {duration:.2f} s of output", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    encode = sub.add_parser("encode")
    encode.add_argument("model_dir")
    encode.add_argument("out", type=Path)
    for name in ("text", "video", "quality", "quality-open"):
        subp = sub.add_parser(name)
        subp.add_argument("--model", required=True)
        subp.add_argument("--url", required=True)
        subp.add_argument("--out", type=Path, required=True)
        if name == "text":
            subp.add_argument("--token-ids", type=Path, required=True)
            subp.add_argument("--output-tokens", type=int, default=64)
            subp.add_argument("--clients", type=int, nargs="+", choices=(1, 2, 4), default=(1, 4),
                              help="Load levels, swept forwards and then backwards after warm-up.")
            subp.add_argument("--capture-output", action="store_true",
                              help="Keep generated text from the fixed synthetic prompts in the local receipt.")
            subp.add_argument("--capture-spec", action="store_true",
                              help="Require SGLang speculative counters in the completion stream.")
            subp.add_argument("--quality-after", action="store_true",
                              help="Score complete answers after timed requests, writing two sibling receipts.")
        elif name == "video":
            subp.add_argument("--steps", type=int, default=12)
            subp.add_argument("--short-edge", type=int, default=480)
            subp.add_argument("--smoke", action="store_true")
        else:
            subp.add_argument("--clients", type=int, choices=(1, 2, 4), default=4)
            if name == "quality-open":
                subp.add_argument("--max-tokens", type=int, default=2048)
                subp.add_argument("--sampling", choices=tuple(OPEN_SAMPLING), default="greedy")
                case_ids = tuple(case_id for case_id, _ in OPEN_QUALITY_CASES)
                subp.add_argument("--cases", nargs="+", choices=case_ids, default=case_ids,
                                  help="Only run these prompt IDs. Defaults to every open prompt.")
                subp.add_argument("--seeds", type=int, nargs="+", default=(42,),
                                  help="Repeat the selected prompts for every listed request seed.")
    args = parser.parse_args()
    if args.mode == "encode":
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True, local_files_only=True)
        write(args.out, [tokenizer.encode(prompt, add_special_tokens=True) for prompt in PROMPTS])
    elif args.mode == "text":
        if len(set(args.clients)) != len(args.clients):
            parser.error("--clients must list distinct load levels")
        run_text(args)
        if args.quality_after:
            for clients in args.clients:
                run_quality(SimpleNamespace(
                    url=args.url, model=args.model, clients=clients,
                    out=args.out.with_name(f"{args.out.name}-quality{clients}"),
                ))
    elif args.mode == "video":
        run_video(args)
    elif args.mode == "quality-open":
        if args.max_tokens < 1:
            parser.error("--max-tokens must be positive")
        if len(set(args.cases)) != len(args.cases):
            parser.error("--cases must list distinct prompt IDs")
        if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**63 for seed in args.seeds):
            parser.error("--seeds must list distinct nonnegative signed 64-bit integers")
        run_open_quality(args)
    else:
        run_quality(args)


if __name__ == "__main__":
    main()
