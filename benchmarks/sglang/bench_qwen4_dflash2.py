"""Benchmark Qwen4 with fixed token IDs on an OpenAI-compatible completions endpoint."""

import argparse
import json
from pathlib import Path

from bench_tendem import measure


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path, help="JSON array of at least 32 token-ID prompts")
    parser.add_argument("out", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:30000/v1/completions")
    parser.add_argument("--model", default="qwen")
    parser.add_argument("--tokenizer", help="build the prompt file from this checkpoint if it is missing")
    args = parser.parse_args()
    if args.tokenizer and not args.prompts.exists():
        args.prompts.write_text(json.dumps(generate_prompts(args.tokenizer)) + "\n")
    prompts = json.loads(args.prompts.read_text())
    if len(prompts) < 32:
        parser.error("expected at least 32 prompts (8 warmup and 24 measured)")

    passes = []
    for clients in (1, 8, 8, 1, 1, 8):
        measure(prompts, range(8), clients, args.url, args.model, send_seed=False)
        result = measure(prompts, range(8, 32), clients, args.url, args.model, send_seed=False)
        passes.append(result)
        args.out.write_text(json.dumps(passes) + "\n")
        print(f"C{clients}: {result['tok_s']:.2f} output tok/s", flush=True)


if __name__ == "__main__":
    main()
