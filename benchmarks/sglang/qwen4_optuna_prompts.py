"""Generate two distinct, deterministic sample workloads for the Qwen4 pilot."""

import argparse
import json
from pathlib import Path

LENGTHS = ((32, 56, 96, 128, 160, 208, 256, 512),
           (32, 64, 112, 128, 176, 224, 240, 640))
TOPICS = (
    ("a library checkout", "a bicycle repair", "a bus transfer", "an event schedule",
     "a garden supply order", "a museum admission", "a community survey", "a bakery pickup"),
    ("a theatre rehearsal", "a ferry timetable", "a school fundraiser", "a camping checklist",
     "a parking permit", "a meal delivery", "a neighborhood cleanup", "a sports registration"),
)
TASKS = ("Write clear pseudocode for this process and describe edge cases.",
         "Work through the arithmetic and explain the approach in plain language.",
         "Explain the trade-offs and give a concrete example for a first-time reader.",
         "Suggest a simple implementation and describe how to test it.")


def make_workloads(encode):
    result = []
    for lengths, topics in zip(LENGTHS, TOPICS):
        prompts = []
        for block, task in enumerate(TASKS):
            for i, (total, topic) in enumerate(zip(lengths, topics)):
                title = encode(f"Consider {topic}. This is example {block+1}. ")
                request = encode("\n" + task)
                spare = total - len(title) - len(request)
                if spare < 0:
                    raise ValueError("tokenizer cannot fit the generated title and task into the planned length")
                details = " ".join(
                    f"Record {j+1} has {(j*11+i*3)%29+1} items. "
                    f"The expected delay is {(j*7+block*3)%19+1} minutes. "
                    "If an item is unavailable, record the reason and retain its place in the queue."
                    for j in range(40)
                )
                middle = encode(details)
                if len(middle) < spare:
                    raise ValueError("generated details do not reach the planned length")
                prompts.append(title + middle[:spare] + request)
        result.append(prompts)
    if len({tuple(p) for workload in result for p in workload}) != 64:
        raise ValueError("the target tokenizer did not produce 64 distinct prompt sequences")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="local pinned target tokenizer")
    parser.add_argument("out", type=Path, help="new directory for screen.json and holdout.json")
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.target, trust_remote_code=True, local_files_only=True)
    screen, holdout = make_workloads(lambda s: tokenizer.encode(s, add_special_tokens=False))
    args.out.mkdir(parents=True)
    for name, prompts in (("screen", screen), ("holdout", holdout)):
        (args.out / f"{name}.json").write_text(json.dumps(prompts) + "\n")


if __name__ == "__main__":
    main()
