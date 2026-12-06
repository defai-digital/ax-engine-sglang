"""Compare two Qwen4 prompts alone and in controlled one-token prefill groups."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import Request, urlopen


GROUPS = (
    (9,), (11,),
    (8, 9, 10, 11), (16, 9, 18, 19), (24, 9, 26, 27),
    (16, 17, 18, 11), (24, 25, 26, 11),
    (11, 12, 13, 14), (9, 12, 13, 14),
    (9,), (11,),
)
EXPECTED_WORKLOAD = "94078eb49520a2bb7b66d2fdbeed81c6a64ff071bf4ac018e1ebc58253b635e3"


def probe(prompts, send, repeats):
    digest = sha256(json.dumps(prompts).encode()).hexdigest()
    if digest != EXPECTED_WORKLOAD:
        raise ValueError("use the pinned Qwen4 Optuna screen workload")
    batches = []
    for repeat in range(repeats):
        for group in GROUPS:
            rids = [f"ax-first-{repeat}-{len(batches)}-{index}" for index in group]
            rows = send({
                "rid": rids,
                "input_ids": [prompts[index] for index in group],
                "sampling_params": {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True},
                "return_logprob": True,
                "top_logprobs_num": 5,
            })
            if len(rows) != len(group):
                raise ValueError(f"invalid group count for {group}")
            detail = []
            for index, row, rid in zip(group, rows, rids, strict=True):
                meta = row["meta_info"]
                ids, logprobs = row["output_ids"], meta["output_top_logprobs"]
                if (meta["id"] != rid or meta["completion_tokens"] != 1
                        or len(ids) != 1 or len(logprobs) != 1 or len(logprobs[0]) != 5):
                    raise ValueError(f"invalid first-token receipt for {rid}")
                detail.append({"index": index, "length": len(prompts[index]),
                               "id": ids[0], "top": logprobs[0]})
            batches.append({"repeat": repeat, "submitted_group_size": len(group), "results": detail})
    return {"prompt_sha256": digest, "batches": batches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("--port", type=int, default=32987)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.repeats < 1:
        parser.error("use a valid loopback port and a positive repeat count")

    def send(data):
        req = Request(f"http://127.0.0.1:{args.port}/generate", data=json.dumps(data).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=90) as response:
            return json.load(response)

    result = probe(json.loads(args.prompts.read_text()), send, args.repeats)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
