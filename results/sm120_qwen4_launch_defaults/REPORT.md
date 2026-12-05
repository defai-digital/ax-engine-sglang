# Qwen4-35B-A3B NVFP4 with DFlash2 on two SM120 GPUs

The comparison uses the RadixArk NVFP4 target at
`7d83fac3c8f038eebf69d6373e332853fb5001a7` and its DFlash2 checkpoint at
`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`. The target's eleven weight
shards and the draft shard passed SHA-256 verification on both pods.
Both runtimes use SGLang `cd1dc284`, PyTorch 2.14.1, FlashInfer 0.7.4
and driver 595.112.07. Each pod served one model at a time.

| GPU | VRAM (MiB) | Server slots | Context cap | Static memory fraction | KV token cap |
|---|---:|---:|---:|---:|---|
| GeForce RTX 5090 | 32,607 | 4 | 1,792 | 0.94 | 8,192 |
| RTX PRO 6000 Blackwell Server Edition | 97,887 | 8 | 2,048 | 0.75 | SGLang automatic |

Each GPU uses the slot count and memory configuration from its earlier
serving benchmark. Compare engines within each GPU row. The run measures
short, greedy completions with single-GPU tensor parallelism and BF16
target and draft KV. The stock DFlash2 control has AX plugins disabled and
explicitly matches the AX width, prefill buckets and admission setting.
The AX default-only run leaves the short-context switch unset. The AX
opt-in run sets `AX_QSA_SHORT_CONTEXT=1`. The 5090 profile fits the
physical request table guard. The PRO 6000's 2,048-token cap plus draft
lookahead and allocation padding exceeds it, so that opt-in run uses native QSA.

Each fresh server receives the same frozen input IDs through the loopback
streaming completions endpoint. At each concurrency, the client sends
eight warmups, then 24 measured requests with seed 42 and EOS ignored.
All measured requests must finish at exactly 128 output IDs. Each pass
rate divides 3,072 output tokens by wall time, including prefill and
streaming. TTFT is client time to the first token chunk. The nearest-rank
p95 is the second slowest of 24 requests. The first launch runs
concurrency in ascending order and the restart in descending order.
Model loading, graph capture and warmup precede timing.

## End-to-end serving

The two values in a cell follow launch order. They are independent server
passes. The stock and AX streaming endpoints used the same request shape
and sampling settings on each GPU. The target-only AR run provides a
greedy reference and uses the same bounded prefill graph buckets.

| GPU | Clients | Engine | Output tok/s | p95 TTFT (ms) | Mean request (ms) |
|---|---:|---|---:|---:|---:|
| RTX 5090 | 1 | Stock DFlash2 | 253.5 / 260.0 | 49.9 / 46.6 | 504.9 / 492.3 |
| RTX 5090 | 1 | AX defaults | 257.2 / 253.8 | 46.8 / 61.2 | 497.5 / 504.3 |
| RTX 5090 | 1 | AX short QSA requested | 268.8 / 240.2 | 40.1 / 65.8 | 476.1 / 532.7 |
| RTX 5090 | 1 | Stock AR | 185.3 / 184.7 | 42.1 / 43.2 | 690.7 / 692.8 |
| RTX 5090 | 2 | Stock DFlash2 | 425.6 / 423.3 | 73.5 / 84.8 | 595.2 / 594.8 |
| RTX 5090 | 2 | AX defaults | 431.7 / 427.2 | 55.1 / 80.4 | 589.7 / 583.8 |
| RTX 5090 | 2 | AX short QSA requested | 437.6 / 388.9 | 61.3 / 83.9 | 570.0 / 642.4 |
| RTX 5090 | 2 | Stock AR | 313.2 / 311.4 | 78.9 / 79.8 | 817.3 / 822.0 |
| RTX 5090 | 4 | Stock DFlash2 | 633.4 / 671.1 | 79.7 / 89.4 | 767.6 / 743.5 |
| RTX 5090 | 4 | AX defaults | 678.3 / 655.4 | 86.7 / 85.1 | 740.1 / 759.6 |
| RTX 5090 | 4 | AX short QSA requested | 716.4 / 634.4 | 66.8 / 92.3 | 693.3 / 771.5 |
| RTX 5090 | 4 | Stock AR | 583.6 / 582.9 | 78.1 / 83.0 | 877.1 / 878.1 |
| RTX PRO 6000 | 1 | Stock DFlash2 | 211.3 / 232.2 | 63.2 / 47.9 | 605.6 / 551.2 |
| RTX PRO 6000 | 1 | AX defaults | 216.4 / 233.7 | 60.9 / 46.5 | 591.4 / 547.6 |
| RTX PRO 6000 | 1 | AX short QSA requested | 224.0 / 230.5 | 61.0 / 46.2 | 571.2 / 555.2 |
| RTX PRO 6000 | 1 | Stock AR | 162.7 / 164.6 | 58.2 / 63.1 | 786.4 / 777.5 |
| RTX PRO 6000 | 2 | Stock DFlash2 | 386.0 / 344.2 | 75.5 / 105.4 | 649.8 / 727.0 |
| RTX PRO 6000 | 2 | AX defaults | 375.4 / 382.0 | 101.2 / 85.7 | 673.8 / 665.4 |
| RTX PRO 6000 | 2 | AX short QSA requested | 373.3 / 379.1 | 75.0 / 94.5 | 666.7 / 663.9 |
| RTX PRO 6000 | 2 | Stock AR | 278.4 / 276.2 | 76.5 / 79.2 | 919.4 / 926.5 |
| RTX PRO 6000 | 4 | Stock DFlash2 | 594.4 / 585.0 | 81.5 / 92.1 | 819.2 / 848.4 |
| RTX PRO 6000 | 4 | AX defaults | 621.8 / 543.7 | 86.8 / 121.9 | 790.2 / 909.8 |
| RTX PRO 6000 | 4 | AX short QSA requested | 523.8 / 554.6 | 135.1 / 114.4 | 949.1 / 898.8 |
| RTX PRO 6000 | 4 | Stock AR | 524.2 / 513.8 | 78.3 / 83.0 | 976.4 / 996.0 |
| RTX PRO 6000 | 8 | Stock DFlash2 | 906.5 / 892.3 | 98.5 / 95.8 | 1,066.7 / 1,089.5 |
| RTX PRO 6000 | 8 | AX defaults | 936.0 / 834.4 | 112.8 / 124.5 | 1,065.1 / 1,188.5 |
| RTX PRO 6000 | 8 | AX short QSA requested | 936.8 / 847.3 | 114.5 / 159.9 | 1,058.8 / 1,152.5 |
| RTX PRO 6000 | 8 | Stock AR | 870.8 / 864.7 | 90.0 / 85.5 | 1,174.4 / 1,182.7 |

At C4 the 5090's AX defaults moved from 7.1% above stock to 2.3% below it
after restart. Its C2 rates were 1.4% and 0.9% above stock. On the PRO 6000,
the AX default C4 comparison was +4.6% and −7.1%. The PRO C4 run that
requested short QSA used native scoring and had longer p95 TTFT than
stock (135.1 / 114.4 ms against 81.5 / 92.1 ms). A two-launch
sample gives limited evidence about the size of a typical difference.
The different GPUs also used different slot and KV budgets.

Correction (second QA round, 2026-12-05): on the PRO 6000 the short-QSA
path never engaged. Its guard requires the physical request table to fit
`token_topk` (2,048), and this profile's `--context-length 2048` plus draft
lookahead and allocation padding exceeds that, so every forward took the
native path (`ax_engine_sglang/qsa_short_context.py`; the earlier PRO wins
used a 1,792-token cap). The PRO "AX short QSA requested" rows are therefore an A/A
comparison of the AX defaults, and the C4 throughput and TTFT differences
above measure launch noise, not the short-QSA path. The 5090's 1,792-token
context stayed inside the guard, so its short-QSA rows did exercise the
path; its two launches disagree on the sign of the effect. The launcher now
defaults `AX_QSA_SHORT_CONTEXT` to 0 and the path logs its first
forward-level verdict.

## Greedy output comparison

Each cell counts complete 128-token streams matching the same prompt.
The restart column compares two launches of the same engine; the AR column
compares each of the two DFlash2 launches against its corresponding stock
AR launch at the same concurrency. Temperature was zero in all cases.

| GPU | Engine | Matches across restarts | Matches against AR |
|---|---|---:|---:|
| RTX 5090 | Stock AR | 0/72 | — |
| RTX 5090 | Stock DFlash2 | 0/72 | 0/144 |
| RTX 5090 | AX defaults | 0/72 | 0/144 |
| RTX 5090 | AX short QSA requested | 0/72 | 0/144 |
| RTX PRO 6000 | Stock AR | 0/96 | — |
| RTX PRO 6000 | Stock DFlash2 | 0/96 | 0/192 |
| RTX PRO 6000 | AX defaults | 0/96 | 2/192 |
| RTX PRO 6000 | AX short QSA requested | 0/96 | 0/192 |

The fixed token count equalizes output length. Different token sequences can
still change the number of draft tokens accepted per round. Exact greedy
parity remains unverified, and none of the rates measure answer quality.

## What the Qwen4 launcher actually selected

The server's resolved configuration and graph capture logs exposed a mismatch
in `0db4f6a`. It selected width four and printed the four intended prefill
bucket sizes, but SGLang had already constructed the effective graph settings.
Commit `20e8c60` declares the defaults before SGLang builds that configuration.
The change also honors a user's prefill settings. The pinned runtime's
resolution pipeline retained an explicit cap of 64 and a disabled prefill
backend in separate checks.

| Revision | Verification width | RTX 5090 effective prefill buckets | RTX PRO 6000 effective prefill buckets |
|---|---:|---|---|
| AX 0.8.1, automatic | 8 | 4 to 4,096. Capture exhausted VRAM. | 4 to 8,192 |
| Original change, `0db4f6a` | 4 | 4 to 4,096 | 4 to 8,192 |
| Corrected change, `20e8c60` | 4 | 32, 64, 128, 256 | 32, 64, 128, 256 |

The old automatic launch on the 5090 failed during the 4,096-token capture.
The allocator requested 64 MiB with 55 MiB free. A separate 0.8.1 width-eight
control explicitly used the four smaller buckets and served the workload.
The eight-slot PRO 6000 launches use one-free-slot admission for all DFlash2
arms. The four-slot RTX 5090 launches leave admission to SGLang. All three
automatic variants use breakable prefill on this SGLang build.

## Width and bucket comparisons

All rows below request the AX short-context path. The PRO 6000 profile falls back to native QSA. The capped 0.8.1 run on the
5090 retains width eight and explicitly sets the same four graph buckets as
the corrected launch. The automatic 0.8.1 run on the PRO 6000 retains the
original, larger set of buckets. The intermediate commit selected width four
and retained the larger set on both GPUs.

| GPU | Clients | AX launch | Output tok/s (first / restart) | p95 TTFT, ms (first / restart) |
|---|---:|---|---:|---:|
| RTX 5090 | 1 | 0.8.1, width 8 with capped prefill | 248.1 / 248.7 | 74.1 / 67.7 |
| RTX 5090 | 1 | Original change, width 4 | 240.6 / 265.4 | 56.5 / 40.5 |
| RTX 5090 | 1 | Corrected change, width 4 | 268.8 / 240.2 | 40.1 / 65.8 |
| RTX 5090 | 2 | 0.8.1, width 8 with capped prefill | 378.0 / 384.9 | 92.5 / 104.9 |
| RTX 5090 | 2 | Original change, width 4 | 388.6 / 430.8 | 65.7 / 65.9 |
| RTX 5090 | 2 | Corrected change, width 4 | 437.6 / 388.9 | 61.3 / 83.9 |
| RTX 5090 | 4 | 0.8.1, width 8 with capped prefill | 575.1 / 582.0 | 92.1 / 104.0 |
| RTX 5090 | 4 | Original change, width 4 | 633.4 / 705.6 | 95.2 / 72.2 |
| RTX 5090 | 4 | Corrected change, width 4 | 716.4 / 634.4 | 66.8 / 92.3 |
| RTX PRO 6000 | 1 | 0.8.1, width 8 | 233.0 / 216.9 | 49.3 / 65.1 |
| RTX PRO 6000 | 1 | Original change, width 4 | 226.3 / 224.2 | 62.5 / 67.8 |
| RTX PRO 6000 | 1 | Corrected change, width 4 | 224.0 / 230.5 | 61.0 / 46.2 |
| RTX PRO 6000 | 2 | 0.8.1, width 8 | 349.2 / 356.0 | 78.3 / 75.8 |
| RTX PRO 6000 | 2 | Original change, width 4 | 350.0 / 384.9 | 112.5 / 79.8 |
| RTX PRO 6000 | 2 | Corrected change, width 4 | 373.3 / 379.1 | 75.0 / 94.5 |
| RTX PRO 6000 | 4 | 0.8.1, width 8 | 504.5 / 527.9 | 88.6 / 81.1 |
| RTX PRO 6000 | 4 | Original change, width 4 | 617.3 / 611.8 | 83.0 / 89.9 |
| RTX PRO 6000 | 4 | Corrected change, width 4 | 523.8 / 554.6 | 135.1 / 114.4 |
| RTX PRO 6000 | 8 | 0.8.1, width 8 | 732.9 / 724.4 | 140.3 / 118.1 |
| RTX PRO 6000 | 8 | Original change, width 4 | 929.5 / 905.5 | 100.5 / 95.7 |
| RTX PRO 6000 | 8 | Corrected change, width 4 | 936.8 / 847.3 | 114.5 / 159.9 |

The PRO 6000 automatic width-eight launch served 732.9 / 724.4 tok/s at C8.
Changing the width alone, with the larger graph set still active, raised that
to 929.5 / 905.5. The corrected four-bucket configuration served
936.8 / 847.3. On the RTX 5090, bounding the buckets made the width-eight
control fit, so it could be timed at the same width and bucket settings on
both launches. These outcomes support a configuration fix and a width effect
at higher concurrency. They do not establish a throughput improvement from
the bucket change alone.

## Qwen3.8-27B batched trees on the RTX 5090

This separate check used the [27B four-slot setup](../sm120_batched_trees/REPORT.md#rtx-5090).
SGLang 0.5.23, PyTorch 2.14.1 and FlashInfer 0.7.2 ran the NVFP4 target
and DFlash2 draft. The AX 0.8.1 baseline used 32-node batched trees. The
candidate logged `AX_BTREE_NODES_BY_BATCH=2:32,4:16`. Both used replay,
a 4,096-token context and an 8,192-token KV pool. Four fresh servers ran
baseline, candidate, candidate, baseline. Per workload and concurrency,
each server warmed eight prompts and then timed the same 24 greedy requests
through `/generate`, with EOS ignored and 128 output IDs. The first pair
ran C2 then C4 and the second pair reversed the order. An earlier cold
baseline timed out before readiness and contributed no requests.

| Clients | Workload | Baseline mean request ms | Candidate mean request ms | Request-time change (%) | Identical outputs |
|---:|---|---:|---:|---:|---:|
| 2 | code | 409.6 / 404.4 | 407.9 / 402.6 | -0.4 / -0.4 | 48/48 |
| 2 | math | 436.4 / 428.2 | 431.9 / 430.4 | -1.0 / 0.5 | 48/48 |
| 2 | chat | 785.1 / 782.7 | 780.7 / 779.6 | -0.6 / -0.4 | 48/48 |
| 4 | code | 490.8 / 520.3 | 473.3 / 492.4 | -3.6 / -5.4 | 27/48 |
| 4 | math | 529.0 / 535.1 | 528.5 / 521.2 | -0.1 / -2.6 | 4/48 |
| 4 | chat | 938.1 / 941.6 | 912.5 / 916.9 | -2.7 / -2.6 | 0/48 |

Negative percentages indicate shorter mean request time. Code, math and chat
use different prompts. On the PRO 6000, the previously quoted +37.1% compares
the 16-node code run with chain rounds. Against the 32-node batched-tree
code run on that GPU, mean request time fell from 528.2 to 461.6 ms (12.6%).
The 5090 table provides the direct comparison for the four-client default.
All 144 paired C2 outputs matched. At C4, 31 of 144 paired outputs
matched, so the change in request time includes the different continuations.

## Evidence

RunPod and local copies of the archives matched SHA-256. Each contains the
client receipts, launch settings, server logs, streaming IDs, frozen inputs,
client source and sampled GPU telemetry for its pod.

| Archive | SHA-256 |
|---|---|
| RTX 5090 | `81db7c486675ebfb4254b297e4b9d7b0628ee655ca3921964721335f1f6e6367` |
| RTX PRO 6000 | `5f76ec0c91767428569660323020ac41a59fba8f0c3dbf9efe45a48f5c1b0e46` |

Grok, Muse, agy, Claude Code, MiniMax M4, GLM 5.4 and Qwen4 Max reviewed
the design and results. Their questions prompted checks of the resolved graph settings,
separate controls for width and the opt-in QSA path, and reporting of both
launches and the measured output IDs.

## Reproduction

Set `TARGET` and `DRAFT` to the local pinned checkpoints and select
`QWEN4_BENCH_PROFILE=rtx5090` or `rtx-pro-6000`. In the matching SGLang
environment, choose one command per fresh server. The AX package revision
determines which defaults the launcher resolves.

```bash
bash benchmarks/sglang/run_qwen4_5090.sh stock-matched
AX_QSA_SHORT_CONTEXT=0 bash benchmarks/sglang/run_qwen4_5090.sh ax-defaults
AX_QSA_SHORT_CONTEXT=1 bash benchmarks/sglang/run_qwen4_5090.sh ax-defaults
bash benchmarks/sglang/run_qwen4_5090.sh ar
```

Generate the frozen inputs with the same tokenizer using the
[original reproduction steps](../qwen4_rtx_5090/REPORT.md#reproduction).
For the first launch on the 5090, run the following client in a second
terminal. Append 8 on the PRO 6000. Reverse the concurrency list and
use a new receipt path after restarting the server.

```bash
python benchmarks/sglang/bench_qwen4_dflash2.py prompts.json first.json \
  --url http://127.0.0.1:31857/v1/completions --stream-token-ids \
  --seed 42 --max-tokens 128 --concurrency 1 2 4
```
