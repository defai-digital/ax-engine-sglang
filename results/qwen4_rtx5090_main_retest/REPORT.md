# RTX 5090 · matched Qwen4 DFlash2 throughput retest

AX led matched stock SGLang by **1.8% and 2.3% at four clients** in the two
launch pairs. AX's p95 first-output-token latency was higher in both
four-client pairs. The one- and two-client rankings reversed. The C4
gains did not reach the earlier 3% screening threshold, and the second
AX launch's individual C4 passes spanned 666.9–711.4 tok/s. This supports
a small observed throughput advantage on this corpus, not a general
speedup claim or a reason to change a serving default.

| Clients | Stock SGLang DFlash2 (tok/s) | ax-engine-sglang (tok/s) | AX vs. stock |
|---:|---:|---:|---:|
| 1 | 258.3 / 257.1 | 257.1 / 261.4 | −0.5% / +1.6% |
| 2 | 424.7 / 422.1 | 420.3 / 424.2 | −1.0% / +0.5% |
| 4 | 662.6 / 673.8 | 674.5 / 689.2 | +1.8% / +2.3% |

Each cell lists the first pair and the restart pair.

![RTX 5090 Qwen4 matched throughput at one, two and four clients. Stock SGLang precedes AX in both panels.](../../docs/figures/rtx-5090-qwen4-main-retest.svg)

## Latency and output checks

| Pair | Clients | Stock / AX p95 first token (ms) | Exact output matches | Median common prefix (tokens) |
|---|---:|---:|---:|---:|
| First | 1 | 46.2 / 46.7 | 0/48 | 8 |
| First | 2 | 79.2 / 73.5 | 0/48 | 9 |
| First | 4 | 87.9 / 90.6 | 0/48 | 9 |
| Restart | 1 | 45.4 / 45.1 | 0/48 | 9 |
| Restart | 2 | 74.1 / 75.0 | 0/48 | 7 |
| Restart | 4 | 79.5 / 85.2 | 0/48 | 8 |

All 576 timed requests completed at the requested length (73,728 total
output tokens). No cross-route pair of 128-token outputs matched exactly.
This is not a greedy parity or quality result. Different continuations
can change draft acceptance even at fixed output length.

| Launch | C1 pass rates | C2 pass rates | C4 pass rates |
|---|---:|---:|---:|
| Stock #1 | 256.5 / 260.2 | 430.6 / 418.8 | 661.5 / 663.7 |
| AX #1 | 257.0 / 257.1 | 417.3 / 423.3 | 677.4 / 671.6 |
| AX #2 | 259.6 / 263.1 | 422.8 / 425.7 | 711.4 / 666.9 |
| Stock #2 | 254.9 / 259.3 | 424.2 / 420.0 | 671.4 / 676.2 |

The four resolved configurations matched and all four logs recorded the
requested graph captures. Observed prefill work stayed in the 1–128-token
range and replayed graphs. Launch-wide speculative acceptance estimates,
including warmup, were 2.429 / 2.425 for stock and 2.421 / 2.453 for AX.
The raw summary SHA-256 is
`d4d2415621c600e4016a05d22000e87fb9ee9de44fde532ccd149a0cc233d1af`.

## Protocol

- One GeForce RTX 5090. Both routes use SGLang
  `cd1dc2840977f9a39c731442f09fcee9cabd2225`
  (`0.5.24.dev1+gcd1dc28`), PyTorch 2.14.1+cu130, and FlashInfer 0.7.4
  with the SM120f cache. The AX route uses main commit `0a0e722`
  (package version 0.8.2). The pinned stock lane disables all plugins.
  The production plugin files at this commit are unchanged from the
  v0.8.2 tag. The follow-up receipt fixes are not execution-path changes.
- Both routes use the same Qwen4-35B-A3B NVFP4 and RadixArk DFlash2
  weights as the [launch-safeguard retest](../qwen4_rtx5090_launch_safeguards/REPORT.md).
  This pod's eleven target weight files and one draft file were
  checked against the checkpoint LFS SHA-256 values.
- Both use width four, BF16 target and draft KV, four request slots,
  a 1,792-token context cap, 8,192 maximum pool tokens, native QSA,
  full target decode graphs and breakable prefill graph buckets
  32/64/128/256. Radix caching is off. No state, logits, or HC
  diagnostic plugin is loaded in either measured route.
- Four fresh sequential launches use stock → AX → AX → stock order.
  The first pair runs C1/C2/C4/C4/C2/C1 and the restart pair runs
  C4/C2/C1/C1/C2/C4. Each pass warms up with eight requests and
  measures 24 requests over loopback with HTTP streaming. The client
  keeps one request outstanding per worker and asks for 128 output
  tokens, temperature zero, seed 42 and EOS ignored.
- Input token IDs are the same frozen short prompts used in the
  previous matched retest. Their normalized SHA-256 is
  `b7bba24756dac37d650e9789decf9c38ea88449a847f08ce0983a01a83afb313`.
  The measured inputs are 19–21 tokens long. This is not a long-context
  qualification or independent workload sampling.

Throughput is total output tokens divided by elapsed wall time per pass,
including prefill and streaming but not server startup or warmup. The
rate for each concurrency and launch is the median of two passes. Report
the two launch pairs separately. Compute AX change from unrounded rates.
The p95 time to first output token pools the two passes per launch and
concurrency (48 requests). Identical full output token sequences are a
separate check, not an answer quality evaluation.

## Reproduce

Install the pinned SGLang build, FlashInfer cache and AX source above
in one isolated Linux environment. Prepare the identical frozen prompt
fixture using the [prior workload](../qwen4_rtx5090_launch_safeguards/REPORT.md#reproduce).
Run from a checkout containing the retest driver below.

```bash
python benchmarks/sglang/retest_qwen4_5090.py --target "$TARGET" --draft "$DRAFT" \
  --prompts prompts.json --out ./qwen4-5090-retest --ax-revision 0a0e722
```

Retain all four startup logs, resolved configuration records, and raw
streamed token receipts alongside the computed summary. vLLM and
TensorRT-LLM are outside this retest.
