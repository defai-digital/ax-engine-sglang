# RTX 5090 · Qwen4-35B-A3B NVFP4 launch-safeguard retest

## End-to-end serving

At four clients, AX tied stock in the first pair (675.4 vs. 675.3 tok/s)
and trailed by 3.7% after restart (647.3 vs. 672.1 tok/s). The one- and
two-client rankings reversed. This retest found no repeatable throughput
gain and did not verify exact greedy output parity. vLLM and TensorRT-LLM
were not rerun.

The two numbers in each cell are the first pair and the restart pair.
Rates are median output tokens/s over two passes for each launch. Medians
and percentage changes are calculated from unrounded pass rates.

| Clients | Stock SGLang DFlash2 (tok/s) | ax-engine-sglang (tok/s) | AX vs. stock |
|---:|---:|---:|---:|
| 1 | 244.2 / 256.5 | 259.8 / 238.6 | +6.4% / −7.0% |
| 2 | 402.4 / 428.5 | 421.1 / 390.0 | +4.6% / −9.0% |
| 4 | 675.3 / 672.1 | 675.4 / 647.3 | ≈0% / −3.7% |

## Test setup

- One 32,607 MiB GeForce RTX 5090 with driver 595.112.07, Python 3.12.3,
  PyTorch 2.14.1+cu130, and FlashInfer 0.7.4. Both routes used the same
  SGLang `cd1dc2840977f9a39c731442f09fcee9cabd2225` build
  (`0.5.24.dev1+gcd1dc28`). The AX route used repository commit `5419293`.
- The `RadixArk/Qwen4-35B-A3B-NVFP4` target revision was
  `7d83fac3c8f038eebf69d6373e332853fb5001a7` and the external RadixArk DFlash2
  drafter revision was `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`.
  All eleven target weight shards and the drafter shard passed SHA-256
  verification after being copied to local storage.
- Both routes used one GPU, four request slots, a 1,792-token per-request
  context cap, an 8,192-token KV pool cap, BF16 target and draft KV,
  verification width four, and breakable prefill CUDA graphs with one list
  of token buckets `[32, 64, 128, 256]`. Radix caching and FlashInfer
  autotuning were disabled. Stock SGLang ran with AX plugins disabled and
  explicit matching width, draft KV and prefill settings. AX resolved those
  settings through its launch defaults and used native QSA
  (`AX_QSA_SHORT_CONTEXT=0`).

Four fresh servers ran sequentially in ABBA order (stock #1, AX #1, AX #2,
stock #2). Each first launch ran C1→C2→C4→C4→C2→C1 and each restart ran
C4→C2→C1→C1→C2→C4. The first pair compares stock #1 to AX #1. The restart
pair compares AX #2 to stock #2. Both use `100 × (AX / stock − 1)`.

Each pass warmed up eight requests at the measured concurrency, then
served the same 24 frozen short prompts (19–21 input tokens) via streaming
OpenAI-compatible completions over loopback. The closed-loop client had
one outstanding request per worker. Requests used temperature zero and
seed 42, and ignored EOS. Pass throughput divides 3,072 output tokens by
wall time, including prefill and HTTP streaming. Setup, graph capture and
warmups were excluded.
Each launch/concurrency cell is the median of two pass rates. The same
24 prompts were repeated, so the passes are not independent workload samples.

All 576 timed requests finished at the required length (73,728 output
tokens). The normalized prompt-list SHA-256 was
`b7bba24756dac37d650e9789decf9c38ea88449a847f08ce0983a01a83afb313`.
The four resolved configurations agreed on every captured serving field,
including full decode graphs at batch sizes 1–4. Server logs confirmed
FlashInfer draft attention and actual capture of the four prefill buckets.
All four servers used 28,830 MiB at readiness, and the card returned to
2 MiB after each launch. These short requests do not test four simultaneous
1,792-token prefills. The first launch compiled CUDA kernels that the later
launches could reuse. This is a steady-state throughput comparison, with no
startup-speed ranking.

## Per-launch timings and token repeatability

The pass rates are listed in chronological order within each client count.
TTFT measures the time to the first streamed chunk containing output IDs.
The p50 pools 48 requests from the two passes. The p95 column is the median
of the two per-pass p95s. At 24 requests a pass, each p95 is the second
slowest request and is a diagnostic.

| Launch | Clients | Pass output tok/s | p50 TTFT (ms) | Median pass p95 TTFT (ms) | Exact repeats |
|---|---:|---:|---:|---:|---:|
| Stock #1 | 1 | 240.6 / 247.9 | 49.7 | 70.1 | 0/24 |
| Stock #1 | 2 | 417.4 / 387.4 | 53.3 | 76.8 | 0/24 |
| Stock #1 | 4 | 672.1 / 678.4 | 57.6 | 85.1 | 0/24 |
| AX #1 | 1 | 267.1 / 252.5 | 45.8 | 48.6 | 0/24 |
| AX #1 | 2 | 428.6 / 413.6 | 52.1 | 56.3 | 0/24 |
| AX #1 | 4 | 688.3 / 662.5 | 56.1 | 87.2 | 0/24 |
| AX #2 | 1 | 220.6 / 256.6 | 56.8 | 73.9 | 0/24 |
| AX #2 | 2 | 371.4 / 408.6 | 71.1 | 97.3 | 0/24 |
| AX #2 | 4 | 607.4 / 687.2 | 73.9 | 105.5 | 0/24 |
| Stock #2 | 1 | 252.8 / 260.3 | 44.2 | 47.3 | 0/24 |
| Stock #2 | 2 | 427.5 / 429.5 | 52.5 | 68.6 | 0/24 |
| Stock #2 | 4 | 641.4 / 702.7 | 56.3 | 81.8 | 0/24 |

At four clients, AX #2 varied from 607.4 to 687.2 tok/s within a single
launch. Its median p95 TTFT was 105.5 ms, compared with 81.8 ms for stock #2.
The first pair's p95s were closer (87.2 ms for AX and 85.1 ms for stock).
The ABBA order helps balance drift, but two launch pairs do not establish
why one pass or launch was faster.

Each output comparison counts prompts whose entire 128-token sequence
matched. Within-launch results compare the two passes at each concurrency,
summed over both launches of that route. Across-launch results compare
the first pass at each concurrency on the two launches of that route.
The stock-to-AX comparison pairs corresponding passes within each
adjacent launch pair. Token positions are one-based.

| Clients | Stock within launch | AX within launch | Stock across launches | AX across launches | Stock vs. AX (pair 1 / 2) | Earliest cross-route divergence |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0/48 | 0/48 | 0/24 | 0/24 | 0/48 / 0/48 | 2 |
| 2 | 0/48 | 0/48 | 0/24 | 0/24 | 1/48 / 0/48 | 2 |
| 4 | 0/48 | 0/48 | 0/24 | 0/24 | 0/48 / 0/48 | 1 |

Neither route repeated a complete output on any of its 144 within-launch
comparisons, and stock and AX matched on only 1/288 corresponding requests
across the two pairs. The earliest C4 mismatch was the first token. The
server-wide average speculative acceptance lengths, including warmup,
were 2.415 / 2.418 for stock and 2.449 / 2.435 for AX (first / restart).
Equal output lengths control the amount of output, but different sequences
can change acceptance and runtime. This retest did not compare against a
deterministic autoregressive reference or measure answer quality.

## Reproduce

Check out `5419293`, install the pinned SGLang and AX runtimes, and set
`TARGET` and `DRAFT` to the local model directories. Make the frozen inputs
using the [original prompt-generation steps](../qwen4_rtx_5090/REPORT.md#reproduction).
Use the commands from the repository root with four fresh, sequential
servers. Wait for `/health`, inspect `/server_info`, then run the matching
client before stopping that server and starting the next.

| Order | Server argument | Client argument | Receipt file |
|---:|---|---|---|
| 1 | `stock-matched` | `bench` | `stock-1.json` |
| 2 | `ax-defaults` | `bench` | `ax-1.json` |
| 3 | `ax-defaults` | `bench-restart` | `ax-2.json` |
| 4 | `stock-matched` | `bench-restart` | `stock-2.json` |

```bash
export QWEN4_BENCH_PROFILE=rtx5090 AX_QSA_SHORT_CONTEXT=0
# Server terminal (example for the first launch)
bash benchmarks/sglang/run_qwen4_5090.sh stock-matched
# Client terminal, with the same profile and active Python environment
bash benchmarks/sglang/run_qwen4_5090.sh bench prompts.json stock-1.json
```
