# RTX 5090 · Qwen4 NVFP4 DFlash2 Optuna pilot

Neither shortlisted configuration cleared the throughput and latency
gates in both independent-workload pairs. Keep the current launch defaults.

## Screening

Optuna 5.1.0 evaluated all three grid candidates at four clients. Each
row compares a fresh candidate launch with its own fresh reference launch.
Each candidate passed the screening p95 TTFT bound of 1.10× reference.
The first and third rows were shortlisted for disjoint-workload ABBA.

| Width | Prefill token buckets | Reference tok/s | Candidate tok/s | Difference | Reference p95 TTFT (ms) | Candidate p95 TTFT (ms) | Exact output matches |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | 32, 64, 128 | 582.4 | 642.3 | +10.3% | 195.1 | 143.3 | 2/48 |
| 8 | 32, 64, 128 | 687.2 | 636.7 | −7.4% | 141.5 | 147.6 | 4/48 |
| 8 | 32, 64, 128, 256 | 719.3 | 732.1 | +1.8% | 130.7 | 114.7 | 5/48 |

The reference itself varied from 582.4 to 719.3 tok/s on the same screen
workload. The largest candidate gain in this table is not a confirmed
improvement. Runtime logs showed that each reduced bucket list ran the
129–256-token prefill batches eagerly (25 and 26 batches, respectively).
Its corresponding reference replayed CUDA graphs on all such batches
(23 and 24). These batch counts include warmup and confirm that the tested
workload exercised the prefill change.

## Independent-workload confirmation

Each candidate ran an ABBA block with fresh AX default and tuned servers.
The latency gate applies independently at one and four clients. A pair must
also gain at least 3% at four clients. Output matches count complete
128-token sequences across corresponding passes on the same prompts.

| Candidate | Pair | Clients | Reference tok/s | Candidate tok/s | Difference | Reference p95 TTFT (ms) | Candidate p95 TTFT (ms) | Exact output matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Width 4, 3 buckets | 1 | 1 | 281.1 | 275.8 | −1.9% | 99.6 | 102.5 | 1/48 |
| Width 4, 3 buckets | 1 | 4 | 723.8 | 645.7 | −10.8% | 137.7 | 211.0 | 1/48 |
| Width 4, 3 buckets | 2 | 1 | 271.2 | 252.7 | −6.8% | 126.4 | 142.0 | 0/48 |
| Width 4, 3 buckets | 2 | 4 | 696.9 | 610.5 | −12.4% | 152.0 | 185.7 | 0/48 |
| Width 8, 4 buckets | 1 | 1 | 285.3 | 296.5 | +3.9% | 101.6 | 117.1 | 0/48 |
| Width 8, 4 buckets | 1 | 4 | 627.8 | 693.2 | +10.4% | 195.1 | 136.7 | 1/48 |
| Width 8, 4 buckets | 2 | 1 | 271.9 | 293.5 | +7.9% | 105.1 | 106.5 | 1/48 |
| Width 8, 4 buckets | 2 | 4 | 694.5 | 681.8 | −1.8% | 142.2 | 139.8 | 1/48 |

![Four-client throughput on the holdout workload. Each pair shows AX defaults followed by the tuning candidate.](../../docs/figures/rtx-5090-qwen4-optuna.svg)

The smaller prefill list failed to reproduce its +10.3% screen result. It
lost throughput and exceeded the C4 latency bound in both holdout pairs.
Width eight with the full bucket list improved C4 throughput in its first
pair but not its second. In the first pair, its C1 p95 TTFT exceeded the
bound (117.1 vs. 101.6 ms). Only 5/384 corresponding holdout responses
matched every output ID between reference and candidate. These timings
do not establish exact output parity or answer quality.

## Default-to-default calibration

Two more fresh servers ran the unchanged AX defaults on the same holdout
workload using the committed tuner. This deliberately makes no setting
change. Each launch ran two timed passes at each client count.

| Clients | First default launch (tok/s) | Second default launch (tok/s) | Difference | First p95 TTFT (ms) | Second p95 TTFT (ms) | Exact output matches |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 283.3 | 276.0 | −2.6% | 98.9 | 103.3 | 1/48 |
| 4 | 623.9 | 684.3 | +9.7% | 196.5 | 130.9 | 1/48 |

The 9.7% C4 change with identical settings is comparable in size to the
largest positive holdout difference. It is an observed example of drift,
not an estimate of its upper bound. The next tuning round should establish
reference variation across more fresh launches before expanding the grid.
The [six-launch follow-up](../qwen4_rtx5090_restart_variation/REPORT.md)
repeated this comparison without changing any default.

## Setup

One GeForce RTX 5090 with 32,607 MiB and NVIDIA driver 595.112.07 ran the
pinned SGLang source `cd1dc284` with PyTorch 2.14.1+cu130, FlashInfer 0.7.4
and AX Engine SGLang from `5419293`. The target was
`RadixArk/Qwen4-35B-A3B-NVFP4` at `7d83fac3c8f038eebf69d6373e332853fb5001a7`.
The external RadixArk DFlash2 drafter was pinned at
`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`. This pilot reused the local model
weights verified in the [launch-safeguard retest](../qwen4_rtx5090_launch_safeguards/REPORT.md).

All routes used one GPU, four slots, a 1,792-token context cap, the same
8,192-token KV pool cap, BF16 target and draft KV, no radix caching, and
native QSA. The reference ran the actual `ax-defaults` route at width 4
with breakable prefill buckets `[32, 64, 128, 256]`. Only verification width
and prefill bucket list changed in the candidates. Warmup and graph capture
were outside the timed windows.

The two deterministic workloads use different input token sequences.
Each pass warms up eight requests and measures 24 others. Every timed
request must produce exactly 128 output token IDs at temperature zero with
EOS ignored. Output tok/s includes prefill and HTTP streaming across the
whole pass. Each server rate is a median of two pass rates at that
concurrency. The latency guard uses the nearest-rank p95 of the 48 timed
requests at that concurrency and includes time to the first token chunk.

Measured input lengths were 32, 56, 96, 128, 160, 208, 256 and 512 tokens
for screening and 32, 64, 112, 128, 176, 224, 240 and 640 for holdout.
Each length occurred three times per measured pass. The normalized
prompt-list SHA-256 digests were

- Screen `94078eb49520a2bb7b66d2fdbeed81c6a64ff071bf4ac018e1ebc58253b635e3`
- Holdout `3e3c08e274438ba3c4d76b62cad16cbb0df84e0bc7a6c3a15e55bfe5d7a4a033`

All 1,056 timed pilot requests and 192 calibration requests returned their
required 128 output IDs. The exact-match calibration results show that the
current defaults were not a deterministic reference on this workload.

The [offline tuning guide](../../docs/qwen4_optuna.md) describes how to
recreate the workloads, grid, launch order and output receipts.
The screening and holdout ran the pre-commit pilot on top of `ca276e4`
(tuner SHA-256 `661552409c2672fddb3df01b606fba2ca891bcf9929045bf9feaa6080ae4addf`).
The committed tuner `3c81e1f` keeps the same benchmark protocol and adds
post-run replay summaries, stronger cleanup checks and calibration mode.
