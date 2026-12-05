# RTX 5090 · Qwen4 DFlash2 restart variation

The second server in each of three unchanged-default pairs was 9.5–11.5%
faster at four clients. The direction is consistent with a launch-order
effect, but this experiment does not isolate its cause. Keep the current
defaults and balance launch and warmup order before screening more settings.

## Results

Throughput values are chronological pass rates in output tok/s. The p95
uses 48 requests across the two passes at the specified concurrency. The
second server in a pair has exactly the same serving settings as the first.

| Pair | Launch | C1 passes (tok/s) | C1 p95 TTFT (ms) | C4 passes (tok/s) | C4 p95 TTFT (ms) | Server-wide accepted length |
|---|---:|---:|---:|---:|---:|---:|
| Historical | 1 | 289.7 / 276.9 | 98.9 | 610.0 / 637.8 | 196.5 | 2.730 |
| Historical | 2 | 275.3 / 276.7 | 103.3 | 684.4 / 684.1 | 130.9 | 2.706 |
| New pair 2 | 1 | 286.6 / 273.4 | 121.6 | 649.7 / 654.5 | 138.4 | 2.727 |
| New pair 2 | 2 | 274.8 / 290.9 | 98.3 | 680.5 / 747.7 | 133.1 | 2.752 |
| New pair 3 | 1 | 245.8 / 244.2 | 147.6 | 602.2 / 598.8 | 204.4 | 2.642 |
| New pair 3 | 2 | 275.2 / 274.8 | 101.5 | 677.2 / 661.4 | 151.7 | 2.646 |

| Pair | C1 launch medians (tok/s) | C1 change | C4 launch medians (tok/s) | C4 change | Paired exact outputs at C1 / C4 |
|---|---:|---:|---:|---:|---:|
| Historical | 283.3 / 276.0 | −2.6% | 623.9 / 684.3 | +9.7% | 1/48 / 1/48 |
| New pair 2 | 280.0 / 282.9 | +1.0% | 652.1 / 714.1 | +9.5% | 0/48 / 2/48 |
| New pair 3 | 245.0 / 275.0 | +12.2% | 600.5 / 669.3 | +11.5% | 0/48 / 1/48 |

The C4 launch medians spanned 600.5–714.1 tok/s and C4 p95 TTFT spanned
130.9–204.4 ms. Even within a single launch, the second server in pair 2
ran 680.5 and 747.7 tok/s. Within-launch complete outputs repeated on
2/144 prompts at C1 and 2/144 at C4. Across paired launches the matches
were 1/144 at C1 and 4/144 at C4. All 576 timed requests returned the
required 128 output IDs. Fixed output lengths do not fix token paths.

The p95 request at C1 had a 640-token input in all six launches. At C4
the p95 request ranged from 32 to 640 input tokens. Thus the C4 tail was
not solely a measurement of the longest prompt. In the new pairs, all
129–256-token prefill batches replayed a graph and all larger batches ran
eager. The counts include warmups and both concurrencies. The acceptance
averages also include warmups and are not C4-specific.

Two-second telemetry sampled during request-serving intervals showed
median graphics clocks of 2,962–2,970 MHz, median memory clock of
13,801 MHz, and maximum temperatures of 43–45 °C across the four new
launches. The coarse samples did not reveal a simple clock or temperature
explanation for the ordered throughput difference.

## A/A protocol

This follow-up repeats the unchanged AX defaults on the same mixed-length
holdout corpus as the [Optuna pilot](../qwen4_rtx5090_optuna/REPORT.md). It
keeps the original calibration pair separate and adds two new pairs on the
same RTX 5090. Each of the six launches ran C1→C4→C4→C1. Per pass, eight
untimed warmup requests preceded 24 measured requests with exactly 128
greedy output tokens each. Throughput includes prefill and streaming.

The compared manifest fields and captured resolved server settings must
agree across all six launches. The same environment used SGLang
`cd1dc284`, AX `5419293`, tuner `3c81e1f` and the locally verified target and
drafter from the Optuna pilot. The new pairs also sampled GPU telemetry
every two seconds. That sampling is too sparse to attribute individual
passes or brief clock changes. The fixed pass order also cannot separate
concurrency from within-launch position. All ranges are observed values,
not confidence intervals or an upper bound on future variation.

Raw calibration directories can be checked with
[`summarize_qwen4_calibration.py`](../../benchmarks/sglang/summarize_qwen4_calibration.py).

## Separate Nsight Systems capture

Nsight Systems 2026.1.0 captured CUDA graph nodes and NVTX ranges on a
fresh server with the same serving configuration. The existing
[`axprof.py`](../../benchmarks/sglang/axprof.py) plugin marked the native
DFlash2 worker with `AXPROF_SYNC=0` and `AXPROF_NVTX=1`. Each capture warmed
eight prompts, then traced eight measured prompts from the same holdout,
with 32 output tokens per request to limit trace size. C1 and C4 were
captured separately on the same server. Trace throughput is not used in
the A/A timings.

| Median projected span or cycle | C1 | C4 |
|---|---:|---:|
| Target verification | 6.13 ms | 8.05 ms |
| Draft forward | 2.11 ms | 2.15 ms |
| Target state commit | 0.065 ms | 0.338 ms |
| Draft KV append | 0.087 ms | 0.088 ms |
| Adjacent decode round start-to-start | 9.09 ms | 11.41 ms |
| Unoccupied time between adjacent projected decode rounds | 0.201 ms | 0.207 ms |
| Unoccupied time as a share of those cycles | 2.2% | 1.8% |

A decode round contains a target `TARGET_VERIFY` range. We used 116 and
31 such projected rounds, with 108 and 28 adjacent decode cycles. Cycles
interrupted by a prefill round were excluded. The unoccupied metric
subtracts observed kernel, memcpy and memset intervals from the gap
between two adjacent projected rounds. It does not measure all Python
time, and round medians and nested projected spans are not additive.

Named CUTLASS and Marlin kernels accounted for 54.1% at C1 and 52.9% at C4
of summed kernel duration contained in target-verify windows. These are
kernel-time shares, not wall-time speedups. The trace points to target
verification as the next place to profile. It does not attribute the
earlier restart drift or show a reason to rewrite the host runtime.

Before tuning more serving flags, counterbalance reference-first and
candidate-first launch order, add a matched warm-start control, and collect
longer passes. For kernel work, profile the actual Qwen4 verify shapes
rather than carrying over row counts from a different model.

The [warm-state and verify-shape follow-up](../qwen4_rtx5090_warm_state/REPORT.md)
tests active versus idle conditioning on unchanged settings and lists the
observed CUDA launch signatures.
