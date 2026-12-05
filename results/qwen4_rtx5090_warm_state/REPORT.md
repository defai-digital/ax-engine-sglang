# RTX 5090 · Qwen4 warm-state and verify follow-up

Additional serving work did not improve post-warmup throughput in either
active/idle pair. The isolated BF16 head also showed no useful latency
difference across the three PyTorch BLAS preferences. Keep the serving
defaults unchanged.

## Warm-state control

The [restart calibration](../qwen4_rtx5090_restart_variation/REPORT.md)
found that the second of two otherwise identical launches was faster at
C4 in each of three pairs. The follow-up tests one narrower question:
does additional serving work, compared with waiting on the same live
server, produce a persistent change after the ordinary request warmup?

Four fresh servers use the same native-QSA, width-four AX defaults,
same RTX 5090 and pinned checkpoints, and the same mixed-length holdout
prompt digest (`3e3c08e274438ba3c4d76b62cad16cbb0df84e0bc7a6c3a15e55bfe5d7a4a033`).
Each server runs four C4 passes before and four after a 45-second interval.
On active launches, the interval starts with an additional four passes
and ends with the remaining idle time. On idle launches, the entire
interval is idle. The order is active, idle, idle, active. Each pass starts
with eight warmups and counts only its 24 measured requests. Every measured
response has 128 output tokens. This is a repeated measurement at constant
concurrency, not the earlier alternating C1/C4 schedule.

The runner reused the `3c81e1f` harness and measured the pre-commit probe
(SHA-256 `60a61dcb815220b22b4a9e44a0e49f2fb6dd14c12f268e664720cf267f12301b`).
The recorded resolved configurations were compared after the run. The
committed runner also checks this across launches before recording a result.

The primary observation is the after/before ratio of block median
throughputs. Comparing active and idle in each adjacent pair describes
whether the conditioning effect had the same direction in both orders.
There are only two launches per condition. The warmup and idle remainder
can wash out short-lived activity effects. The protocol does not isolate
cold process state, disk compilation caches, GPU frequencies, or
nondeterministic token paths as causes of the earlier restart drift.

### Results

Each block pools 96 timed requests for p95 TTFT and uses the median of four
pass rates for throughput. Exact matches compare corresponding before
and after passes on the same server. Percentages use unrounded rates.

| Launch | Condition | Before output tok/s | After output tok/s | Change | p95 TTFT before / after (ms) | Exact outputs |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Active | 687.3 | 677.2 | −1.5% | 153.6 / 145.2 | 2/96 |
| 2 | Idle | 678.9 | 683.6 | +0.7% | 151.2 / 147.4 | 3/96 |
| 3 | Idle | 645.2 | 643.7 | −0.2% | 166.5 / 167.4 | 0/96 |
| 4 | Active | 658.6 | 635.4 | −3.5% | 177.0 / 202.7 | 3/96 |

Active minus idle changes were −2.2 and −3.3 percentage points in the two
adjacent pairs. This is no evidence of a persistent warmup benefit, not
evidence that more warmup generally hurts. The last after block ranged
from 579.6 to 712.4 tok/s across its four passes. Matching settings and
output length did not fix generated content (8/384 exact across blocks).
All 768 before/after requests and 192 conditioning requests met the
128-token budget. The second launch's **before** rate was lower in the first
pair and higher in the second, so this C4-only schedule also did not
reproduce the prior mixed-concurrency order pattern.

The active phases occupied about 24.5 and 24.8 seconds, leaving about 20
idle seconds before the next block. At 500 ms sampling during the serving
blocks (including warmups), median graphics clocks were 2,955–2,962 MHz
and median temperatures were 40–44 °C. These coarse observations do not
identify the cause or rule out faster transients.

## Verify shape inventory

The previous [Nsight captures](../qwen4_rtx5090_restart_variation/REPORT.md#separate-nsight-systems-capture)
used SGLang `cd1dc284` and captured target verify graphs at batch sizes
`[1, 2, 3, 4]` with four tokens per request. These are uniform graph row
counts of 4, 8, 12 and 16, confirmed by the upstream capture path in
`model_executor/runner/decode_cuda_graph_runner.py`. These are the
configured graph shapes, not measured routed tokens per expert.

The [kernel inventory tool](../../benchmarks/sglang/summarize_qwen4_verify_kernels.py)
counts CUDA kernels wholly contained in non-overlapping target-verify
projection windows. It excludes prefill windows and cross-boundary kernels.
Selected hot launch signatures follow. CUDA grid dimensions are shown as
issued and must not be read as GEMM matrix dimensions. Shares use summed
kernel duration, which can count concurrent kernels separately.

| Kernel signature | Grid | Block | C1 verify kernel time | C4 verify kernel time |
|---|---|---|---:|---:|
| CUTLASS BF16 WMMA | 8 × 97 × 1 | 32 × 1 × 1 | 12.7% | 9.3% |
| CUTLASS BF16 WMMA | 8 × 8 × 1 | 32 × 1 × 1 | 12.3% | 9.1% |
| CUTLASS BF16 WMMA | 8 × 1940 × 1 | 32 × 1 × 1 | 7.6% | 5.6% |
| Marlin MoE (combined signatures) | 510 × 1 × 1 | 128 × 1 × 1 | 16.9% | 25.4% |

The targeted BLAS microbenchmark uses the target's actual BF16
`lm_head.weight` (`N=248320`, `K=2048`) at the four configured row counts.
SGLang's unquantized logits path uses a BF16 matmul, with no forced FP32
LM-head setting in this run. The raw Nsight kernel name alone does not
identify the Python call site. This isolated check is not a substitute for
profiling the full verify path or expert routing.

### BF16 head microbenchmark

Each timing is the median of nine GPU-event measurements of 12 BF16 matmuls
inside a CUDA graph, divided by 12. The preference order rotates across
measurements. The process initially selected `cublas`. `default` requests
PyTorch's default heuristic. Preference values do not prove different CUDA
kernels ran. This benchmark uses synthetic hidden activations and actual
checkpoint weights. It does not compare complete Qwen4 outputs.

| Verify rows (M) | `default` (µs) | `cublas` (µs) | `cublaslt` (µs) |
|---:|---:|---:|---:|
| 4 | 603.1 | 603.1 | 603.2 |
| 8 | 604.8 | 604.8 | 604.8 |
| 12 | 606.5 | 606.5 | 606.5 |
| 16 | 607.8 | 607.7 | 607.5 |

For each shape, all eight tested logit matrices matched the initial
preference bit for bit, including all argmax rows. The final graph output
also matched the corresponding eager output in every arm. The largest
gap between the preferences was about 0.34 µs per matmul. Do not change
the global BLAS preference based on this result. Instead profile the
Marlin MoE kernels at actual routed expert loads before attempting an
end-to-end change. They account for 25.4% of summed C4 target-verify kernel
time in this trace, compared with 16.9% at C1.

## Reproduce

Use the pinned Linux runtime and holdout file from the
[Optuna pilot](../qwen4_rtx5090_optuna/REPORT.md). Each output path must
be new. The kernel reader uses the CSV from `nsys stats --report
nvtx_gpu_proj_trace --format csv` and the corresponding Nsight SQLite
export from the same capture.

```bash
python benchmarks/sglang/probe_qwen4_warm_state.py \
  --target "$TARGET" --draft "$DRAFT" --prompts holdout.json \
  --out results/qwen4-active-idle
python benchmarks/sglang/summarize_qwen4_verify_kernels.py nvtx.csv decode.sqlite
python benchmarks/sglang/probe_qwen4_bf16_head.py \
  --target "$TARGET" --out results/qwen4-bf16-head.json
```
