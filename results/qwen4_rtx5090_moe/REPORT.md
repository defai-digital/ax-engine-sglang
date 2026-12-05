# RTX 5090 · Qwen4 NVFP4 MoE verify follow-up

Keep the current AUTO MoE default. FlashInfer CUTLASS was viable with
the precompiled SM120f wheel, but its C4 throughput changed by +1.6% and
−10.2% across two fresh-server pairs. It was slower at C1 in both pairs.

## Scope

The [earlier Nsight trace](../qwen4_rtx5090_warm_state/REPORT.md) attributed
25.4% of summed C4 target-verify kernel time to Marlin MoE. The target is
RadixArk Qwen4-35B-A3B NVFP4, a ModelOpt mixed-precision checkpoint. Its
40 routed expert layers use NVFP4. The pinned SGLang revision is `cd1dc284`.
The global `auto` runner flag alone does not identify the kernels used by
individual layers. For example, the SM120 automatic CUTLASS rule in this
SGLang source explicitly matches `modelopt_fp4`, not `modelopt_mixed`.

The setup kept the RTX 5090 profile, BF16 KV, four slots, verification
width four, prefill graph buckets `32,64,128,256`, native QSA, and the
[same pinned model, drafter and holdout prompts](../qwen4_rtx5090_optuna/REPORT.md#setup).
FlashInfer autotuning remained off. The backend flag is the only requested
serving difference in throughput comparisons. Routes must pass an actual
streaming smoke before ABBA timing. Routed expert recording is a separate
instrumented diagnostic and its rates do not enter comparisons.

In the previous C4 trace, the three MoE alignment/sort kernel signatures
accounted for 1.04% of summed target-verify kernel time across 31 windows.
The two Marlin GEMM signatures accounted for 25.42%. Reducing alignment
launch overhead alone is unlikely to produce a large serving gain. The
pinned Marlin path selects an M tile of eight at these verify sizes.
The upstream single-token alignment shortcut requires `M == 1`, so it
does not apply to a four-token DFlash2 verification block.

## Startup feasibility

The first CUTLASS startup used FlashInfer 0.7.4's local JIT. It reached
prefill graph capture and started building `fused_moe_120`, but the
scheduler exited with SIGKILL while host memory hit its cgroup limit.
No readiness or timing receipt was produced. This is a startup failure,
not a throughput loss or a GPU-VRAM capacity result. The leftover compiler
processes from this build were stopped without restarting the pod.

The retry used the official [FlashInfer 0.7.4 SM120f/cu130 wheels](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.4)
in a private benchmark overlay shared by both arms. The x86-64 provider
and shim were checked against their published SHA-256 values
`e9e1325bd3f94911c174a6c904ae7a4812efeb39f57c6d546098bc5113da04bc` and
`1256c38c50de1fb8d74fddbd5a31c8b7cc3a6be1d93a1d2e2b048a3fb8734671`.
The retry completed all four target prefill and verify graph captures,
then passed the C4 streaming feasibility check. That pass is excluded
from the timing comparison. The runner bounds JIT build parallelism for
any module missing from the overlay.

## Serving protocol

The four timed launches used AUTO → CUTLASS → CUTLASS → AUTO, restarting
the server every time. Launches in the first pair ran C1/C4/C4/C1 and those
in the second pair ran C4/C1/C1/C4. Every pass issued eight warmup requests
and 24 measured requests, requesting exactly 128 output token IDs each.
Bars and table rates are two-pass medians. TTFT is the first streamed token
latency at p95 across the 48 timed requests for each lane and client count.
The two pairs are not a confidence interval. The 3% C4 screening bar is
smaller than earlier fresh-launch variation and does not establish a
production gain on its own. Exact token comparisons are diagnostic.

## Serving results

| Pair | Clients | AX AUTO (tok/s) | AX CUTLASS (tok/s) | CUTLASS vs. AUTO | AUTO / CUTLASS p95 TTFT (ms) | Exact outputs |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 272.5 | 262.4 | −3.7% | 111.6 / 112.0 | 1/48 |
| 1 | 4 | 652.6 | 663.1 | +1.6% | 162.5 / 161.9 | 1/48 |
| 2 | 1 | 274.7 | 255.3 | −7.1% | 103.1 / 130.9 | 2/48 |
| 2 | 4 | 707.0 | 634.8 | −10.2% | 118.2 / 166.0 | 1/48 |

![RTX 5090 Qwen4 DFlash2 serving throughput in both launch orders. Each group shows AX AUTO first and AX CUTLASS last.](../../docs/figures/rtx-5090-qwen4-moe-backend.svg)

Neither pair cleared the throughput gate. Pair 2 also exceeded the
1.10× reference p95 TTFT bound at both client counts. C4 AUTO alone
varied from 652.6 to 707.0 tok/s between launches. Each arm delivered
all 192 timed 128-token responses. Only 5/192 corresponding outputs
matched exactly across arms, and the median common prefix was one token
for each pair and client count. This is not an exact-output or quality
qualification. The final server-wide speculative acceptance averages
(including warmup and both client counts) were 2.67 / 2.83 in pair 1
and 2.70 / 2.73 in pair 2, AUTO then CUTLASS. The throughput difference
therefore cannot be attributed to kernel timing alone. Both arms were
AX launches, so this is not a new stock
engine comparison. The [RTX PRO 6000 study](../qwen4_dflash2_followup/REPORT.md#runtime-and-moe-backend-comparison)
used different hardware, client counts and launch settings.

## Kernel identity

The prior AUTO capture and a new CUTLASS capture used C4, eight requests,
32 output tokens per request, and the same target-verify NVTX range.
Both captures yielded 31 windows. Each AUTO window contained 80
`marlin_moe::Marlin` GEMMs. Each CUTLASS window instead contained 80
SM120 block-scaled grouped GEMMs
(`MainloopSm120ArrayTmaWarpSpecializedBlockScaled`) and no Marlin MoE
GEMMs. The two per-layer GEMM calls across 40 layers confirm the backend
switch in the sampled target-verify path. Other CUTLASS kernels such as
BF16 dense GEMMs are not counted as routed expert work.

| C4 route | MoE GEMM time per verify window | MoE GEMM share of summed kernel time | Total summed kernel time per window |
|---|---:|---:|---:|
| AX AUTO | 2.745 ms | 25.4% | 10.798 ms |
| AX with FlashInfer CUTLASS | 3.245 ms | 30.2% | 10.731 ms |

These are means of summed GPU kernel durations within verify windows.
They can count concurrent kernels separately, do not include CPU time,
and come from separate profiled runs with different generated content.
They confirm kernel identity and comparable total GPU work in this small
sample. They do not show a serving gain or establish how fast the two
GEMMs are on identical routed IDs and activations.

## Routed expert loads

Separate instrumented AUTO launches recorded top-eight IDs for all 40
routed layers, including warmup. The recorder saw the forward's input
rows before graph replay. The aggregation drops all non-verify forwards,
checks that each row has eight distinct IDs in `[0, 255]`, and splits
the results by verify row count. Each layer in each verify forward is
one sample. The singleton share is pooled over active experts in those
samples.

| Clients | Verify rows | Forwards | Median active experts | Singleton expert share | Maximum expert load, median / peak | Eight-row padding ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 1,555 | 21 | 66.7% | 4 / 4 | 5.31× |
| 4 | 4 | 2 | 20 | 60.6% | 4 / 4 | 5.06× |
| 4 | 8 | 39 | 38 | 60.2% | 5 / 8 | 4.75× |
| 4 | 12 | 32 | 51 | 55.6% | 6 / 12 | 4.29× |
| 4 | 16 | 327 | 60 | 50.5% | 8 / 16 | 3.83× |

The eight-row padding ratio rounds each active expert's recorded load
up to a multiple of eight, then divides the total by the unpadded
assignment count. It uses the M tile selected by the pinned Marlin
source at these shapes. It is a logical slot count, not measured
tensor-core work, CUDA grid size, memory traffic or speedup. The
recorder changes runtime behavior and its throughput is discarded.

At four clients, 327 of 400 verify forwards had 16 rows. These issued
128 expert assignments per layer across a median of 60 active experts.
For comparison only, independently choosing eight uniform experts per
row would yield about 102 distinct experts in expectation. The measured
selection was more concentrated than this simple reference, but half of
the active experts still handled just one row. This is a useful shape
distribution for replaying the GEMM with the same expert IDs and
activations, not a reason to redesign the serving scheduler or infer
a latency gain from padding alone.

## Reproduce

Use the same checkpoint paths and the 32-prompt holdout file, with a new
output directory per command. The recorder saves target-verify routing
including warmup. An instrumented receipt must not be used for throughput.
The recorder uses SGLang's admin API with a temporary loopback-only key.
Place the verified `flashinfer_jit_cache` shim
and `flashinfer_jit_cache_sm120f` provider in a separate `uv pip install
--no-deps --target` directory and prepend that directory to `PYTHONPATH`
for both commands. This also avoids an unrelated top-k JIT build in the
instrumented draft capture.

```bash
python benchmarks/sglang/probe_qwen4_moe_backend.py --record \
  --target "$TARGET" --draft "$DRAFT" --prompts holdout.json --out results/qwen4-routes
python benchmarks/sglang/probe_qwen4_moe_backend.py \
  --target "$TARGET" --draft "$DRAFT" --prompts holdout.json --out results/qwen4-moe-abba
```
