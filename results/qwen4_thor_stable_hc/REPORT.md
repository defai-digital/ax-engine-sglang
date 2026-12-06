# Jetson Thor · Qwen4-35B-A3B NVFP4 · hyperconnection repeatability

This study separates a fixed-input mixer replay from a full DFlash2
serving run. Input rows in the mixer replay are reconstructed from
checkpoint token embeddings and the exact token IDs in two previous
RTX 5090 traces. The two traces are named AUTO and CUTLASS after the
MoE backend used when collecting them. The mixer-only probe does not
execute MoE or maintain GDN, QSA or KV state.

## Environment

Both hosts ran SM110 (NVIDIA Thor), Jetson Linux R39.2, in the 120 W power
mode with driver 595.78 and 122 GiB of unified host/GPU memory. We used the
Linux arm64 Qwen4 image
`lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf`
(SGLang `0.5.24.dev1+gcd1dc28`, PyTorch `2.14.1+cu130`).
All 12 target/drafter weight files matched the SHA-256 manifest
from the [RTX 5090 verifier run](../qwen4_rtx5090_commit/REPORT.md).

The original AUTO MoE launches are not benchmark rows. The pinned
SGLang runtime selected the FlashInfer TRT-LLM FP4 path, which failed
in graph warmup because a routed `FusedMoE` layer did not have
`g1_scale_c`. Retests use explicit, matched MoE settings.
This failure does not measure standalone TensorRT-LLM or Edge-LLM.

## Fixed-input diagnostic

For each shape and mode, the probe warms each route, keeps one reference
output per route, and compares 128 new results bit for bit. The input to
the two mix-only routes is the same fixed normalized tensor. The
reference is from the same implementation, not a cross-route golden result.

| Frozen input | Thor-01 native eager | Thor-01 native graph | Thor-02 native eager | Thor-02 native graph |
|---|---:|---:|---:|---:|
| Seeded, 4 rows | 128/128 | 128/128 | 128/128 | 128/128 |
| Seeded, 16 rows | 128/128 | 128/128 | 128/128 | 128/128 |
| AUTO, 4 rows | 128/128 | 128/128 | 128/128 | 128/128 |
| AUTO, 16 rows | 121/128 | 127/128 | 121/128 | 1/128 |
| CUTLASS, 4 rows | 128/128 | 125/128 | 128/128 | 125/128 |
| CUTLASS, 16 rows | 113/128 | 1/128 | 114/128 | 2/128 |

The native columns time no operations and count only mix-only exactness.
Both the separate PyTorch mix and native RMSNorm alone were 128/128 on
each case, host and mode. The largest nonzero difference across all
routes was 0.000244140625 in one BF16 element. Counts measure agreement
with a single reference draw. They are neither estimates of independent
per-call error probabilities nor evidence that low-match cells had many
distinct output values. Complete receipts record the mix-plus-normalization
controls as well.

[Thor-01 eager](../../docs/reports/data/2026-12-06-qwen4-thor-hc/thor-01-eager.json) ·
[Thor-01 graph](../../docs/reports/data/2026-12-06-qwen4-thor-hc/thor-01-graph.json) ·
[Thor-02 eager](../../docs/reports/data/2026-12-06-qwen4-thor-hc/thor-02-eager.json) ·
[Thor-02 graph](../../docs/reports/data/2026-12-06-qwen4-thor-hc/thor-02-graph.json)

On the pinned SGLang source, the affected native Triton implementation
accumulates the first projection with persistent split-K floating-point
atomics. Qwen4's alternative CUDA JIT branch is SM100-only in that source
and is not taken on the two SM110 machines. The separate PyTorch mixer
in this probe is a reference implementation. The AX serving opt-in
instead calls the upstream compiled fallback, preserving the rest
of the mix and combine path. Neither observation proves end-to-end
repeatability or AR parity.

```bash
python benchmarks/sglang/probe_qwen4_hc_repeat.py --target "$TARGET" --reps 128 \
  --cuda-graph --receipt auto/rounds.jsonl --receipt cutlass/rounds.jsonl
```

Remove `--cuda-graph` for the eager diagnostic.
See the [original RTX 5090 traces](../qwen4_rtx5090_hc_repeat/REPORT.md)
and the [replay source](../../benchmarks/sglang/probe_qwen4_hc_repeat.py).

## Serving comparison

The comparison uses the same AX launcher in both lanes, with native HC
in one lane and `AX_QWEN4_STABLE_HC=1` in the other. Both use the NVFP4
target, DFlash2 width four, BF16 target/draft KV, FlashInfer CUTLASS MoE,
native QSA, breakable prefill graphs at 32/64/128/256 tokens and full
verification graphs at batch sizes 1–4. There are four request slots,
1,792 tokens of context and an 8,192-token KV capacity. The radix cache
and FlashInfer autotuning are off. Thor-01 starts native first and
Thor-02 starts non-atomic first. Launch order is balanced across hosts,
not replicated within either host.

Each launch runs passes at 1, 2, 4, 4, 2, then 1 client. Each pass has
eight warmup and 24 timed prompts, with seed 42 and a forced output
length of 128 tokens. The workload is the screen set from
[`qwen4_optuna_prompts.py`](../../benchmarks/sglang/qwen4_optuna_prompts.py).
Throughput is the median of the two pass-level output-token rates per
client count. Repeatability counts exact 128-token matches between the two
passes on the same server. The timing experiment does not measure a stock
engine or a server restart.

| Host | Clients | Native / non-atomic output tok/s | Change | Native / non-atomic p95 TTFT (ms) | Exact repeats, native → non-atomic |
|---|---:|---:|---:|---:|---:|
| Thor-01 | 1 | 57.6 / 59.9 | +3.9% | 205 / 199 | 1/24 → 24/24 |
| Thor-01 | 2 | 92.7 / 96.0 | +3.6% | 271 / 265 | 1/24 → 24/24 |
| Thor-01 | 4 | 131.1 / 145.3 | +10.9% | 319 / 288 | 0/24 → 24/24 |
| Thor-02 | 1 | 60.5 / 59.5 | −1.5% | 196 / 196 | 0/24 → 24/24 |
| Thor-02 | 2 | 93.4 / 95.7 | +2.4% | 252 / 261 | 1/24 → 24/24 |
| Thor-02 | 4 | 138.6 / 143.5 | +3.5% | 292 / 299 | 0/24 → 24/24 |

| Clients | Cross-host exact outputs, native | Cross-host exact outputs, non-atomic |
|---:|---:|---:|
| 1 | 0/48 | 48/48 |
| 2 | 3/48 | 48/48 |
| 4 | 1/48 | 48/48 |

Cross-host comparisons pair the early and late passes in the same order
and match each prompt by index. Comparing native with non-atomic within
a host gave only 0–1 matches out of 48 at each client count. Stable
outputs are not interchangeable with native outputs. Lower variation and
higher four-client throughput on this workload do not isolate the HC
kernel's own latency. The trajectories and accepted-token counts also
changed. Four-client timed-pass ranges were 127.6–134.5 vs. 145.2–145.4
tok/s on Thor-01 and 135.1–142.2 vs. 143.5–143.6 on Thor-02.

[Thor-01 serving receipt](../../docs/reports/data/2026-12-06-qwen4-thor-hc/thor-01-serving.json) ·
[Thor-02 serving receipt](../../docs/reports/data/2026-12-06-qwen4-thor-hc/thor-02-serving.json)

```bash
python benchmarks/sglang/qwen4_optuna_prompts.py "$TARGET" workloads
python benchmarks/sglang/retest_qwen4_stable_hc.py --profile thor --first native \
  --target "$TARGET" --draft "$DRAFT" --prompts workloads/screen.json --out thor-hc
```

Use `--first stable` on the second Thor. The output path must be new.

### Cross-concurrency comparison

Reanalyzing the non-atomic serving streams by prompt index gives a
different result from repeating a pass at the same client count.

| Client counts compared | Thor-01 exact, early / late passes | Thor-02 exact, early / late passes |
|---|---:|---:|
| 1 vs. 2 | 24/24 and 24/24 | 24/24 and 24/24 |
| 1 vs. 4 | 1/24 and 1/24 | 1/24 and 1/24 |
| 2 vs. 4 | 1/24 and 1/24 | 1/24 and 1/24 |

For the four-client comparisons, two prompts with 56 and 128 input
tokens disagreed at the first emitted token, and 13 of 24 had diverged
by the third token. Both first-token differences were one versus two
newlines in the checkpoint tokenizer. They locate an early difference
in exact output but do not by themselves show a semantic or state error.
The counts were the same on both hosts, on both pass pairings.
Thus the intervention improved repeatability at a
given load without making the serving output invariant to load.
Client concurrency does not identify the GPU batch, and these
receipts do not distinguish prefill shape, graph replay, companion
requests or another numerically sensitive path. The earliest split
is the next point to trace before attributing it to DFlash2 commit.

## RTX 5090 control with the serving option

In a separate eager SM120 run with FlashInfer CUTLASS MoE, the actual AX
serve option marked 81 target mixers. Two paired re-forwards from frozen
verifier state had bit-identical logits and no top-1 changes in the
four-row and 16-row comparisons. The live diagnostic exercised 22 rounds,
including 11 at four requests. This is a within-route repeat of the
production wiring, not timing or proof of native-to-fallback parity.
The diagnostic summary SHA-256 is
`32ce35c10322fe8422f457a72a30eee75bb0a4d3a772e90a9e8085255cb561be`.

An RTX 5090 serving run used the same prompts, width-four verification
and graph settings, with that platform's AUTO MoE selection. It did
not repeat the Thor-quality result. This separates the frozen-state
HC fix from the remaining rollout drift on SM120.

| Clients | Native / non-atomic throughput (tok/s) | Change | Native / non-atomic exact repeats |
|---:|---:|---:|---:|
| 1 | 274.1 / 265.5 | −3.1% | 0/24 / 0/24 |
| 2 | 440.8 / 431.8 | −2.0% | 1/24 / 1/24 |
| 4 | 594.1 / 625.7 | +5.3% | 1/24 / 1/24 |

The four-client timed-pass ranges overlap (578.3–610.0 versus
594.7–656.6 tok/s). These single launches do not establish a throughput
improvement on RTX 5090. The different architecture and MoE configuration
also prevent using this experiment to assign the remaining drift to
one backend. [RTX 5090 serving receipt](../../docs/reports/data/2026-12-06-qwen4-thor-hc/rtx-5090-serving.json)

A second RTX 5090 pair pinned FlashInfer CUTLASS in both lanes and
started non-atomic first. Repeatability improved at all three client
counts, but two clients still drifted and four-client throughput fell
13.0%. Matching the Thor backend therefore does not reproduce the
full Thor result on SM120. MoE selection and launch order changed
between the RTX 5090 pairs, so the cross-pair difference does not isolate
either variable.

| Clients | Native / non-atomic throughput (tok/s) | Change | Native / non-atomic exact repeats |
|---:|---:|---:|---:|
| 1 | 251.5 / 238.3 | −5.3% | 3/24 / 24/24 |
| 2 | 420.8 / 425.2 | +1.0% | 2/24 / 9/24 |
| 4 | 653.7 / 568.8 | −13.0% | 1/24 / 24/24 |

Reproduce with `--profile rtx5090 --moe-backend flashinfer_cutlass
--first stable`. Leave the HC change opt-in. Neither RTX 5090 pair
establishes a generic speedup or full DFlash2 repeatability.
[RTX 5090 CUTLASS serving receipt](../../docs/reports/data/2026-12-06-qwen4-thor-hc/rtx-5090-cutlass-serving.json)

## QA checks

The design and implementation were reviewed with agy, Kimi Code, Claude
Code and Muse. Changes after review enforce complete mixer coverage
against the target module tree, verify that the dispatch patch is still
active at model load, and test load, replacement and drafter isolation.
The timing harness checks all resolved fields in its receipt and confirms
the expected mixer count from the checkpoint layout.

The panel raised a startup-order concern. The pinned Qwen4 model's
`precompile_kernels_after_loading` method only precompiles BF16 split-K
GEMM tactics. It does not run HC or a target forward. The target is
marked after weight loading and before normal prefill and verification
graph capture. [Pinned model source](https://github.com/sgl-project/sglang/blob/cd1dc2840977f9a39c731442f09fcee9cabd2225/python/sglang/srt/models/qwen4_exp.py#L3034-L3038)
