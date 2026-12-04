# Qwen4 DFlash2 on a bounded request table

One RTX PRO 6000 Blackwell Server Edition (SM120, 97,887 MiB, driver
595.112.07) ran one engine at a time. The target was
`RadixArk/Qwen4-35B-A3B-NVFP4` at `7d83fac3c8f038eebf69d6373e332853fb5001a7`.
The RadixArk DFlash2 draft revision was `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`.
The official Qwen4 image tags resolved to the same amd64 manifests as in
the [initial comparison](../qwen4_35b_dflash2_rtx_pro_6000/REPORT.md).
Stock and AX used SGLang source `cd1dc284`, PyTorch 2.14.1 and FlashInfer
0.7.4. The vLLM Qwen4 build was `f247de72` with PyTorch 2.14.0+cu132. The benchmark requested raw generated token IDs, seed 42,
temperature zero, and a fixed output length with EOS ignored.

## Repeatability

The stock AR control used a 2,048-token context, BF16 KV, eight running
slots, full decode graphs, disabled prefill graphs and disabled radix cache.
Each pass sent eight warmups followed by the same 24 prompts, serially,
for 16 output tokens. With `--enable-deterministic-inference` and
`AX_QSA_STABLE_TOPK=1`, the revised selector passed the three standalone
CUDA checks, including changed-input graph replay and installation rollback.
The deterministic launch produced 24 distinct sequences for the 24 prompts.
Stock and deterministic AR produced identical 16-token streams on 4/24
prompts in their first passes and 6/24 in their second passes. The
deterministic setting also changes SGLang's sampling and attention
configuration. These controls cannot attribute repeatability to the
selector alone.

| AR control, one client | Output tok/s, passes 1 / 2 | All 16 token IDs repeated | Earliest difference |
|---|---:|---:|---|
| Stock default | 87.5 / 86.3 | 6/24 | Token 2 |
| Stock with PLE fusion disabled | 81.5 / 83.5 | 7/24 | Token 2 |
| AX deterministic + stable selector | 57.6 / 57.7 | 24/24 | None |
| Same deterministic settings after restart | 57.2 / 57.3 | 24/24 | None |

Both paired passes also matched on all 24 prompts **across** the two
deterministic launches. The stock PLE control set
`SGLANG_ENABLE_QWEN4_PLE_FUSION=0`. The AR stability measurements use a
different output length and serving profile from the throughput runs.

Width-four DFlash2 used the same deterministic switch, stable selector,
seed, prompts and 16-token limit. Each cell counts complete 16-token
matches. The reference AR output was identical across all four AR passes.

| Deterministic DFlash2 control | Within launch | Pass 1 vs deterministic AR | Pass 2 vs deterministic AR |
|---|---:|---:|---:|
| Eight slots, overlap enabled | 7/24 | 2/24 | 4/24 |
| One slot, overlap enabled | 5/24 | 3/24 | 2/24 |
| Eight slots, overlap disabled | 11/24 | 2/24 | 3/24 |

Changing slot count or disabling scheduler overlap did not recover
cross-route parity. The graph-safe stable selector qualifies the AR
reference on this prompt set. DFlash2 remains a performance profile
with observed output differences.

## Short-context selection

SGLang's CUDA `fast_topk.cuh` emits consecutive relative IDs for every
row with at most 512 compressed blocks. The opt-in skips the QSA index
projection, compressed index-cache updates and scoring only when the
entire physical request table, including lookahead, fits that budget.
Prefill uses the request's sequence length and the causal position of
each query. Paged verification uses SGLang's compressed lengths for
each query row. Both use SGLang's own token expansion where required.

The timed protocol uses a 1,792-token context cap, eight running slots,
width-four block verification, BF16 target/draft KV, one-slot admission
and breakable prefill graphs with buckets 32, 64, 128 and 256. vLLM uses
native MTP3. Each measured pass sends 24 prompts with exactly 128 output
tokens each, following eight warmups at that concurrency. The pass order
is C1, C8, C8, C1, C8. Throughput includes prefill and HTTP.

| Launch | C1 output tok/s (passes) | C8 output tok/s (passes) | C8 mean request (ms) | C8 p95 TTFT (ms) |
|---|---:|---:|---:|---:|
| Stock SGLang, first | 233.2 / 227.8 | 861.0 / 873.1 / 919.1 | 1,103.0 | 101.7 |
| AX short context, first | 241.1 / 235.3 | 911.3 / 896.4 / 945.4 | 1,066.8 | 92.9 |
| AX short context, restart | 222.2 / 233.6 | 954.1 / 944.0 / 963.7 | 1,035.6 | 87.6 |
| Stock SGLang, restart | 222.3 / 222.4 | 905.9 / 910.5 / 818.0 | 1,086.5 | 103.3 |
| Stock vLLM MTP3, first | 213.5 / 216.2 | 931.5 / 947.4 / 889.7 | 1,042.6 | 135.1 |
| Stock vLLM MTP3, restart | 213.1 / 216.5 | 920.1 / 899.7 / 929.5 | 1,069.0 | 120.7 |
| AX, shortcut disabled | 213.0 / 222.8 | 870.9 / 911.5 / 861.3 | 1,134.7 | 126.4 |
| AX short QSA + aux graphs, first | 232.0 / 231.3 | 915.3 / 927.4 / 906.0 | 1,050.5 | 98.9 |
| AX short QSA + aux graphs, restart | 229.5 / 227.9 | 874.9 / 906.8 / 916.9 | 1,062.9 | 94.1 |
| Stock SGLang + aux graphs | 219.0 / 228.5 | 867.2 / 923.8 / 899.4 | 1,075.0 | 119.7 |
| AX short QSA + GPU-resident PLE | 237.1 / 230.4 | 938.2 / 931.3 / 935.1 | 1,056.3 | 109.9 |
| AX short QSA + GPU-resident PLE, restart | 229.7 / 232.4 | 914.6 / 914.6 / 914.2 | 1,063.0 | 89.8 |
| Stock SGLang + GPU-resident PLE | 227.6 / 225.8 | 902.0 / 892.8 / 976.9 | 1,069.8 | 98.7 |
| AX short QSA + GPU-resident PLE, width three | 205.6 / 213.7 | 903.0 / 914.5 / 942.6 | 1,081.5 | 82.0 |

Across two launches per engine in stock / AX / AX / stock order, the
shortcut increased median throughput by 3.4% and 2.5% at C1, and by
4.4% and 5.3% at C8 within the respective pairs. C8 mean request time
fell from 1,103.0 to 1,066.8 ms and from 1,086.5 to 1,035.6 ms, using
the median of the three pass means. Individual pass ranges overlap.
Each lane generated the same token count, but greedy continuations
varied. Different continuations can change MoE routing and draft
acceptance. Two launches per engine do not establish a workload-wide
confidence interval. With the AX plugin loaded and its shortcut disabled,
a separate control reached 870.9 tok/s at C8.

An additional configuration enabled upstream DFlash auxiliary graphs, side-stream
overlap, commit metadata and batched small copies. SGLang logged side-stream
auxiliary graph execution. Its AX medians were 915.3 and 906.8 tok/s at C8.
The corresponding stock control reached 899.4 tok/s. The main chart uses the
configuration without these four overrides.

Moving the PLE n-gram embedding from pinned host memory to GPU memory
(`--no-ple-offload-embedding`) raised the target's logged weight memory
from 23.37 to 42.41 GB. Width-four AX reached 935.1 then 914.6 tok/s
at C8, compared with 931.5 then 920.1 for vLLM MTP3. The lead changed
between launches, with differences below 1% in both comparisons. Reducing
the GPU-resident profile to width three reached 209.7 / 914.5 tok/s at
C1 / C8 in one launch.

### Index oracle

A separate instrumented worker computed native and candidate indices on
the same forward and used a device-side equality assertion over every
entry, including order and padding. Its prefill and target-verify graphs
both activated the shortcut at a physical row width of 1,863. Two serial
passes used the frozen prompts. One C8 pass repeated prompt lengths 1, 3,
4, 5, 127, 128, 129 and 1,767 with 16 generated tokens. All 96 requests,
including 24 warmups, completed. The timed worker loaded the plain plugin.
The CPU tests also cover the 512-block boundary, fallback at physical
width 2,049, per-query verify lengths and both expansion settings.

The SGLang image defines paged `QSAIndexerMetadata.sequence_lengths` per
query token, including target verification. Its prefill lengths are per
sequence and require `token_to_batch_idx`. The two layouts are exercised
separately. Matching the selector on a shared forward and reproducing
an entire generated token stream are separate measurements.

Grok, Muse, agy, Claude Code, MiniMax M4, GLM 5.4 and Qwen4 Max reviewed
the shortcut. The review raised two concrete ordering questions. The frozen
source's `build_qsa_row_ranges` uses floor division for completed groups,
and `expand_qsa_block_indices` appends the uncompressed causal tail.
Its paged metadata already contains one sequence length per query row.
The native GPU comparison covered both concerns. The physical-width guard
also keeps a build without the row-width property on its native path.

### Fixed-input index timing

A separate eager worker replayed layer 3's native and candidate indexers
on the identical live tensors. It checked exact indices, warmed each arm
three times, then measured 20 calls between CUDA events in stock / AX /
AX / stock order. The values average the two samples per implementation.
The event interval includes device idle time between eager launches.
These timings isolate index construction from changes in generated text.

| Operation | Query rows | Native (µs/call) | Short QSA (µs/call) |
|---|---:|---:|---:|
| Prefill | 19 | 608.3 | 149.9 |
| Target verification | 4 | 164.4 | 84.1 |
| Target verification | 32 | 165.0 | 43.5 |

### Other runtimes

Stock TensorRT-LLM 1.4.0rc5 was started separately on this pod with
`trtllm-serve serve`, its PyTorch backend and remote model code enabled.
The executor raised `[model_load] KeyError: 'qwen4_moe'` on rank zero
before the endpoint became ready. There is no throughput value for that
runtime. The vLLM Qwen4 engine-config validator rejected the external
RadixArk draft with `NotImplementedError`, restricting the target to
native MTP or linear n-gram proposals. The vLLM throughput rows use MTP3.

The archived evidence includes the per-request token IDs, exact launch
arguments, pass summaries, sampled engine metrics, server logs, frozen
prompts, and the isolated GPU comparison drivers. The archive is named
`runpod-receipts.tar.gz` in this results directory. The report and
chart are versioned in Git, following the repository's results policy.
The archive SHA-256 is
`268adce7c3cd0d6bf26dc55206f6a4eb58d1b50a36aee4ce4cd94c6cef4238f0`.

## Reproduction

Use the [Qwen4 launch instructions](../../ax-engine-sglang/README.md#qwen4-35b-a3b-with-dflash2)
with the frozen builds above. For the performance comparison use the same
server flags on both SGLang engines. The stock launch also needs an explicit
`--speculative-draft-kv-cache-dtype bf16`. Set `AX_QSA_SHORT_CONTEXT=1` for
the AX candidate. Both SGLang commands use these options in addition to the model paths:

```bash
--max-running-requests 8 --tp-size 1 --context-length 1792 \
--mem-fraction-static 0.75 --kv-cache-dtype bf16 --disable-radix-cache \
--cuda-graph-max-bs-decode 8 --cuda-graph-backend-prefill breakable \
--cuda-graph-bs-prefill 32 64 128 256 --min-free-slots-delay 1 \
--speculative-algorithm DFLASH --speculative-dflash-block-size 4 \
--speculative-use-block-verification --skip-server-warmup \
--disable-flashinfer-autotune --enable-metrics --random-seed 42
```

The timed AX launch has a single change relative to the AX control with
the option unset. The frozen prompt file SHA-256 is
`6e99b0d1f3050aa36d54e2098cf926b89fe27cf08d7e8033675ab4afab1d9ed4`.

```bash
python benchmarks/sglang/bench_qwen4_dflash2.py prompts.json passes.json \
  --url http://127.0.0.1:30317/v1/completions --stream-token-ids \
  --seed 42 --max-tokens 128 --concurrency 1 8 8 1 8
```

The repeatability checks use `--max-tokens 16 --concurrency 1 1`.
With the Qwen4 SGLang image and CUDA, run the selector checks with
`PYTHONPATH=ax-engine-sglang python ax-engine-sglang/tests/gpu_qsa_topk_check.py`.
