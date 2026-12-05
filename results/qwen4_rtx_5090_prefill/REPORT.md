# Qwen4 short-context prefill on the RTX 5090

The [four-slot benchmark](../qwen4_rtx_5090/REPORT.md) found higher C4
throughput and higher p95 time to first token (TTFT) with AX 0.8.0 than
with stock SGLang. We revisited its raw client receipts before changing
the Qwen4 prefill indexer. Grok, Muse, agy, Claude Code, MiniMax M4,
GLM 5.4 and Qwen4 Max reviewed the measurement design and implementation
proposal. Their feedback informed the pass pairing, first-chunk check and
CUDA graph replay tests.

SGLang computes its server-side first-token latency from the request
creation and first-token timestamps. The vLLM benchmark client also keeps
its own arrival-based TTFT separate from server timing. This study uses
client-side token arrivals throughout. [vLLM streaming benchmark source](https://github.com/vllm-project/vllm/blob/0b4382cd0162d252e7cd3a74c7dca7762b942790/vllm/benchmarks/lib/endpoint_request_func.py)

## What the 0.8.0 comparison measured

The table pairs stock and AX by prompt index within the same C4 pass.
The TTFT delta is the median of 24 paired differences (AX minus stock).
The common prefix is the median number of consecutive matching generated
token IDs starting at token one. All 192 first chunks in these eight
24-request passes contained one token.

| Launch | C4 occurrence | Median paired TTFT delta (ms) | Median common prefix (tokens out of 128) |
|---|---:|---:|---:|
| First | 1 | −0.1 | 11.5 |
| First | 2 | −6.9 | 10.5 |
| Restart | 1 | −1.3 | 7.5 |
| Restart | 2 | −13.8 | 11.0 |

The typical paired prompt saw its first token slightly earlier with AX
even though the median of the two pass p95s rose in both launches. A
24-request p95 is the second-slowest observation. Client timestamps
include queueing, prefill and delivery. They cannot locate the cause of
the tail. The restart began with C4 and the first launch began with C1.

## Index construction

AX 0.8.0 formed complete block IDs, then called SGLang's
`expand_qsa_block_indices`. For a bounded table those complete block IDs
are consecutive. The candidate writes their expanded token IDs, the
visible partial group and every padding slot directly in one Triton
launch. SGLang still supplies the per-request lengths, which the existing
shortcut gathers by query row. The change applies to CUDA prefill under
the existing `AX_QSA_SHORT_CONTEXT=1` guard.

A device test compared whole int32 rows (2,051 slots) with 0.8.0's
block construction and the pinned upstream CUDA expansion. It exercised
every sequence length from 0 through 2,048 at seven position offsets,
including partial groups, queries beyond the request length, strided
positions and CUDA graph replay with changed lengths and positions.

The [fixed-input benchmark](../../benchmarks/sglang/bench_qsa_prefill.py)
captures 32 index operations per CUDA graph and replays the graph 32
times per sample. Each measurement uses CUDA events and normalizes by
1,024 calls. The two implementations alternate in baseline / fused /
fused / baseline order, repeated three times. These medians cover index
construction after the lengths gather.

| Query rows | AX 0.8.0 (µs/call) | Fused (µs/call) |
|---:|---:|---:|
| 19 | 8.65 | 1.03 |
| 32 | 8.39 | 1.03 |
| 128 | 8.75 | 1.11 |
| 256 | 9.73 | 1.48 |

For example, a padded row can have request length 5 and query position
7. Its first complete group contributes tokens 0 through 3. SGLang
computes the tail from query position 7, where the visible group ends
on a four-token boundary. All remaining slots are −1. The graph test
checks this case against the actual upstream kernel.

## Serving protocol

One 32 GB RTX 5090 ran the published 0.8.0 wheel and the same wheel
with the two QSA modules from this change. Both used pinned SGLang
`cd1dc284`, identical weights, BF16 target/draft KV, width-four DFlash2,
the short-context switch and the four-slot launcher from the
[original comparison](../qwen4_rtx_5090/REPORT.md). The launch order
was release, candidate, candidate restart, release restart. Every timed
server used a fresh process. The first pair ran C1/C2/C4/C4/C2/C1 and
the restart pair ran C4/C2/C1/C1/C2/C4. Each pass sent eight warmups
and 24 measured requests of 128 output tokens, seed 42, EOS ignored.
Server starts and graph compilation precede timing.

After each restart's short-prompt sweep, two additional C4 passes used
16 output tokens and repeated each frozen input's IDs to 256, 512, 1,024
or 1,536 input tokens (six measured requests per length). This synthetic
workload puts more time in prefill. It provides one launch per arm.

| Short inputs | Clients | 0.8.0 output tok/s | Fused output tok/s | 0.8.0 p95 TTFT (ms) | Fused p95 TTFT (ms) |
|---|---:|---:|---:|---:|---:|
| First launch | 1 | 265.5 | 261.7 | 43.6 | 39.8 |
| First launch | 2 | 437.4 | 434.3 | 66.2 | 56.2 |
| First launch | 4 | 692.0 | 700.2 | 74.2 | 75.2 |
| Restart | 1 | 251.5 | 251.2 | 48.0 | 54.3 |
| Restart | 2 | 428.1 | 432.6 | 77.3 | 56.6 |
| Restart | 4 | 680.0 | 694.8 | 82.1 | 74.1 |

Each throughput cell is the median of two pass rates. Each TTFT cell
is the median of two independently calculated pass p95s. Short-prompt
C4 throughput rose by 1.2% and 2.2%. C4 p95 TTFT went up by 1.0 ms
in the first pair and down by 8.0 ms in the second. Only 2/288 paired
short-prompt outputs matched all 128 IDs. This experiment does not
establish end-to-end DFlash2 determinism or a consistent C4 TTFT win.

### Longer inputs and the dispatch limit

The initial candidate could run the fused kernel at any prefill row count
within the bounded request table. The longer-input result changed direction
when we reversed the launch order and ran just the longer workload.

| Longer inputs, C4 | 0.8.0 output tok/s | Unrestricted fused output tok/s | 0.8.0 p95 TTFT (ms) | Unrestricted fused p95 TTFT (ms) |
|---|---:|---:|---:|---:|
| After the short sweep, candidate then release | 214.6 | 205.9 | 223.1 | 260.1 |
| Fresh servers, release then candidate | 207.6 | 210.1 | 207.7 | 203.7 |

The selected dispatch uses fusion for up to 256 query rows per prefill
forward, including graph padding. This is the largest shape in the
fixed-input kernel benchmark and the largest configured prefill graph
bucket. Larger batches retain the previous expansion. This is a limit on
a single forward's row count, so a mixture of requests can cross it even
when each individual prompt is short.

In an independent instrumented server, every fused result was also
compared to the old block builder and SGLang CUDA expansion on the same
live inputs. Eight warmups and 24 measured requests used lengths 1, 3,
4, 5, 127, 128, 129 and 1,767 at C4. All requests completed with 16 output
tokens and no index mismatch. The instrumented run exercised the
unrestricted candidate before selecting the 256-row limit. Timing runs
used the plain modules.

### Final dispatch retest

The final guarded worker ran the restart schedule and the longer C4
passes in a fresh process. The reference below is the earlier 0.8.0
restart using the same sequence of requests. There was one launch of
the final dispatch, so these observations include launch-to-launch drift.

| Workload | Clients | 0.8.0 output tok/s | Final output tok/s | 0.8.0 p95 TTFT (ms) | Final p95 TTFT (ms) |
|---|---:|---:|---:|---:|---:|
| Short | 1 | 251.5 | 264.1 | 48.0 | 42.9 |
| Short | 2 | 428.1 | 428.9 | 77.3 | 67.9 |
| Short | 4 | 680.0 | 702.9 | 82.1 | 72.3 |
| Longer | 4 | 214.6 | 218.8 | 223.1 | 200.3 |

The two short C4 passes returned 701.4 and 704.5 output tok/s. Across
the final and reference workers, 0/144 short-prompt streams matched all
128 IDs. On the longer inputs, 35/48 streams matched all 16 IDs. The
index checks establish local equivalence for this optimization. Whole
output streams still vary.

The local and RunPod copies of `runpod-receipts.tar.gz` have SHA-256
`08e31c7faee38242081851c68a75d41e18003cab4fabf0bc9bd0a1207a5a6b87`.
The archive contains the per-request records, server logs, GPU samples,
standalone timings, instrumented module, final source and launch drivers.
