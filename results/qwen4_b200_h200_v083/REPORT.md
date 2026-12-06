# Qwen4-35B-A3B NVFP4 on B200 and H200 · AX v0.8.3

This is an end-to-end comparison at low concurrency on one NVIDIA GPU
per server. Compare rows within each GPU. AX and stock SGLang use the
same upstream source revision and drafter; vLLM and TensorRT-LLM may
use distinct decoding or quantized kernel paths. This is separate
from the [SM120 deterministic reference](../qwen4_sm120_deterministic/REPORT.md).

## Serving results

Each cell gives **1 / 4 clients**. TTFT is time to first token.

| GPU | Runtime and route | Output tok/s | p95 TTFT (ms) |
|---|---|---:|---:|
| B200 | Stock SGLang · DFlash2 w4 | 357.0 / 882.6 | 117.2 / 157.2 |
| B200 | Stock TensorRT-LLM · AR | Not measured | Not measured |
| B200 | Stock vLLM · MTP3 | 550.1 / 1,219.0 | 46.2 / 106.7 |
| B200 | AX Engine 0.8.3 · DFlash2 w4 | 360.0 / 871.4 | 113.8 / 164.1 |
| H200 | Stock SGLang · DFlash2 w4 | 350.6 / 849.8 | 111.9 / 119.9 |
| H200 | Stock TensorRT-LLM · AR | Not measured | Not measured |
| H200 | Stock vLLM · MTP3 | 334.8 / 741.2 | 93.4 / 229.1 |
| H200 | AX Engine 0.8.3 · DFlash2 w4 | 365.9 / 862.9 | 113.7 / 159.9 |

![Measured B200 and H200 Qwen4 throughput with shared axes. TensorRT-LLM failed to load the model on both.](../../docs/figures/b200-h200-qwen4-v083-cross-engine.svg)

## Workload and comparison rules

The [RadixArk NVFP4 target](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/7d83fac3c8f038eebf69d6373e332853fb5001a7)
and [DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7)
were pinned by revision. Both pods' 11 target shards and one draft
shard matched their upstream SHA-256 digests. Each pass timed the
same 24 prompt token lists after eight warmup requests. Each request had
to generate 128 greedy output tokens, with EOS ignored. Pass order was C1, C4,
C4, C1. A rate is the median of two end-to-end HTTP passes, including
prefill. First-token p95 pools 48 measured requests at each client
count. The prompt SHA-256 is
`94078eb49520a2bb7b66d2fdbeed81c6a64ff071bf4ac018e1ebc58253b635e3`.
Recreate the synthetic screen from the pinned tokenizer using
[`qwen4_optuna_prompts.py`](../../benchmarks/sglang/qwen4_optuna_prompts.py).

The [receipt reader](../../benchmarks/sglang/summarize_qwen4_engine_matrix.py)
checks prompt identity, seed, workload, pass order and returned token
IDs, recomputes throughput from pass wall time, and computes pooled
first-token p95. Unmeasured routes are not zero-throughput observations.
Two passes through the same launch are not two independent starts.
Neither a cross-engine rate nor token identity on this workload
certifies exact-output equivalence for other use cases.

## Runtime versions

The two pods each used one GPU and NVIDIA driver 595.112.07. The
benchmark lanes ran one at a time on each pod, and the two pods worked
in parallel. Model loading, kernel compilation and graph capture
were outside all timed windows.

- Stock and AX use SGLang's Qwen4 source revision
  `cd1dc2840977f9a39c731442f09fcee9cabd2225` and FlashInfer 0.7.4.
  Both use BF16 KV, a 1,792-token context, an 8,192-token KV cap, and
  four request slots, with radix caching and FlashInfer autotuning off.
  Both use breakable prefill buckets of 32, 64, 128 and 256, and
  full verification graphs through four requests. The AX lane
  installs the v0.8.3 candidate wheel; stock runs with the plugin
  disabled. The resolved SGLang server arguments matched field for
  field within each stock/AX pair. The lanes use FlashInfer CUTLASS
  MoE on B200 and the upstream SM90 Marlin MoE fallback on H200.
- Stock vLLM uses the official Qwen4 amd64 day-zero image at digest
  `sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae`
  (vLLM source `f247de72b`, PyTorch 2.14.0+cu132, FlashInfer 0.7.6).
  It uses native MTP with three draft tokens and its own KV dtype
  selection. On H200 its quantization report identifies Humming
  indexed experts for the target's routed MoE and FlashInfer
  CuTe-DSL SM90 experts for the MTP layer. It is not a DFlash2 kernel
  comparison.
- Stock TensorRT-LLM uses the PyTorch backend of
  [v1.4.0rc5](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc5).

## B200 detail

At C1, AX was 0.9% ahead of stock SGLang. At C4 it was 1.3% behind.
The corresponding p95 TTFT was 113.8/164.1 ms on AX and 117.2/157.2 ms
on stock. vLLM MTP3 led throughput at both client counts in this launch
set. The two AX passes repeated 24/24 sequences at C1 and 17/24 at
C4; stock repeated 24/24 and 16/24. Matched AX/stock passes agreed
on 48/48 sequences at C1 and 38/48 at C4. These results do not
establish a repeatable speed win or exact-output parity.
TensorRT-LLM's worker failed before readiness
with `KeyError: 'qwen4_moe'` during model loading.
[B200 receipt](../../docs/reports/data/2026-12-06-qwen4-b200-h200-v083/b200.json)

## H200 detail

In these launches, AX throughput was 4.4% above stock SGLang at
C1 and 1.5% above it at C4, but C4 pass ranges overlap
(838.2–887.6 versus 842.0–857.6 tok/s) and AX C4 p95 TTFT rose from
119.9 to 159.9 ms. Resolved launch settings were identical. This
does not show a stable C4 speedup. Matched AX/stock passes agreed on
only 1/48 sequences at C1 and 2/48 at C4. Stock repeated 0/24 full
sequences at either concurrency, and AX repeated 2/24 and 0/24.
This H200 study does not test
the SM120 deterministic route.

The first H200 startup began a local build of FlashInfer's top-k
kernel before the matching SM90a AOT provider was installed. The
measured stock run was restarted with that provider and retained
the same server arguments. The cold attempt is not a performance result.
TensorRT-LLM failed at model load on H200 with the same
`KeyError: 'qwen4_moe'` as on B200.
[H200 receipt](../../docs/reports/data/2026-12-06-qwen4-b200-h200-v083/h200.json)

AX throughput in this launch exceeded the measured vLLM MTP3 lane
by 9.3% at C1 and 16.4% at C4 on H200. vLLM had lower C1 p95 TTFT.
The vLLM passes repeated 21/24 sequences at C1 and 5/24 at C4,
compared with 24/24 and 3/24 on B200. Different decoding engines,
launch orders and numerical repeatability make these serving rates
unsuitable for a general speed ranking.
