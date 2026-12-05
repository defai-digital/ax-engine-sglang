# Qwen4-35B-A3B on one GeForce RTX 5090

One GeForce RTX 5090 (32,607 MiB, SM120, driver 595.112.07) ran the
published AX Engine 0.8.0 and three upstream runtimes one at a time.
The target was RadixArk/Qwen4-35B-A3B-NVFP4 at
`7d83fac3c8f038eebf69d6373e332853fb5001a7`. Both DFlash2 routes used
RadixArk/Qwen4-35B-A3B-Dflash2 at `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`.

## Builds and workload

Stock SGLang and AX used SGLang source `cd1dc284` from the upstream
Qwen4 image. Stock vLLM used the packages built at `f247de72` from its
Qwen4 image. SGLang used PyTorch 2.14.1 and FlashInfer 0.7.4. vLLM used
PyTorch 2.14.0+cu132 and FlashInfer 0.7.6. The amd64 manifests matched the [RTX PRO 6000 comparison](../qwen4_35b_dflash2_rtx_pro_6000/REPORT.md).
The AX worker loaded the published 0.8.0 wheel. TensorRT-LLM used the
1.4.0rc5 release wheel and PyTorch backend.

The [streaming client](../../benchmarks/sglang/bench_qwen4_dflash2.py)
submitted frozen token IDs to the local completions endpoint. Each pass
sent eight warmup prompts, then 24 different measured prompts at the
same concurrency. Temperature was zero and the request seed was 42.
Each request ignored EOS and returned exactly 128 output token IDs.
The client checked the length, finish reason and usage before counting a
request. Throughput divides 3,072 output tokens by wall time per pass,
including prefill and HTTP streaming. The first launch used C1, C2, C4, C4, C2, C1. The restart
used C4, C2, C1, C1, C2, C4. Reported medians summarize the two passes
at each concurrency within one launch.

The frozen prompt list has SHA-256
`b7bba24756dac37d650e9789decf9c38ea88449a847f08ce0983a01a83afb313`
using the benchmark's JSON encoding. Regenerating it from the target
tokenizer reproduced every input ID. The target's 11 weight shards and
the draft shard matched the SHA-256 digests published at their pinned
model revisions.

## Memory and model loading

With four slots, SGLang logged 23.37 GB of GPU memory for target weights
and 1.28 GB for the DFlash2 draft. Both used BF16 KV and the target used
the default host placement for PLE embeddings. The aggregate token pool
was capped at 8,192. CUDA graph capture began with 3.80 GB free. A
preliminary eight-slot launch with a 16,384-token pool reached the same
point with 2.41 GB free. We switched to the four-slot protocol
before the eight-slot run served any benchmark requests. These short
prompts do not establish capacity for four simultaneous 1,792-token
prefills. The target checkpoint on disk is 43.66 GiB. vLLM reported 23.96 GiB
for model loading with host embedding offload enabled.

TensorRT-LLM 1.4.0rc5 with four slots stopped on rank zero with
`[model_load] KeyError: 'qwen4_moe'`. The endpoint never became ready.
The stock vLLM Qwen4 build raised `NotImplementedError` when asked to use
the external RadixArk DFlash2 draft. Its validator accepts native MTP or
linear n-gram proposals. The timed vLLM configuration used MTP3.

## Measurements

![Historical RTX 5090 Qwen4 throughput at one, two and four concurrent clients across two launches.](../../docs/figures/rtx-5090-qwen4-35b-throughput.svg)

The two numbers in each pass column follow chronological order within
that concurrency. TTFT measures the time until the first streamed token.
With 24 observations, the nearest-rank p95 is the second-slowest request.
The last column counts prompts producing identical 128-token streams on
both passes at that concurrency within that launch.

| Engine | Launch | Clients | Pass output tok/s | Pass p95 TTFT (ms) | Pass mean request (ms) | Exact repeats |
|---|---|---:|---:|---:|---:|---:|
| Stock SGLang DFlash2 | First | 1 | 255.0 / 246.9 | 59.5 / 66.1 | 501.8 / 518.3 | 0/24 |
| Stock SGLang DFlash2 | First | 2 | 420.7 / 428.6 | 80.8 / 76.0 | 604.4 / 583.9 | 0/24 |
| Stock SGLang DFlash2 | First | 4 | 656.6 / 667.4 | 79.8 / 91.0 | 754.6 / 740.4 | 0/24 |
| Stock SGLang DFlash2 | Restart | 1 | 239.7 / 240.3 | 93.1 / 70.3 | 534.0 / 532.4 | 0/24 |
| Stock SGLang DFlash2 | Restart | 2 | 399.9 / 378.6 | 77.2 / 112.8 | 620.9 / 655.8 | 0/24 |
| Stock SGLang DFlash2 | Restart | 4 | 653.0 / 615.4 | 85.8 / 94.8 | 739.8 / 801.1 | 0/24 |
| AX 0.8.0 DFlash2, short QSA | First | 1 | 243.3 / 257.6 | 65.1 / 42.7 | 525.9 / 496.7 | 0/24 |
| AX 0.8.0 DFlash2, short QSA | First | 2 | 418.9 / 427.1 | 71.1 / 55.4 | 593.0 / 583.9 | 0/24 |
| AX 0.8.0 DFlash2, short QSA | First | 4 | 662.6 / 690.7 | 90.3 / 115.2 | 744.9 / 722.3 | 0/24 |
| AX 0.8.0 DFlash2, short QSA | Restart | 1 | 232.4 / 242.0 | 65.9 / 54.0 | 550.6 / 528.8 | 0/24 |
| AX 0.8.0 DFlash2, short QSA | Restart | 2 | 401.0 / 428.9 | 104.2 / 65.7 | 619.2 / 590.9 | 0/24 |
| AX 0.8.0 DFlash2, short QSA | Restart | 4 | 644.4 / 678.5 | 130.3 / 83.4 | 771.6 / 721.1 | 0/24 |
| Stock vLLM MTP3 | First | 1 | 235.2 / 234.1 | 44.6 / 46.0 | 544.2 / 546.6 | 24/24 |
| Stock vLLM MTP3 | First | 2 | 377.6 / 375.2 | 90.4 / 110.6 | 667.6 / 671.6 | 3/24 |
| Stock vLLM MTP3 | First | 4 | 596.4 / 593.7 | 181.2 / 173.6 | 836.7 / 844.8 | 18/24 |
| Stock vLLM MTP3 | Restart | 1 | 235.0 / 238.2 | 47.9 / 33.5 | 544.5 / 537.1 | 24/24 |
| Stock vLLM MTP3 | Restart | 2 | 376.9 / 391.7 | 108.1 / 63.2 | 668.7 / 642.8 | 3/24 |
| Stock vLLM MTP3 | Restart | 4 | 595.4 / 613.9 | 178.0 / 187.4 | 842.3 / 812.1 | 18/24 |

AX's C4 throughput medians exceeded stock SGLang by 2.2% in the first
launch and 4.3% after restart. C4 mean request latency was lower with AX
in both comparisons. The median of the two pass p95 first-token latencies
was higher with AX (102.8 / 106.8 ms) than stock SGLang (85.4 / 90.3 ms).
The measured prompts contained 19–21 input tokens. Two launches on one
card give limited information about performance on other traffic. The C4
median fell 2.2% for AX and 4.2% for stock SGLang between launches,
comparable in magnitude to the difference between engines.

Both DFlash2 routes produced differing token sequences on all 24 prompts
when a pass was repeated within a launch at the same concurrency. Across
stock and AX at matching passes, just 2 of 288 prompt comparisons matched
all 128 IDs. vLLM MTP3 reproduced all 24 outputs at C1, 3/24 at C2 and
18/24 at C4 within each launch. Output parity with an autoregressive
reference remains unverified on this GPU. Different greedy continuations
can change draft acceptance and per-token execution time.

GPU telemetry during first-launch serving sampled up to 28,840 MiB for
both SGLang routes and 30,586 MiB for vLLM. Samples were four seconds
apart and may miss shorter peaks. SGLang logged draft acceptance during
decode. vLLM logged native MTP acceptance counters. The archive includes
the runtime logs, clock and power samples, per-request token IDs, timing
receipts, weight digests and launch arguments. Its filename is
`runpod-receipts.tar.gz` and its SHA-256 is
`4c4a8ac269d980ea4a562b0cecbc03be08b416463d47a221c186ff9fd5713267`.

## Reproduction

In the matching engine environment, set `TARGET` to the local NVFP4
checkpoint and `DRAFT` to the local DFlash2 checkpoint. Start one
server with the [RTX 5090 launcher](../../benchmarks/sglang/run_qwen4_5090.sh).
It accepts `stock`, `ax`, `vllm`, `vllm-dflash` or `trt`. In a second
terminal, run the client against the same port. Use a fresh receipt filename
for each launch. Select `bench-restart` for the second launch. The server
binds to loopback. Stop the benchmark server
before starting the next route.

```bash
bash benchmarks/sglang/run_qwen4_5090.sh stock

# In the client terminal
bash benchmarks/sglang/run_qwen4_5090.sh bench prompts.json stock-first.json
```

To generate the frozen input outside the timed run, use the same target
tokenizer and the prompt generator from the streaming client.

```bash
PYTHONPATH=benchmarks/sglang python -c \
  'import json, os; from bench_qwen4_dflash2 import generate_prompts; print(json.dumps(generate_prompts(os.environ["TARGET"])))' > prompts.json
```
