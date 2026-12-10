# MiniMax NVFP4 on Jetson Thor

Measured on 2026-12-10 on the two-host Thor test bench.

## What makes these comparisons meaningful

| Workload | Matched conditions | Readout |
|---|---|---|
| MiniMax-M2.7 NVFP4 text | One pinned NVIDIA checkpoint, one two-host PP2/TP1 replica, the same dedicated 10GbE QSFP lane and frozen token-ID prompts (four short and four with a longer context), greedy AR, 64 generated tokens | Pooled output tok/s and median time to first token (TTFT), at C1 and C4 |
| MiniMax-H3 NVFP4 text to video and audio | One pinned NVIDIA checkpoint, one Thor, 4 seconds, 480-pixel short edge, 12 fixed denoising steps, same prompts and seeds, with only the AX SRT plugin allowlist changing | Seconds to a completed clip, stream/dimension/duration checks and available shared memory |

The M2.7 arm uses SGLang 1.0.0 with the plugin disabled, the same image
with AX Engine 1.0.0 enabled, and vLLM 0.34.0 when a matching PP2 lane
can launch. TensorRT Edge-LLM gets a checkpoint/architecture probe.
An unsupported row is not a performance datapoint. Eager execution is a
controlled baseline, not a claim about the fastest settings each engine
could attain.

The [published NVIDIA M2.7 draft](https://huggingface.co/nvidia/MiniMax-M2.7-DFlash)
is a block-8 `DFlashDraftModel`, not DFlash2. Ordinary two-host PP2 in
[SGLang 1.0.0](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/speculative_hook.py)
does not support DFlash decode. Do not combine an unmatched TP run or
different drafter with the PP2 AR table.

The H3 arm measures diffusion, not token decoding. The NVIDIA H3 export
is T2VA-only and quantizes the denoiser, not the shared encoders and
decoders. AX's own `serve` wrapper selects the SRT language-model
server and has no diffusion dispatch. The closest comparable
configuration is **native SGLang Diffusion with the AX SRT plugin
allowed**, versus the same executable with the plugin disabled. This
checks compatibility and overhead of enabling the plugin. It does
not exercise AX's speculative text kernels or establish a diffusion
acceleration claim. A warm-up clip is excluded when comparing
subsequent matching clips.

## Pinned inputs

- [NVIDIA MiniMax-M2.7 NVFP4](https://huggingface.co/nvidia/MiniMax-M2.7-NVFP4/tree/e79701cb1f9dce8fe5395b9ed2b20170beebecde).
- [NVIDIA MiniMax-H3 NVFP4](https://huggingface.co/nvidia/MiniMax-H3-NVFP4/tree/b0f44f37fd76614f31270c0ba40944aab95340c5).
- SGLang image `lmsysorg/sglang:v1.0.0` at `sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97`.
- AX Engine source `1424426fccc173cb4790634fa91681e6b3bc1439`.
- vLLM 0.34.0 ARM64 wheel in the existing Thor test environment, backed by PyTorch 2.14.0 and base image `sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f`.
- Workloads are in [the benchmark client](../../benchmarks/sglang/bench_minimax_thor.py).
- [Prior QSFP measurements](../thor_v1_refresh/REPORT.md) validated the dedicated Ethernet socket path, not a speedup for either MiniMax model.

M2.7 prompt lengths were 19–31 and 403–426 tokens in the frozen receipt.
The same 15 published weight SHA-256 values were verified on the second
host before serving. Both Thor hosts reported 120 W mode and 122 GiB
of shared memory. The 140 GB snapshot is larger than one Thor's shared
memory, even before runtime allocations, so the performance unit here
is one two-host replica, not an average of independent per-host runs.
The request generator ran on rank 0, so client RTT
did not include the management network. Rank-to-rank transport used the
dedicated `mgbe0_0` 10GbE lane with NCCL sockets. This was not a bonded
four-lane or an RDMA experiment. Because there is no matched M2.7 run on
the management network, the rates cannot isolate a QSFP speedup.

All AR timed passes use seed 42, exactly 64 generated tokens, no prefix
caching, a 4,096-token context limit, and four request slots. They follow
the order C1, C4, C4, C1, after warming both concurrency levels. Stock and
AX use the same Triton attention, FlashInfer CUTLASS FP4 and MoE kernels,
512-token prefill chunks and BF16 KV cache, with CUDA graphs off. vLLM
uses the pinned 0.34.0 wheel under its own multiprocess executor and
eager mode, with a 4,096-token batch budget. The comparison row uses
an explicit BF16 KV cache and a 2 GiB cache budget per worker, which
resolved to 16,896 cache tokens. The automatic-FP8 run is separate.
The vLLM workers selected FlashInfer attention with startup autotuning
and the weight-only Marlin NVFP4 MoE path. The comparison holds the
served checkpoint, workload, topology and KV precision fixed without
requiring the engines' scheduling or kernels to be identical.

## Verified compatibility outcomes

| Check | Outcome |
|---|---|
| M2.7 NVFP4 on TensorRT Edge-LLM 0.12.1 (`23aa9e4`) | The installed checkpoint-direct registry rejected the exact target config's `minimax_m2` model type. No engine or inference speed. |
| Official H3 NVFP4 on stock SGLang Diffusion 1.0.0 | Server initialization failed. The NVIDIA package declares `MiniMaxH3ModularPipeline`, absent from the native pipeline registry and bundled Diffusers. No clips or latency. |
| Official H3 NVFP4 on the same Diffusion runner with the AX plugin allowlist set | Same initialization failure. No clips or latency. This does not establish that the SRT plugin ran inside the Diffusion worker. |
| Official H3 NVFP4 through `ax-engine-sglang serve` directly | The CLI rejected `--model-type diffusion`; it is a language-model entrypoint. |

Both H3 attempts ran on Thor-02 with the same complete, pinned NVIDIA
snapshot. They stopped before denoising. This is a package-format and
runner-compatibility result, **not** a GPU-memory or QSFP result.
The [official original H3 release](https://huggingface.co/MiniMaxAI/MiniMax-H3)
has a distinct native FL2VA layout; substituting it or a pruned third-party
quantization would not measure the pinned NVIDIA checkpoint.

## Cold startup observation

Stock SGLang reported weight-load times of 1,259 s on rank 0 and 1,793 s
on rank 1. The corresponding device-memory use for the weights was
64.59 and 65.47 GiB. The load phase included slow allocation of the
NVFP4 MoE layers. After both ranks loaded, the runtime still had to
initialize the KV cache and compile kernels on the first requests.
These figures describe this deployment's startup, not storage throughput
or steady-state inference performance.

The exploratory vLLM run with automatic KV selected FP8 E4M3 and
loaded both ranks, then spent several minutes committing the extensible
KV cache without reaching HTTP readiness. It was stopped to prioritize
the matched-BF16 test. The exploratory setting has no timing result,
and that startup observation does not establish an FP8 compatibility
failure. The BF16 test disables the extensible cache.

## M2.7 NVFP4 throughput and latency

| Route | C1 output tok/s | C4 output tok/s | C1 median TTFT | C4 median TTFT |
|---|---:|---:|---:|---:|
| Stock SGLang 1.0.0 | 6.44 | 33.92 | 559 ms | 659 ms |
| SGLang 1.0.0 + AX Engine 1.0.0 | 6.42 | 31.23 | 569 ms | 731 ms |
| vLLM 0.34.0 | 16.74 | 38.04 | 503 ms | 839 ms |
| TensorRT Edge-LLM 0.12.1 | — | — | — | — |

C1 and C4 mean one and four concurrent clients. Each rate pools the
matching timed passes on a single distributed replica. TTFT starts at
the local client and ends at the first nonempty streamed text. Startup,
model transfer, checksum verification and warm-up were excluded.

### Warmed pass spread

- Stock SGLang 1.0.0. C1 passes 6.45, 6.42 tok/s, C4 passes 33.68, 34.15 tok/s.
- SGLang 1.0.0 + AX Engine 1.0.0. C1 passes 6.32, 6.53 tok/s, C4 passes 30.90, 31.55 tok/s.
- vLLM 0.34.0. C1 passes 16.79, 16.70 tok/s, C4 passes 37.38, 38.72 tok/s.

### Median TTFT split by input length

| Route | Clients | 19–31 input tokens | 403–426 input tokens |
|---|---|---:|---:|
| Stock SGLang 1.0.0 | C1 | 344 ms | 753 ms |
| Stock SGLang 1.0.0 | C4 | 595 ms | 1051 ms |
| SGLang 1.0.0 + AX Engine 1.0.0 | C1 | 349 ms | 750 ms |
| SGLang 1.0.0 + AX Engine 1.0.0 | C4 | 589 ms | 1089 ms |
| vLLM 0.34.0 | C1 | 253 ms | 740 ms |
| vLLM 0.34.0 | C4 | 777 ms | 2066 ms |

### Greedy-prefix repeatability

- C1. AX matched stock on 16/16 streamed-text digests. Stock matched itself on 8/8 prompts and AX matched itself on 8/8.
- C4. AX matched stock on 8/16 streamed-text digests. Stock matched itself on 3/8 prompts and AX matched itself on 3/8.

This is a capped greedy-prefix check, not a quality evaluation.
Concurrent requests can form different decode batches even with
the same client schedule. Because the stock C4 run did not always
repeat its own outputs, these results do not attribute the mismatches
to AX or establish degraded response quality.

### Independent reverse-order confirmation

Both SGLang configurations were restarted and rerun with AX first, then
stock. Each again used C1, C4, C4, C1 after warm-up. The workload and
resolved engine parameters were held constant.

| Route | C1 output tok/s | C4 output tok/s | C1 median TTFT | C4 median TTFT |
|---|---:|---:|---:|---:|
| Stock SGLang 1.0.0 | 6.53 | 33.75 | 559 ms | 729 ms |
| SGLang 1.0.0 + AX Engine 1.0.0 | 6.49 | 33.51 | 560 ms | 749 ms |

- C1. AX throughput change relative to stock was -0.6%. AX matched 16/16 stock text digests. Repeat agreement within stock was 8/8 prompts, and within AX was 8/8.
- C4. AX throughput change relative to stock was -0.7%. AX matched 12/16 stock text digests. Repeat agreement within stock was 2/8 prompts, and within AX was 3/8.

These two boot orders are separate observations on the same hosts.
They do not identify the source of any speed difference, and the
capped outputs cannot establish end-to-end answer quality.

## What the measurement supports

For M2.7 on this PP2/TP1 workload, vLLM delivered 2.60× the initial
stock single-client throughput and 12.2% more aggregate throughput at
four clients. The trade-off was a higher four-client median TTFT, 839 ms
versus 659 ms in the initial stock run. For the longer prompts at four
clients, the medians were 2,066 ms for vLLM and 1,051 ms for stock.

AX showed no repeatable throughput gain with speculative decoding off.
The initial four-client gap was −7.9%, but reversing the boot order
reduced it to −0.7%. That result does not support a stable 8% regression.
Single-client text digests matched on all 32 paired requests across the
two boot orders. Four-client digests were not consistently repeatable
even within stock, and this workload does not score completed answers.

The five successful engine boots produced 160 timed requests. Launch
settings, per-pass receipts and the link checks are in the local `raw/`
output directory. Both test containers and the temporary QSFP IPv4
addresses were removed after the benchmark.
