# B200 NVFP4 high-concurrency comparison

Date: 2026-11-29. One RunPod instance with four NVIDIA B200 GPUs, one engine per GPU. SGLang 0.5.23, FlashInfer 0.7.2, Triton 3.8.0; vLLM 0.34.0rc1.dev1105+g2f170a0fe.precompiled with FlashInfer 0.7.4. The tested AX source was based on 5d19115 plus f9bdd81. All runs used seed 42.

## Method

Targets were Qwen3.8-27B NVFP4 and Qwen3.8-Flash-Next NVFP4. Each batch sent the same 64 prompts, `Write one factual sentence about the integer {i} and whether it is prime.` Each request produced exactly 128 tokens with greedy decoding and EOS ignored. Throughput is 8,192 output tokens divided by batch wall time, not the server's log rate. Every reported run passed all 64 requests and the output-length checks.

Flash Next used MTP3 (three steps, four draft tokens), 64 slots, 4,096 context, 262,144 KV tokens, 8,192-token prefill chunks, BF16 Mamba state, four states per path, prefill graphs, and FlashInfer autotune off. SGLang used the verified MTP drafter and disabled radix cache; vLLM disabled prefix caching. AX used its QSA pending-ring fix. Stock and AX used the native `flashinfer_trtllm` MoE backend.

The first batch at each concurrency was discarded when it included cold JIT. Values below are output tokens/second. For the principal comparison, three already-warm stock and AX batches were run at each concurrency and averaged. The vLLM baseline is the mean of two independently warmed batches at each concurrency.

## One paired warmed result

This table is one simultaneous three-run stock/AX comparison, not a pooled estimate across every experiment. vLLM is n=2; stock and AX are n=3.

| Target | Concurrency | Stock SGLang | AX Engine | vLLM | AX vs stock | AX vs vLLM |
|---|---:|---:|---:|---:|---:|---:|
| Flash Next NVFP4 | 32 | 2,474.30 | **2,682.64** | 1,971.94 | +8.42% | +36.04% |
| Flash Next NVFP4 | 64 | 4,381.39 | **4,527.86** | 3,292.33 | +3.34% | +37.53% |

The three stock runs were 2,453.08 / 2,490.54 / 2,479.28 at C32 and 4,349.21 / 4,394.11 / 4,400.84 at C64. AX runs were 2,767.80 / 2,669.47 / 2,610.65 at C32 and 4,476.98 / 4,639.30 / 4,467.31 at C64. vLLM's warmed C32 runs were 2,032.83 and 1,911.06; C64 runs were 3,314.08 and 3,270.57.

The earlier 27B comparison also passed every request check:

| Concurrency | Stock SGLang | AX Engine | vLLM |
|---|---:|---:|---:|
| 32 | 2,971.18 | **4,051.84** | 3,691.07 |
| 64, warmed mean | about 4,204 | **about 5,055** | 4,880.84 (fastest single run) |

Stock's three warmed C64 runs were 4,225.38 / 4,032.97 / 4,354.14; AX runs were 4,980.17 / 5,260.27 / 4,925.96.

## Variability and rejected experiments

This is a measured winning comparison, not evidence that AX wins every batch. A separate four-run confirmation at C32 averaged 2,661.26 for AX against 2,768.39 for stock (-3.87%); at C64 AX averaged 4,612.09 against 4,606.06 (+0.13%). Earlier individual C64 runs likewise crossed in both directions. C32 scheduling and run-to-run variance therefore remain material, and no universal performance claim is made.

MTP4 increased C64 tokens/verify from about 2.50 to 2.82 but reduced throughput to 4,126–4,128; it was rejected. MTP2 reached 4,724 at C64 but only 2,364–2,374 at C32, so it was not a common C32/C64 setting. `flashinfer_cutedsl` averaged 2,736.16 at C32 but 4,226.90 at C64 against stock's 4,467.48; it was not made a default. Full `flashinfer_cutlass` JIT was abandoned because it required 271 expensive compilation steps. No MTP or backend change is included in the principal result.

A stock C32 GPU trace put the two dominant NVFP4 MoE `bmm` kernel groups at 412.01 ms and 259.54 ms, about 24% of total recorded kernel time. GDN wide-vector kernels accounted for another 178.78 ms. These are the largest observed GPU-kernel optimization targets. The trace does not separately bound host-side QSA metadata work or GPU idle time.

## Operational notes

Initial local checkpoint copies were interrupted by a full root filesystem, leaving one truncated PLE shard. All shard sizes were checked before the reported runs. NVCC temporary space and `ninja` were required for first-time FlashInfer JIT. These startup failures were excluded from all throughput numbers. The final server processes were stopped before pod shutdown.
