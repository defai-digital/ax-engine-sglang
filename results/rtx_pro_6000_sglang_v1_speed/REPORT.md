# RTX PRO 6000: stock SGLang 1.0.0 vs AX Engine 1.0.0

Measured 2026-12-10 on one NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120). These are development speed measurements, not a performance qualification.

## Configuration

- SGLang 1.0.0; ax-engine-sglang 1.0.0.
- Qwen3.8-27B NVFP4 with the DFlash2 drafter; no Tendem drafter.
- FlashInfer attention, FlashInfer CuteDSL FP4 GEMM, FP8-E4M3 KV cache.
- Two running slots, `mem_fraction_static=0.8`, 8,192 KV tokens, radix cache disabled.
- Ten published prompts, 128 greedy output tokens per request, C1/C2, four repeats. Each lane has warmups before three recorded C1 passes and one C2 pass.
- Raw per-request data and launch arguments remain on the pod at `/tmp/ax-v1-pro6000/results/speed-v1`.

## Throughput

C1 shows the median of three output-tokens/s measurements, with all three in parentheses. C2 has one 40-request measurement. The delta is against stock DFlash2 width eight (`stock8`), not against autoregressive decoding.

| Lane | C1 output tok/s | C2 output tok/s | Against stock8 C1 | Against stock8 C2 |
|---|---:|---:|---:|---:|
| Stock SGLang AR | 71.21 (70.69, 71.21, 71.35) | 131.79 | — | — |
| Stock SGLang DFlash2 8 (`stock8`) | 141.78 (141.06, 141.78, 142.68) | 267.78 | — | — |
| AX accepted-prefix replay 8 (`replay8`) | 152.15 (151.09, 152.15, 152.69) | 288.48 | +7.31% | +7.73% |
| AX tree 32 (`tree32`) | 169.50 (167.43, 169.50, 170.20) | 299.60 | +19.55% | +11.88% |

The launch defaults enabled replay for the tree server's chain rounds (`enable_linear_replayssm_spec=True`). The tree recorded 4.13 tokens/verify at C1 and 4.36 at C2. `replay8` recorded 3.03 and 3.37 respectively. All lanes used the same target, drafter and backend family; no Tendem checkpoint or separate quantization path was involved.

This is one server per lane. It does not establish statistical significance, exact-output parity, or speed on other GPUs/concurrency levels.
