# H200: stock SGLang 1.0.0 vs AX Engine 1.0.0

Measured 2026-12-10 on one NVIDIA H200. These are development speed measurements, not a performance qualification.

## Configuration

- SGLang 1.0.0; ax-engine-sglang 1.0.0.
- Qwen3.8-27B NVFP4 with the DFlash2 drafter; no Tendem drafter.
- FA3 attention, Marlin FP4 GEMM, FP8-E4M3 KV cache.
- Two running slots, `mem_fraction_static=0.8`, 8,192 KV tokens, radix cache disabled.
- Ten published prompts, 128 greedy output tokens per request, C1/C2, four repeats. Each lane has warmups before three recorded C1 passes and one C2 pass.
- Raw per-request data and launch arguments remain on the pod at `/tmp/ax-v1-h200/results/speed-v1`.

## Throughput

C1 shows the median of three output-tokens/s measurements, with all three in parentheses. C2 has one 40-request measurement. The delta is against stock DFlash2 width eight (`stock8`), not against autoregressive decoding.

| Lane | C1 output tok/s | C2 output tok/s | Against stock8 C1 | Against stock8 C2 |
|---|---:|---:|---:|---:|
| Stock SGLang AR | 106.41 (106.41, 106.44, 105.87) | 199.14 | — | — |
| Stock SGLang DFlash2 8 (`stock8`) | 243.89 (240.41, 245.11, 243.89) | 383.77 | — | — |
| AX accepted-prefix replay 8 (`replay8`) | 233.27 (232.94, 233.27, 234.40) | 397.32 | −4.35% | +3.53% |
| AX tree 32 (`tree32`) | 255.11 (254.16, 255.11, 257.42) | 399.70 | +4.60% | +4.15% |

`tree32` used fused tree verification with `AX_SSM_POSITIONS=8`; its chain width is eight. The raw data records 4.59 tokens/verify at C1 and 3.52 at C2. `replay8` measured 3.41 and 3.45 respectively, so the C1 replay regression is not explained by a different checkpoint or quantization path: all lanes used the same target and drafter.

This is one server per lane. It does not establish statistical significance, exact-output parity, or speed on other GPUs/concurrency levels.
