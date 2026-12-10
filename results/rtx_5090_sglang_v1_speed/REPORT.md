# RTX 5090: SGLang 1.0.0 measurement record

Measured 2026-12-10 on one 32 GB NVIDIA GeForce RTX 5090. This report separates the completed autoregressive measurement from the speculative lanes that could not start. It is not a performance or compatibility qualification.

## Configuration and method

- SGLang 1.0.0; the AX lanes would use ax-engine-sglang 1.0.0.
- Qwen3.8-27B NVFP4 with the DFlash2 drafter for speculative launches.
- Ten published prompts, 128 greedy output tokens per request, C1/C2.
- C1 reports the median of three recorded passes after warmup; C2 has one pass.
- Raw measurement records remain on the test pod at `/tmp/ax-v1-rtx5090/results/speed-v1` and are not reproduced in this repository.

## Throughput

| Lane | C1 output tok/s | C2 output tok/s | Status |
|---|---:|---:|---|
| Stock SGLang AR | 76.36 (76.20, 76.44, 76.36) | 133.35 | Measured |
| Stock DFlash2 block 4 (`stock4`) | — | — | Unmeasured: startup failed |
| AX speculative routes | — | — | Not measured |

The `stock4` launch was attempted with `--mem-fraction-static` 0.8 and 0.9, eager prefill, and one request slot. None started successfully. The final failure was:

```text
ValueError: Loaded weights leave no GPU memory for the KV cache under --mem-fraction-static=...
```

No throughput or speedup is calculated for `stock4`, and no AX-versus-stock speculative comparison is claimed. A missing rate is not zero throughput, and these failed launches are not passing tests. Per the test scope, stock block 8 was not attempted on this 32 GB card.
