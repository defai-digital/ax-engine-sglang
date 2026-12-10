# SGLang 1.0.0 vs. AX Engine 1.0.0 on Jetson Thor

Measured on December 10, 2026. Both sides used the same SGLang 1.0.0
container, GPU and checkpoints. The stock lanes disabled plugins.
The same-draft-width comparisons below isolate the AX routes from the
gain of enabling native speculative decoding in the first place.

## Throughput

Aggregate output tokens/s, pooled across the two timed passes per
concurrency, with one server launch per route. Timed requests include
prefill, decode and local HTTP. Concurrency is the client-side limit.
Model load, graph capture at startup and explicit warm-up are excluded.

| Route | C1 | C2 | C4 | C8 |
|---|---:|---:|---:|---:|
| Stock SGLang AR | 13.68 | 26.53 | 42.63 | 61.43 |
| Stock SGLang DFlash2, block 8 | 30.61 | 51.89 | 81.24 | 114.76 |
| AX GDN replay, DFlash2 block 8 | 32.37 | 56.49 | 91.48 | 139.96 |
| Stock SGLang DFlash2, block 16 | 31.81 | 51.04 | 68.41 | 86.75 |
| AX 32-node tree, DFlash2 block 16 | 41.89 | 67.25 | 108.26 | 150.51 |

The fastest stock and AX configurations in this sweep were:

- C1: AX 32-node tree, DFlash2 block 16 at 41.89 tokens/s, +31.7% vs. Stock SGLang DFlash2, block 16 at 31.81 tokens/s.

- C8: AX 32-node tree, DFlash2 block 16 at 150.51 tokens/s, +31.1% vs. Stock SGLang DFlash2, block 8 at 114.76 tokens/s.

## Matched comparisons

Each cell reports AX throughput change against the same-width stock
lane and the number of completed outputs that matched token for token.
Repeats reuse the same ten inputs, so these counts are not independent
prompts or exact-output qualification.

| AX route / matched stock route | C1 | C2 | C4 | C8 |
|---|---:|---:|---:|---:|
| AX GDN replay, DFlash2 block 8 / Stock SGLang DFlash2, block 8 | +5.7%, 20/20 exact | +8.9%, 20/20 exact | +12.6%, 20/20 exact | +22.0%, 18/20 exact |
| AX 32-node tree, DFlash2 block 16 / Stock SGLang DFlash2, block 16 | +31.7%, 2/20 exact | +31.8%, 2/20 exact | +58.2%, 2/20 exact | +73.5%, 2/20 exact |

## End-to-end request latency

Seconds, p50 / p95, pooled across the timed passes at each concurrency.
The endpoint is non-streaming, so this is not time to first token.

| Route | C1 | C2 | C4 | C8 |
|---|---:|---:|---:|---:|
| Stock SGLang AR | 9.28 / 10.08 | 9.53 / 10.26 | 9.87 / 10.66 | 11.34 / 11.34 |
| Stock SGLang DFlash2, block 8 | 4.38 / 6.63 | 5.08 / 7.43 | 5.70 / 8.02 | 7.07 / 10.99 |
| AX GDN replay, DFlash2 block 8 | 4.14 / 6.26 | 4.68 / 6.77 | 5.08 / 7.14 | 5.44 / 8.86 |
| Stock SGLang DFlash2, block 16 | 3.86 / 6.25 | 4.44 / 7.29 | 6.11 / 9.97 | 9.02 / 12.31 |
| AX 32-node tree, DFlash2 block 16 | 2.78 / 5.29 | 3.25 / 6.43 | 4.18 / 7.74 | 5.49 / 8.48 |

## Startup state allocation

The width-eight stock route logged 10.12 GB of intermediate
SSM snapshots. AX replay logged 0.00 GB of those snapshots
and about 0.055 GB of replay ring buffers at the same eight slots.
These are individual allocator-reported startup buffers, not peak whole-server memory.

## Configuration

- GPU: NVIDIA Jetson Thor, SM110, 120 W power mode, driver 595.78.
- Runtime: SGLang 1.0.0, AX Engine for SGLang 1.0.0, PyTorch 2.14.1+cu130, FlashInfer 0.7.4.
- AX source: `8a69f3b7a12a35d5310c761b0f80595a242cefe4`. The image digest and installed-version checks are in the raw bundle.
- Target: `RadixArk/Qwen3.8-27B-NVFP4`. Drafter: `incoai/Qwen3.8-27B-DFlash2`.
- One GPU and one server at a time, eight request slots, 4,096-token context, 8,192 KV-cache token slots,
  512-token prefill chunks, BF16 KV cache, Triton attention and FlashInfer CUTLASS NVFP4 GEMMs.
- Greedy non-streaming generation, 128 output tokens per request, server seed 42. Radix caching and FlashInfer autotune were off.
  Native DFlash2 and AX used a one-slot admission threshold.
- The AX tree was configured for 32 nodes and 16 draft positions. The SM110 launch also derived batched trees and GDN replay for chain rounds.
- Ten frozen prompts, 23–2,266 tokens, sent at concurrency 1 → 2 → 4 → 8 → 8 → 4 → 2 → 1.
  Prompt SHA-256: `e2b5edfeb7a18b4b01c2a67501a6659fe06eeb3ff2f98e95ef3cd957e17a7fe0`.

This is a one-host measurement for this checkpoint pair and launch. It is
not a cross-hardware average or a benchmark of every AX launch default.
The [published measurement data](../../docs/reports/data/2026-12-10-sglang-v1-thor/throughput.json)
includes per-pass throughput, matched token counts and tokens per
verification. Exact launches, effective server settings, model metadata
hashes, output IDs, timings and the benchmark driver remain in the local run's
`raw/` directory.

[SGLang 1.0.0 release](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) · [Frozen prompt asset](https://github.com/defai-digital/ax-engine-sglang/releases/download/v0.4.0/parity-expanded-ids.json)
