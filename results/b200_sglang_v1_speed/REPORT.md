# Stock SGLang 1.0.0 vs AX Engine 1.0.0 on B200

Measured on 2026-12-10 on one RunPod NVIDIA B200 (SM100, 183,359 MiB)
with Qwen3.8-27B NVFP4. At eight concurrent clients, AX GDN replay measured
**1,367.87 output tok/s (+20.87% vs. stock DFlash2 block 8)**. The AX
32-node tree measured **1,376.28 tok/s (+35.37% vs. stock block 16)**.

## AX startup compatibility

Both AX routes failed with the default SM100 GDN prefill graph. Its capture
path called `HybridReqToTokenPool.mamba2_layer_cache`, which SGLang 1.0.0
no longer exposes. Neither attempt produced a speed result. The measured
AX lanes kept the same release wheel and used `AX_GDN_PREFILL_GRAPH=0`. This disables
the incompatible AX option, not SGLang's entire prefill CUDA graph.

## Throughput and latency

C1–C8 are concurrent HTTP clients. Each throughput value is total output
tokens divided by the combined wall time of the two timed passes. C1 covers
20 requests per route and each of C2/C4/C8 covers 80. Latency is elapsed time
for a complete non-streaming request, pooled across both C8 passes.

| Route | C1 | C2 | C4 | C8 | C8 p50 / p95 (s) |
|---|---:|---:|---:|---:|---:|
| Stock SGLang AR | 139.65 | 260.50 | 519.48 | 926.10 | 1.117 / 1.236 |
| Stock DFlash2 block 8 | 299.24 | 501.93 | 752.21 | 1,131.65 | 0.788 / 1.369 |
| Stock DFlash2 block 16 | 284.85 | 475.91 | 757.15 | 1,016.70 | 0.934 / 1.484 |
| AX GDN replay, block 8 | 311.16 | 550.56 | 888.31 | 1,367.87 | 0.687 / 1.123 |
| AX 32-node tree, draft block 16 | 350.58 | 534.06 | 924.69 | 1,376.28 | 0.669 / 1.057 |

| Throughput change | C1 | C2 | C4 | C8 |
|---|---:|---:|---:|---:|
| AX replay vs. stock block 8 | +3.98% | +9.69% | +18.09% | +20.87% |
| AX tree vs. stock block 16 | +23.08% | +12.22% | +22.13% | +35.37% |
| AX tree vs. stock block 8 | +17.16% | +6.40% | +22.93% | +21.62% |

Stock and AX replay share block 8. Stock block 16 and the AX tree share
16 draft positions, while the AX tree uses a 32-node verification budget
and width-eight chain rounds. AX also selects FlashInfer for GDN prefill
and sets `min_free_slots_delay=1`. Stock keeps its native settings for these
options. This compares complete serving routes and uses one server launch
per route. It does not establish statistical significance, answer quality,
token-for-token parity or performance on other models or GPUs. The tree
server logged a refused post-warm-up `/freeze_gc` request before it began
serving. All timed generation requests completed.

## Configuration and reproduction

- SGLang `1.0.0` from PyPI, AX Engine `1.0.0` from the GitHub release wheel.
  The wheel's packaged AX files matched tag `v1.0.0` at
  `37c60a392cdfe295285029b3ee837c2599ca2894`.
- Linux x86-64, Python 3.12.3, PyTorch 2.14.1 (CUDA 13.0),
  FlashInfer 0.7.4, NVIDIA driver 595.112.13, and a 1,000 W GPU power limit.
  CUDA JIT used the system CUDA 13.2 toolkit.
- Target `RadixArk/Qwen3.8-27B-NVFP4` at
  `319f741cce68d7914884900c138a1fbb70a42f30`. Drafter
  `incoai/Qwen3.8-27B-DFlash2` at
  `015e795645c74b1a0eeef3b570031fb62e769bc5`.
  Weight files were checked against the pinned revisions' SHA-256 digests.
- FlashInfer dense attention, FlashInfer CUTLASS NVFP4 GEMMs, FP8-E4M3 KV cache,
  eight request slots, 16,384 KV tokens, 4,096-token context limit, 512-token
  prefill chunks, static memory fraction 0.8. Radix cache and FlashInfer
  autotune were disabled.
- Ten frozen token-ID prompts, 128 greedy output tokens, ignored EOS,
  server seed 42. Each route ran alone, with warm-up before timed passes at
  C1 → C2 → C4 → C8 → C8 → C4 → C2 → C1. Each C1 pass ran the ten prompts
  once and each concurrent pass ran the list four times. Timing covers local
  HTTP, prefill and decode, and excludes startup and warm-up.

On a B200 with the versions above, install the release wheel and check out
`v1.0.0` for the benchmark script. Set `target` and `draft` to the pinned
local checkpoint directories and download the frozen prompt file. The
wrapper sets the override in each AX server's environment because the
harness clears inherited `AX_*` variables.

```bash
python -m pip install 'sglang==1.0.0' ./ax_engine_sglang-1.0.0-py3-none-any.whl

CUDA_HOME=/usr/local/cuda CUDA_VISIBLE_DEVICES=0 MAX_JOBS=8 \
python - \
  --target "$target" --draft "$draft" --input-ids parity-expanded-ids.json \
  --out results/b200_sglang_v1_speed/raw \
  --lanes ar stock8 stock16 replay8 tree32 \
  --attention-backend flashinfer --fp4-gemm-backend flashinfer_cutlass \
  --kv-cache-dtype fp8_e4m3 --slots 8 --kv-tokens 16384 --context-length 4096 \
  --mem-fraction-static 0.8 --output-tokens 128 --concurrency 2 4 8 8 4 2 --repeat 4 <<'PY'
import sys

sys.path.insert(0, "benchmarks/sglang")
import bench_27b_nvfp4 as bench

original_config = bench.launch_config

def launch_config(args, lane):
    command, flags, algorithm = original_config(args, lane)
    if flags["SGLANG_PLUGINS"] == "ax-engine":
        flags.update({'AX_GDN_PREFILL_GRAPH': '0'})
    return command, flags, algorithm

bench.launch_config = launch_config
bench.main()
PY
```

[Per-pass data, launch arguments and checksums](../../docs/reports/data/2026-12-10-b200-sglang-v1/throughput.json) · [AX Engine release wheel](https://github.com/defai-digital/ax-engine-sglang/releases/tag/v1.0.0) · [SGLang release](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) · [Frozen prompt file](https://github.com/defai-digital/ax-engine-sglang/releases/download/v0.4.0/parity-expanded-ids.json)
