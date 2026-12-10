# Qwen4-35B-A3B NVFP4 native MTP3 on B200

Measured on 2026-12-10 on one NVIDIA B200 (SM100, 183,359 MiB) with driver
595.112.13. All three routes used the same target checkpoint, its native
MTP head and three draft steps. No route used an external drafter or
DFlash2.

| Native MTP3 route | C1 tok/s | C4 tok/s | C1 p95 TTFT (ms) | C4 p95 TTFT (ms) |
|---|---:|---:|---:|---:|
| Stock SGLang MTP3 | 454.76 | 1,110.43 | 61.9 | 109.1 |
| AX native MTP3 profile (dev) | 461.22 | 1,118.33 | 55.3 | 105.2 |
| Stock vLLM MTP3 | 567.53 | 1,248.06 | 39.0 | 92.6 |

![Single-B200 Qwen4 native MTP3 throughput at C1 and C4 for stock SGLang, AX Engine and stock vLLM.](../../docs/figures/b200-qwen4-mtp3-throughput.svg)

![Single-B200 Qwen4 native MTP3 p95 time to first token on the same work.](../../docs/figures/b200-qwen4-mtp3-ttft.svg)

vLLM was 23.05% faster than AX at C1 and 11.60% faster at C4 (24.80%
and 12.39% faster than stock SGLang), with lower p95 TTFT at both client
counts. The two runtimes keep their own native kernels and graph
implementations. This is a serving comparison, not a kernel ablation.

AX was +1.42% at C1 and +0.71% at C4 relative to stock SGLang. The two
routes used the same SGLang MTP worker and resolved options. The AX profile
adds compatibility, and these single-launch measurements do not establish
a speed gain for AX. Full output token sequences matched on 48/48 AX versus
stock requests at C1 and 43/48 at C4. The data do not qualify exact outputs.
H200 was not tested in this run.

## Configuration

- Checkpoint `RadixArk/Qwen4-35B-A3B-NVFP4` at
  `7d83fac3c8f038eebf69d6373e332853fb5001a7`. All 11 shards passed SHA-256
  verification against the pinned revision. The checkpoint's own MTP head
  was used unchanged.
- Stock SGLang and the AX development checkout use `0.5.24.dev1+gcd1dc28`
  (source `cd1dc2840977f9a39c731442f09fcee9cabd2225`) from the Qwen4
  day-zero image (`sha256:1a2931d9cb1e2815cc08b05b9c92a83a0e319ccf9519514dc31ccb2affc8165f`).
  The source was installed without Rust extensions on Python 3.12.3 with
  PyTorch 2.14.1+cu130 and FlashInfer 0.7.4.
- The AX development profile is `AX_QWEN4_MTP3=1` with the plugin active.
  It keeps SGLang's native MTP, does not load AX DFlash2 or tree patches,
  and is not part of the previously released AX v1.0.0 wheel.
- vLLM used the day-zero image packages at digest
  `sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae`,
  `0.1.dev26393+gf247de72b` on Python 3.14.8 with PyTorch 2.14.0+cu132
  and FlashInfer 0.7.6. Native MTP index sharing was enabled.
- TP1, server seed and request seed 42, BF16 KV and compute dtype,
  four active request slots, 1,792-token context, prefix caching and
  FlashInfer autotuning disabled. Each engine ran alone on the GPU.
- Each lane used one warmed server and four timed passes at C1 → C4 → C4
  → C1, each with 24 fixed token-ID prompts and 128 greedy output tokens,
  ignoring EOS. Each timed pass followed eight warm-up requests. Throughput
  is the median of two end-to-end streaming passes per client count. TTFT
  uses the first output-token event and pools 48 requests per client count.
  Startup, graph capture and warm-up are excluded.
- SGLang and AX reported three steps and active draft acceptance. The receipt
  includes each route's speculative metrics. SGLang's recent acceptance
  gauge and vLLM's per-pass counters are not the same statistic.

## Reproduce

In separate environments, install the two recorded Qwen4 builds. In the
SGLang environment, install this AX checkout with `--no-deps` to keep the
pinned Qwen4 runtime. SGLang 1.0.0 is not used for this comparison. An
extracted vLLM image needs Python to process its site-packages `.pth` files,
including the CuTe DSL path, and `ninja` for warm-up compilation.

```bash
"$sglang_python" -m pip install --no-deps ./ax-engine-sglang
"$sglang_python" benchmarks/sglang/qwen4_optuna_prompts.py "$checkpoint" /tmp/qwen4-mtp3-prompts
python benchmarks/sglang/bench_qwen4_mtp3.py \
  --target "$checkpoint" --prompts /tmp/qwen4-mtp3-prompts/screen.json \
  --out results/qwen4_b200_mtp3/raw \
  --sglang-python "$sglang_python" --vllm-python "$vllm_python"
```

The measurement receipt contains the launch commands, prompt and weight
checksums, per-pass throughput, latency, repeatability and the AX-versus-stock
output-token comparison. [Measurement receipt](../../docs/reports/data/2026-12-10-qwen4-b200-mtp3/throughput.json)
· [Separate DFlash2 chart](../qwen4_b200_h200_v083/REPORT.md#dflash2-results)
