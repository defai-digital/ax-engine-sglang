# Qwen4-35B-A3B NVFP4 on one RTX PRO 6000

The December 4, 2026 runs used one RTX PRO 6000 Blackwell Server Edition
(97,887 MiB), NVIDIA driver 595.112.07, TP1, a 2,048-token context cap, and
eight running slots. The target was `RadixArk/Qwen4-35B-A3B-NVFP4` at
`7d83fac3c8f038eebf69d6373e332853fb5001a7`. Both SGLang DFlash2 lanes used
`RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`.

SGLang used `cd1dc2840977f9a39c731442f09fcee9cabd2225`, the source packaged
in the amd64 `lmsysorg/sglang:qwen4` image at manifest
`sha256:1a2931d9cb1e2815cc08b05b9c92a83a0e319ccf9519514dc31ccb2affc8165f`,
installed on the pod with PyTorch 2.14.1+cu130. The stock vLLM packages
came from the amd64 `vllm/vllm-openai:qwen4` image at manifest
`sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae`,
source revision `f247de72ba79b767ef778ec3b8ae042f77f56c13`, with PyTorch
2.14.0+cu132. TensorRT-LLM was installed from its 1.4.0rc5 release wheel.

Each timed pass sent 24 short prompts through an OpenAI-compatible
completions endpoint using a fixed-size client pool. Requests used the
same token IDs and 128 greedy output tokens with EOS ignored. The client
first sent eight separate warmup prompts at the pass's concurrency. The
timed order was C1, C8, C8, C1, C1, C8. Rates are total output tokens
divided by client wall time, including prefill and HTTP. The prompt IDs
file SHA-256 was `6e99b0d1f3050aa36d54e2098cf926b89fe27cf08d7e8033675ab4afab1d9ed4`.

## Timed passes

End-to-end output tokens per second in pass order within each concurrency.

| Runtime and route | C1 passes | C8 passes |
|---|---|---|
| AX Engine DFlash2 | 227.16 / 226.98 / 233.25 | 619.87 / 781.21 / 673.60 |
| Stock SGLang DFlash2 | 224.57 / 232.17 / 229.42 | 717.68 / 698.04 / 684.35 |
| Stock SGLang AR | 158.49 / 158.19 / 162.38 | 839.46 / 844.05 / 820.66 |
| Stock vLLM AR | 146.27 / 146.88 / 147.20 | 757.51 / 759.93 / 764.64 |
| Stock vLLM MTP3 | 214.53 / 219.05 / 216.79 | 900.64 / 922.84 / 916.79 |

## Serving checks

The AX launch derived BF16 draft KV and allocated BF16 KV for the target
and drafter. The native DFlash2 worker reported width eight and captured
verify graphs for batch sizes one through eight. An explicit FP4 target
KV request failed before weight loading with an actionable startup error.

Within each of the three SGLang lanes, the full completion text hashes
changed for all 24 prompts between the first and subsequent passes at
each concurrency. The client requested temperature zero in every pass.
Exact output parity remains unverified.

The stock vLLM Qwen4 build accepted its native MTP draft and rejected
`method: dflash` with the RadixArk checkpoint before serving. Its
Qwen4 configuration permits native MTP and linear n-gram proposals.

TensorRT-LLM 1.4.0rc5 exited during model load with `KeyError: 'qwen4_moe'`
when serving the same checkpoint with its PyTorch backend and remote code
enabled. The failure occurred before the endpoint became ready.

## Reproduction

Use the model revisions above and serve on a local port with the served
model name `qwen`. The SGLang runs set `--mem-fraction-static 0.75`,
`--context-length 2048`, `--max-running-requests 8`,
`--cuda-graph-max-bs-decode 8`, `--random-seed 42`,
`--disable-radix-cache`, `--disable-flashinfer-autotune`,
`--disable-prefill-cuda-graph` and `--skip-server-warmup`. The stock runs
set `--kv-cache-dtype bf16`. The DFlash2 launches use the commands in the
[plugin guide](../../ax-engine-sglang/README.md#qwen4-35b-a3b-with-dflash2).

The vLLM launches set `--max-model-len 2048`, `--max-num-seqs 8`,
`--gpu-memory-utilization 0.75`, `--disable-prefix-caching`,
`--disable-flashinfer-autotune`, `--language-model-only` and
`--kv-cache-dtype auto`. They kept the runtime's default seed of zero
and default graph policy. The MTP run passed
`--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`.

```bash
python benchmarks/sglang/bench_qwen4_dflash2.py prompts.json passes.json \
  --tokenizer /path/to/the/target --url http://127.0.0.1:30000/v1/completions
```
