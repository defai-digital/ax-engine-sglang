# Tendem DFlash2 serving on Jetson Thor

The December 2, 2026 UTC study used one NVIDIA Jetson Thor per server. Thor-01 and Thor-02 each ran the same 24 Tendem prompts with a common Qwen3.8-27B NVFP4 target. BF16 and NVFP4 in the results denote the drafter. The NVFP4 checkpoint packs its MLP weights and uses BF16 attention and selector weights. [RTX PRO 6000 study](../rtx_pro_6000_tendem/REPORT.md)

## Measured output throughput

Throughput is output tok/s. Parentheses give each pass wall time in seconds.

| Host | Engine | Drafter | 1 client | 4 clients |
|---|---|---|---:|---:|
| Thor-01 | Stock SGLang DFlash2, block 16 | BF16 | 38.12 (80.66, 80.49) | 94.63 (32.47, 32.46) |
| Thor-01 | TensorRT Edge-LLM DFlash2 | BF16 | 38.36 (80.06, 80.11) | 111.47 (27.56, 27.56) |
| Thor-01 | TensorRT Edge-LLM DFlash2 | NVFP4 | 41.15 (74.68, 74.63) | 120.84 (25.43, 25.41) |
| Thor-01 | Stock vLLM DFlash2 | BF16 | 36.65 (83.86, 83.75) | 96.66 (32.06, 31.50) |
| Thor-01 | AX tree 32, grouped tree 16 | BF16 | 52.06 (59.07, 58.96) | 140.20 (22.03, 21.80) |
| Thor-01 | AX tree 32, grouped tree 16 | NVFP4 | 61.50 (50.02, 49.88) | 148.30 (20.75, 20.68) |
| Thor-02 | Stock SGLang DFlash2, block 16 | BF16 | 38.68 (79.47, 79.35) | 95.47 (32.23, 32.13) |
| Thor-02 | TensorRT Edge-LLM DFlash2 | BF16 | 38.25 (80.29, 80.36) | 112.25 (27.37, 27.36) |
| Thor-02 | TensorRT Edge-LLM DFlash2 | NVFP4 | 40.22 (76.23, 76.54) | 114.56 (26.81, 26.82) |
| Thor-02 | Stock vLLM DFlash2 | BF16 | 36.30 (83.83, 85.44) | 98.71 (31.07, 31.17) |
| Thor-02 | AX tree 32, grouped tree 16 | BF16 | 52.45 (58.73, 58.41) | 139.65 (22.01, 21.99) |
| Thor-02 | AX tree 32, grouped tree 16 | NVFP4 | 62.06 (49.55, 49.45) | 149.43 (20.59, 20.53) |

For each AX drafter, all 96 timed completion hashes matched between the two hosts. Both drafters answered all four arithmetic prompts correctly at each client count on each host. The servers logged CUDA graph execution and width-eight replay. With NVFP4, AX logged `DFlash2DraftModel, quant=modelopt_fp4, quant_algo=NVFP4` on both hosts. The hash comparison measures repeatability on this workload.

The two vLLM four-client passes matched on 6 of 24 completions on Thor-01
and 24 of 24 on Thor-02. Its one-client passes matched on all 24 prompts on
both hosts.

| Same-host comparison | Thor-01, 1 / 4 clients | Thor-02, 1 / 4 clients |
|---|---:|---:|
| AX BF16 vs stock SGLang BF16 | +36.5% / +48.2% | +35.6% / +46.3% |
| AX BF16 vs stock vLLM BF16 | +42.0% / +45.0% | +44.5% / +41.5% |
| AX BF16 vs TensorRT Edge-LLM BF16 | +35.7% / +25.8% | +37.1% / +24.4% |
| AX NVFP4 vs TensorRT Edge-LLM NVFP4 | +49.5% / +22.7% | +54.3% / +30.4% |
| AX NVFP4 vs AX BF16 | +18.1% / +5.8% | +18.3% / +7.0% |

## Hardware and checkpoints

Both hosts used NVIDIA Thor SM110, 122 GiB of unified memory, the 120 W power mode, Jetson Linux R39.2.0 and driver 595.78. Each timed server used one host with four request slots and a 4,096-token context limit. The SGLang and AX image was `lmsysorg/sglang:v0.5.23-cu130` at digest `sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f`, with Python 3.12.16, PyTorch 2.14.1+cu130, FlashInfer 0.7.2 and Transformers 5.19.0. We built AX 0.7.0 from `64b2c57` with the native Tendem loader.

| Component | Revision |
|---|---|
| [RadixArk Qwen3.8-27B NVFP4 target](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4/tree/319f741cce68d7914884900c138a1fbb70a42f30) | `319f741cce68d7914884900c138a1fbb70a42f30` |
| [AutomatosX Tendem BF16 drafter](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2/tree/b5e582a9f6ed344f71398deb2aa2a9bd6bc709e4) | `b5e582a9f6ed344f71398deb2aa2a9bd6bc709e4` |
| [AutomatosX Tendem NVFP4 drafter](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4/tree/e63a4d218ed0d661250178a11f6cdb2b89acbf2f) | `e63a4d218ed0d661250178a11f6cdb2b89acbf2f` |

Both hosts verified SHA-256 for all three target shards, both drafter weights, the published token IDs, and the prompt metadata against the RTX study. The prompt receipt SHA-256 was `2b5502ab6516a5740c710a82c6f3a779c257b93b92b1ea61a280ed81bc6cd4e5`.

## Workload

The same client interleaved eight code, eight math and eight chat prompts per pass. It sent pre-tokenized prompts to the host's loopback `/v1/completions` endpoint with greedy decoding, seed 42 and `ignore_eos=true`. Each request had to produce exactly 128 completion tokens with a length finish and nonempty text. Four separate prompts warmed the server at each client count. Each launch then ran four passes in the order 1, 4, 4, 1. On each host, throughput at each concurrency divides 6,144 output tokens by the summed wall time of the two matching passes. The rate includes prefill, decoding, and HTTP overhead.

## Engine settings

AX and stock SGLang both used a 16-position draft block, Triton attention,
FlashInfer CUTLASS FP4 GEMMs, a 16,384-token KV pool, 512-token prefill chunks,
four request slots and no radix cache. AX used fused 32-node trees for one
request, 16-node trees for grouped requests, and width-eight Gated DeltaNet
replay for chain rounds. The launch selected lattice temperature 1.55. Stock
SGLang used the built-in DFlash2 chain.

The vLLM environment installed the published 0.34.0 arm64 wheel in the same
container, using PyTorch 2.14.0+cu130 and FlashInfer 0.7.3. Its launch used
`method=dflash`, 15 speculative tokens, `--language-model-only`, FP32
Mamba state, an 8,192-token batch budget and disabled prefix caching. The
first start exceeded the startup timeout while compiling FlashInfer kernels.
The first retry reused the compiled kernels and stalled while provisioning an
extensible KV cache. The measured retry used a fixed 12 GiB KV budget,
`--no-enable-extensible-kv-cache`, and `--gpu-memory-utilization 0.40`.

The NVIDIA engine tested on Jetson was TensorRT Edge-LLM 0.12.0 with
TensorRT 10.16.2.10. It used the published DFlash2 checkpoint with
`--max-batch-size 4`, `--max-input-len 512`, `--max-kv-cache-capacity 4096`
and `--enable-in-flight-batching`. Its DFlash2 chain used seven draft tokens
and eight verify positions with FP16 KV. Engine builds and graph capture
preceded timing. The endpoint rejected the `seed` field with HTTP 400, so
the timed runs used `bench_tendem.py --omit-request-seed` at temperature 0.
[NVIDIA Jetson support matrix](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/main/docs/source/user_guide/getting_started/support-matrix.md)

## Compatibility

Stock SGLang 0.5.23 rejected the NVFP4 Tendem drafter on both hosts. The
loader encountered a `[1024, 5120]` tensor for a `[1024, 2560]` parameter.
Stock vLLM 0.34.0 also rejected it on both hosts because
`layers.0.mlp.down_proj.input_scale` was missing from the instantiated
DFlash2 model.

TensorRT Edge-LLM served both Tendem drafters on both hosts. Its direct
builder identified the NVFP4 drafter as `quant=nvfp4`. The v0.7.1 wheel
installed on both hosts and passed the 16- and 32-node batched GPU kernel
checks on Thor-01, including padded slots and committed Gated DeltaNet state.

## Reproduce the AX launch

Point `TARGET`, `DRAFT` and `BF16_DRAFT` at the snapshots above. Install the AX plugin into the SGLang environment, then run the server and client in separate shells.

```bash
AX_CHAIN_WIDTH=8 AX_CHAIN_GRAPH_WIDTHS=8 AX_CHAIN_DRAFT_WIDTHS=8 \
AX_SSM_POSITIONS=8 AX_BTREE_NODES_BY_BATCH=2:16 \
python -m ax_engine_sglang.cli serve "$TARGET" \
  --speculative-algorithm FC1_DFLASH_TREE --speculative-draft-model-path "$DRAFT" \
  --speculative-num-draft-tokens 16 --served-model-name qwen --host 127.0.0.1 --port 30517 \
  --context-length 4096 --max-total-tokens 16384 --max-running-requests 4 \
  --cuda-graph-max-bs-decode 4 --mem-fraction-static 0.85 --disable-radix-cache \
  --chunked-prefill-size 512 --fp4-gemm-backend flashinfer_cutlass --random-seed 42
```

```bash
python benchmarks/sglang/bench_tendem.py "$BF16_DRAFT/receipts" passes.json
```
