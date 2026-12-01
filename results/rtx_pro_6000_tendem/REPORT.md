# Tendem DFlash2 serving on one RTX PRO 6000

On December 1, 2026, we tested four engines against the same Qwen3.8-27B NVFP4 target on one NVIDIA RTX PRO 6000 Blackwell Workstation Edition. BF16 and NVFP4 below describe the **drafter**. The quantized drafter stores the MLP weights in NVFP4 and retains BF16 attention and selector weights.

## Repeated server launches

Each repeated server used the same command, weights, settings, warm-up and client order as its first launch. The BF16 AX run reproduced all 96 output hashes across launches. Its throughput still changed substantially. Pooling uses total completed tokens divided by the sum of all pass durations. Each pooled cell below contains 12,288 tokens over four timed passes across two launches. The stock BF16 rows repeat the better-performing block size for SGLang and vLLM and the supported seven-token TensorRT-LLM launch.

| Engine and drafter | First, 1 / 4 clients | Repeat, 1 / 4 clients | Pooled, 1 / 4 clients |
|---|---:|---:|---:|
| AX, BF16, 32 single-request nodes and 16 grouped nodes | 54.97 / 140.27 | 42.34 / 108.78 | 47.84 / 122.53 |
| AX, NVFP4, 32 single-request nodes and 16 grouped nodes | 59.60 / 148.53 | 43.73 / 111.95 | 50.45 / 127.68 |
| Stock SGLang, BF16, block 16 | 50.61 / 103.01 | 32.92 / 80.33 | 39.90 / 90.27 |
| Stock vLLM, BF16, 15 speculative tokens | 57.97 / 126.04 | 38.83 / 92.19 | 46.51 / 106.49 |
| Stock TensorRT-LLM, BF16, 7 speculative tokens | 32.21 / 106.93 | 22.09 / 78.99 | 26.20 / 90.86 |

AX led all three stock engines on pooled BF16 throughput in this workload. BF16 AX led vLLM by 2.9% at one client and 15.1% at four on pooled throughput. At one client, vLLM won the first comparison and AX won the repeat. At four, AX won both. The pod showed substantial variation across launches. Two launches per engine do not establish a stable single-client advantage.

## Measured output throughput

Each cell is aggregate output tokens per second. The two pass durations in parentheses are seconds for 3,072 generated tokens apiece.

| Server and route | Drafter | 1 client | 4 clients |
|---|---|---:|---:|
| Stock SGLang DFlash2, block 16 | BF16 | 50.6 (60.06, 61.34) | 103.0 (29.83, 29.82) |
| Stock SGLang DFlash2, block 8 | BF16 | 35.1 (87.56, 87.46) | 92.8 (32.94, 33.27) |
| Stock vLLM DFlash2, 15 speculative tokens | BF16 | 58.0 (52.35, 53.65) | 126.0 (24.27, 24.48) |
| Stock vLLM DFlash2, 7 speculative tokens | BF16 | 43.7 (70.34, 70.36) | 113.4 (27.11, 27.05) |
| Stock TensorRT-LLM DFlash2, 7 speculative tokens | BF16 | 32.2 (94.63, 96.11) | 106.9 (28.54, 28.92) |
| SGLang + model-card loader, block 8 | NVFP4 | 37.1 (82.48, 83.21) | 94.9 (32.37, 32.40) |
| SGLang + model-card loader, block 16 | NVFP4 | 37.4 (80.57, 83.71) | 78.6 (38.97, 39.16) |
| AX 0.7.0, standard tree launch | BF16 | 52.6 (59.03, 57.68) | 98.1 (31.59, 31.02) |
| AX 0.7.0, standard tree launch and model-card loader | NVFP4 | 63.6 (48.48, 48.07) | 114.2 (27.03, 26.75) |
| AX, 32 single-request nodes and 16 nodes per grouped request | BF16 | 55.0 (55.94, 55.83) | 140.3 (21.89, 21.91) |
| AX, same tree settings and built-in draft loader | NVFP4 | 59.6 (51.82, 51.26) | 148.5 (20.64, 20.72) |
| AX, live-grid selection, 16 single-request nodes, 512-token prefill chunks | BF16 | 44.3 (68.72, 69.90) | 108.2 (28.49, 28.29) |
| AX, same live-grid selection | NVFP4 | 48.5 (61.95, 64.80) | 109.8 (27.86, 28.10) |

The first tuned launch used `AX_CHAIN_WIDTH=8 AX_CHAIN_GRAPH_WIDTHS=8 AX_CHAIN_DRAFT_WIDTHS=8 AX_SSM_POSITIONS=8 AX_BTREE_NODES_BY_BATCH=2:16`. AX enabled replay and batched trees for up to four requests. The BF16 launch captured a width-eight chain graph for batch sizes one through four. Both tuned servers answered four arithmetic questions correctly at both client counts. Each repeated all 24 single-client output hashes on the second pass. Compared with stock SGLang BF16, the first tuned BF16 and NVFP4 runs matched 0/24 and 2/24 full-text hashes respectively. The arithmetic checks establish basic function. This workload does not establish output parity or general task accuracy.

### Stock NVFP4 drafter compatibility

All three stock engines failed before the first timed request with the published NVFP4 drafter. The same target loaded in each engine with the BF16 drafter.

| Engine | Observed result with the NVFP4 drafter |
|---|---|
| SGLang | The loader allocated a `[1024, 2560]` parameter and encountered a `[1024, 5120]` checkpoint tensor. |
| vLLM | The DFlash2 down projection had no `layers.0.mlp.down_proj.input_scale` parameter. Passing `quantization=modelopt_fp4` explicitly for the draft also failed speculative-config validation. |
| TensorRT-LLM | Loading `model.layers.0.mlp.down_proj` failed with dimension 17,408 in the parameter and 8,704 in the checkpoint. |

The NVFP4 release ships a Python loader hook. In a separate SGLang DFlash2 run, adding `$DRAFT/draft_quant` to `PYTHONPATH` and setting `TENDEM_DRAFT_QUANT=1` enabled mixed-precision loading. The server reported 1.95 GB for the drafter. The table labels this user-supplied modification separately. [Published loader](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4/blob/e63a4d218ed0d661250178a11f6cdb2b89acbf2f/draft_quant/sitecustomize.py)

## Checkpoints and runtime

| Component | Revision |
|---|---|
| [RadixArk/Qwen3.8-27B-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4/tree/319f741cce68d7914884900c138a1fbb70a42f30) | `319f741cce68d7914884900c138a1fbb70a42f30` |
| [AutomatosX BF16 drafter](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2/tree/b5e582a9f6ed344f71398deb2aa2a9bd6bc709e4) | `b5e582a9f6ed344f71398deb2aa2a9bd6bc709e4` |
| [AutomatosX NVFP4 drafter](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4/tree/e63a4d218ed0d661250178a11f6cdb2b89acbf2f) | `e63a4d218ed0d661250178a11f6cdb2b89acbf2f` |

| Engine | Version | PyTorch | FlashInfer | Transformers |
|---|---|---|---|---|
| Stock SGLang | 0.5.23 | 2.14.1 | 0.7.2 | 5.19.0 |
| AX Engine for SGLang | 0.7.0 at `dc2d462` on SGLang 0.5.23 | 2.14.1 | 0.7.2 | 5.19.0 |
| Stock vLLM | 0.34.0 | 2.14.0 | 0.7.3 | 5.22.2 |
| Stock TensorRT-LLM | 1.4.0rc3, PyTorch backend | 2.14.0 | 0.7.2 | 5.5.4 |

The GPU had 97,887 MiB of memory and a 600 W power limit. The pod used driver 595.112.07, CUDA toolkit 13.2 and Python 3.12.3. Only one benchmark server used the GPU at a time. Five-second samples during the stock SGLang BF16 run showed SM clocks around 600 MHz at the 600 W power limit. Compare these rates within this pod.

## Workload

- Use the published holdout token IDs with thinking disabled. Interleave the first eight code, eight math and eight chat prompts in that order. The 24 prompts range from 24 to 141 input tokens. [Prompt IDs](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2/blob/b5e582a9f6ed344f71398deb2aa2a9bd6bc709e4/receipts/release-prompts.ids.json) · [Family labels](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2/blob/b5e582a9f6ed344f71398deb2aa2a9bd6bc709e4/receipts/release-prompts.meta.json)
- Send token IDs to the loopback OpenAI-compatible `/v1/completions` endpoint. Use greedy decoding, seed 42, `ignore_eos=true`, no streaming and 128 output tokens. Require 128 server-reported completion tokens, a length finish and nonempty text for every request.
- Warm each server with four separate prompts at concurrency one and four. Measure the same 24 prompts four times, with concurrency 1, 4, 4 and 1 in sequence. At each concurrency, divide 6,144 completed tokens by the sum of the two timed passes' wall times. The rate includes prefill, decode and HTTP overhead. It excludes model loading and warm-up.
- This measures short-output serving throughput. It gives two passes on a single launch per measured configuration. Task accuracy, long-context performance and sampled decoding require separate measurements.

## Verification

The plugin CPU suite ran 458 tests with seven skips and no failures. The lattice simulator passed all three scoring and tree construction checks. On the pod, the batched GPU kernels matched the one-request references at 16 and 32 nodes, including convolution, Gated-DeltaNet, padded slots and committed state. These are separate from the end-to-end arithmetic checks.

## Launch settings

Every engine used one GPU, four request slots, a 4,096-token context limit and disabled prefix reuse. The baseline SGLang and AX runs used a 16,384-token KV pool, static memory fraction 0.85, FlashInfer cuTe DSL FP4 GEMMs and decode graphs through batch size four. Stock SGLang used `DFLASH` with the plugin disabled. The original AX server used the standard `FC1_DFLASH_TREE` launcher with 16 draft positions and 32 tree nodes. The NVFP4 model card's loader hook was enabled for the original AX run. The candidate loads the same packed checkpoint through the AX plugin itself. Both loaders reported `DFlash2DraftModel, quant=modelopt_fp4, quant_algo=NVFP4` and 1.95 GB of drafter weights. The BF16 and NVFP4 drafter weight digests and all three target shard digests matched the published manifests.

vLLM used `method=dflash`, 7 or 15 speculative tokens, FP32 Mamba state, `--language-model-only`, 8,192 batched tokens and GPU memory utilization 0.85. Its automatic target KV cache dtype was FP8 E4M3. With automatic KV dtype, SGLang and AX allocated FP8 E4M3 target KV and BF16 drafter KV. These results compare the serving configurations customers could launch on the pod.

TensorRT-LLM used one MPI rank and `decoding_type: DFlash`, `max_draft_len: 7`, FP8 target KV, a 0.85 free-memory fraction for KV, an 8,192-token batch budget, and disabled KV block reuse. The runtime recognized the DFlash2 selector. The SM120 draft used `attention_backend: VANILLA` with FlashAttention 2.8.3.post2 built for this GPU and PyTorch. Building that dependency used CPU cores during the first AX replay measurements. The later calibration and final validation ran after the build finished.

## Optuna and validation

The repository has two Optuna tools. `optuna_spec.py` changes an adaptive draft-length policy on a running server. The tree's replay route requires static verify widths. `tune_tree_optuna.py` instead evaluates candidate tree shapes on recorded DFlash2 lattices. Its objective is accepted tokens per verification round at a fixed tree size. A separate timed server run measures the cost of verification and the resulting output throughput.

The live client supports `--calibration` for the separate 12-prompt set. For this study, the trace requests use zero-based positions 24 through 31 in each published prompt family. The throughput calibration requests use positions 16 through 19. Neither group overlaps the 24 comparison requests. To compare a trace with the fast launch, set `--baseline-temperature 1.55`. The study records the reference and emits the selected temperature explicitly, including when it is 1.0.

Optuna 5.1.0 ran two seeded TPE searches, 48 trials for each tree size. The traces yielded 459 complete verification rounds. Of these, 212 were in the tuning requests and 247 were in the held-out requests. Another 50 rounds ended before the trace had a full continuation. The metric is the geometric mean across prompt families of accepted tokens plus the target token per round, relative to the corresponding reference tree.

| Tree nodes | Best on tuning requests | Gain on tuning requests | Gain on held-out requests |
|---:|---|---:|---:|
| 16 | Temperature 1.332, branch penalty 0.0109, tail off, maximum two branches off the argmax | +1.45% | +0.83% |
| 32 | Temperature 1.326, branch penalty 0.343, tail on, uncapped branches | +1.10% | +1.57% |

The live grid used the BF16 drafter, prefill chunks of 512, grouped trees of 16 nodes and four passes per candidate over the 12 calibration prompts. The objective was one-client wall-clock throughput. Changes to tree scoring, kernels or cache dtype also had to retain at least 98% of the reference four-client calibration rate.

| Draft positions | Single-request nodes | 1 client, output tok/s | 4 clients, output tok/s |
|---:|---:|---:|---:|
| 16 | 16 | 53.23 | 115.21 |
| 16 | 32 | 45.58 | 113.69 |
| 16 | 64 | 33.56 | 103.81 |
| 8 | 16 | 41.47 | 102.14 |

The initial eight-position trial requested a private draft graph at its full block width. The plugin rejected that redundant configuration. Retrying with the main draft graph produced the eight-position result above.

The best 32-node trace policy transferred to the faster 16-node server at 44.04 / 111.23 output tok/s on calibration. The reference scored 53.23 / 115.21 on the same requests. The policy failed the throughput gate. A trace study at one size cannot predict serving throughput at another size.

On the 16-position, 16-node configuration, changing only the FP4 GEMM backend to FlashInfer CUTLASS measured 49.06 / 113.65 output tok/s. Setting `--kv-cache-dtype fp8_e4m3` explicitly measured 42.65 / 101.85. The memory-pool logs show that this changed the drafter KV from BF16 to FP8. The target already used FP8. Both alternatives passed all eight arithmetic requests. The faster reference used FlashInfer cuTe DSL and automatic KV dtype. On the 24 comparison prompts the live-grid selection then measured 44.32 / 108.21 with BF16 and 48.47 / 109.79 with NVFP4. Both launches passed all four arithmetic checks at each concurrency. The 12-prompt calibration ranking did not generalize to the comparison mix.

On the full 24-prompt BF16 workload, the 32-node Optuna policy measured 41.85 / 105.10 output tok/s at its training size with the original prefill setting. The 16-node policy measured 44.32 / 102.03 at its training size. Both runs passed the arithmetic checks.

With the original 32-node recipe, switching target and draft attention to Triton measured 42.01 / 110.37 on the full 24-prompt workload. The two one-client passes took 72.65 and 73.59 s. The four-client passes took 27.81 and 27.86 s.

### Reproduce the workload

Download the three revisions above and install the AX plugin into the SGLang environment. Set `TARGET`, `DRAFT` and `BF16_DRAFT` to the corresponding snapshot directories. This reproduces the first tuned AX launch. The client reads the published token IDs from the BF16 drafter for both checkpoints.

```bash
AX_CHAIN_WIDTH=8 AX_CHAIN_GRAPH_WIDTHS=8 AX_CHAIN_DRAFT_WIDTHS=8 \
AX_SSM_POSITIONS=8 AX_BTREE_NODES_BY_BATCH=2:16 \
python -m ax_engine_sglang.cli serve "$TARGET" \
  --speculative-algorithm FC1_DFLASH_TREE --speculative-draft-model-path "$DRAFT" \
  --speculative-num-draft-tokens 16 --served-model-name qwen --host 127.0.0.1 --port 30517 \
  --context-length 4096 --max-total-tokens 16384 --max-running-requests 4 \
  --cuda-graph-max-bs-decode 4 --mem-fraction-static 0.85 --disable-radix-cache \
  --fp4-gemm-backend flashinfer_cutedsl --random-seed 42
```

From a second shell, run the same client against each server.

```bash
python benchmarks/sglang/bench_tendem.py "$BF16_DRAFT/receipts" passes.json
```

To replay the offline study with the per-family traces, use the same reference temperature and seed.

```bash
python benchmarks/sglang/tune_tree_optuna.py c1-code.jsonl c1-math.jsonl c1-chat.jsonl \
  --nodes 32 --baseline-temperature 1.55 --trials 48 --seed 42 --out study.json
```
