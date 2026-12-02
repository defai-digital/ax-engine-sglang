# Tendem DFlash2 serving on B200, H200, and RTX 5090

We used one GPU per server on December 2, 2026 UTC, with the same Qwen3.8-27B NVFP4 target, published Tendem drafters and token IDs as the RTX PRO 6000 and Jetson Thor studies. BF16 and NVFP4 in the tables refer to the drafter. The packed NVFP4 checkpoint keeps BF16 attention and selector weights. [RTX PRO 6000 study](../rtx_pro_6000_tendem/REPORT.md) · [Jetson Thor study](../jetson_thor_tendem/REPORT.md)

## Checkpoints and workload

| Component | Revision |
|---|---|
| [RadixArk Qwen3.8-27B NVFP4 target](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4/tree/319f741cce68d7914884900c138a1fbb70a42f30) | `319f741cce68d7914884900c138a1fbb70a42f30` |
| [AutomatosX Tendem BF16 drafter](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2/tree/b5e582a9f6ed344f71398deb2aa2a9bd6bc709e4) | `b5e582a9f6ed344f71398deb2aa2a9bd6bc709e4` |
| [AutomatosX Tendem NVFP4 drafter](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4/tree/e63a4d218ed0d661250178a11f6cdb2b89acbf2f) | `e63a4d218ed0d661250178a11f6cdb2b89acbf2f` |

All three pods verified the three target shards, both draft weights and both prompt receipts against the RTX PRO 6000 digests. The client interleaved eight prompts from each family (code, math, and chat) and sent pre-tokenized IDs to the loopback completions endpoint. Every timed request had to return 128 tokens at temperature zero and seed 42 with `ignore_eos=true`, a length finish and nonempty text. Four separate prompts served as warm-up for each client count. We timed two passes per client count in the order 1, grouped, grouped, 1. Each reported rate divides 6,144 output tokens by the sum of the two wall times and includes prefill, decoding, and HTTP overhead.

## Measured output throughput

Values are output tok/s. Parentheses give the two pass durations in seconds. A row pools two timed passes per client count from one server launch.

### B200 results

| Engine | Drafter | 1 client | 4 clients |
|---|---|---:|---:|
| Stock SGLang | BF16 | 403.00 (7.67, 7.58) | 1081.74 (2.90, 2.78) |
| Stock TensorRT-LLM | BF16 | 324.53 (9.52, 9.41) | 649.66 (5.57, 3.89) |
| Stock vLLM | BF16 | 443.10 (6.94, 6.93) | 1204.44 (2.55, 2.55) |
| AX Engine | BF16 | 605.74 (5.08, 5.06) | 1493.64 (2.16, 1.96) |
| AX Engine | NVFP4 | 617.45 (4.99, 4.96) | 1551.86 (1.98, 1.98) |

### H200 results

| Engine | Drafter | 1 client | 4 clients |
|---|---|---:|---:|
| Stock SGLang | BF16 | 282.13 (10.94, 10.84) | 655.37 (4.62, 4.75) |
| Stock vLLM | BF16 | 288.06 (10.52, 10.81) | 672.14 (4.52, 4.62) |
| AX Engine | BF16 | 341.55 (9.05, 8.93) | 797.04 (3.86, 3.85) |
| AX Engine | NVFP4 | 349.47 (8.85, 8.74) | 816.35 (3.79, 3.74) |

### RTX 5090 results

| Engine | Drafter | 1 client | 2 clients |
|---|---|---:|---:|
| Stock SGLang | BF16 | 183.83 (16.75, 16.67) | 310.75 (9.92, 9.85) |
| Stock vLLM | BF16 | 170.05 (18.36, 17.77) | 263.48 (11.50, 11.82) |
| AX Engine | BF16 | 242.95 (12.68, 12.61) | 352.23 (8.77, 8.67) |
| AX Engine | NVFP4 | 246.99 (12.41, 12.46) | 382.51 (8.11, 7.95) |

## Hardware and software

| Pod | GPU | Memory | Power limit | Grouped clients |
|---|---|---:|---:|---:|
| B200 | NVIDIA B200, SM100 | 183,359 MiB | 1,000 W | 4 |
| H200 | NVIDIA H200, SM90 | 143,771 MiB | 700 W | 4 |
| RTX 5090 | NVIDIA GeForce RTX 5090, SM120 | 32,607 MiB | 575 W | 2 |

All three pods ran driver 595.112.07, CUDA toolkit 13.2, and Python 3.12.3. The RTX 5090 used two slots and smaller caches to fit the target and drafter on the 32 GB card. Within each pod, only one timed server used the GPU at a time.

| Engine | Version | PyTorch | FlashInfer | Transformers |
|---|---|---|---|---|
| Stock SGLang | 0.5.23 | 2.14.1 | 0.7.2 | 5.19.0 |
| AX Engine | 0.7.1 on SGLang 0.5.23 | 2.14.1 | 0.7.2 | 5.19.0 |
| Stock vLLM | 0.34.0 | 2.14.0 | 0.7.3 | 5.22.2 |
| Stock TensorRT-LLM | 1.4.0rc3, PyTorch backend | 2.14.0 | 0.7.2 | 5.5.4 |

## Run settings

Each server exposed a loopback completions endpoint with a 4,096-token context and a running-request limit equal to the grouped client count. Prefix or KV-block reuse was disabled. The target and drafters were loaded from local snapshots. The timed client is [bench_tendem.py](../../benchmarks/sglang/bench_tendem.py). Use `--clients 2` on the RTX 5090 and `--clients 4` on B200 and H200.

Stock SGLang used `--speculative-algorithm DFLASH`. AX used `FC1_DFLASH_TREE` with the DFlash2 lattice and width-eight chain settings:

```sh
export AX_TREE=1 AX_LATTICE=1 FC1_FUSED=1 FC1_TREE64=1 FC1_BRANCH_PILOT=1
export AX_CHAIN_WIDTH=8 AX_CHAIN_GRAPH_WIDTHS=8 AX_CHAIN_DRAFT_WIDTHS=8 AX_SSM_POSITIONS=8
```

The Blackwell AX launches used Gated DeltaNet replay, 32 nodes for single-request trees, and `AX_BTREE_NODES_BY_BATCH=2:16` for batched trees. `AX_BTREE=4` on B200 and `AX_BTREE=2` on RTX 5090 set the largest batch served by trees. H200 used a tree on single-request rounds and chains for grouped requests. The RTX 5090 and B200 SGLang launches selected `flashinfer_cutedsl`. The H200 stock target used Marlin, and AX used Humming 0.1.20 for those target linears. The SGLang and AX lanes used a 512-token prefill chunk and 16,384 KV tokens on B200 and H200. The RTX 5090 AX lanes used an 8,192-token KV pool with a 0.90 static memory fraction.

Stock vLLM used `method=dflash`, language-model-only mode, and FP32 Mamba cache. The speculative width was 15 on B200 and H200 and seven in the main RTX 5090 comparison. The target used FP8 KV storage. TensorRT-LLM used one MPI rank and `decoding_type: DFlash` with up to seven draft tokens. The FlashAttention 2.8.3.post2 build for the `VANILLA` draft backend used the C++20 compiler setting required by PyTorch 2.14. The pods installed matching optional FlashInfer prebuilt JIT packages during setup for some routes. [FlashInfer kernel packages](https://docs.flashinfer.ai/installation.html)

This benchmark measures short greedy completions at the tested client counts. Each throughput row is one server launch. The output hashes allow repeatability checks. The four arithmetic prompts at each client count are a serving smoke test.

## Configuration and startup findings

On B200, all four engines completed the BF16-drafter run. TensorRT-LLM completed it with `attention_backend: VANILLA`, a 2,048-token batch budget, autotuning disabled, and a 0.50 KV free-memory fraction. Its `TRTLLM` draft-backend attempt was stopped during autotuning. A `VANILLA` attempt at a 0.85 KV free-memory fraction ran out of memory during final executor warm-up. The measured TensorRT-LLM launch used 5.57 s and 3.89 s for its two four-client passes.

The stock SGLang draft loader compared a `[1024, 2560]` parameter to a `[1024, 5120]` checkpoint tensor with the mixed NVFP4 drafter. Stock vLLM's draft loader reported a missing `layers.0.mlp.down_proj.input_scale` parameter. On B200, TensorRT-LLM's NVFP4 draft load found sizes 17,408 and 8,704 in the down projection.

On H200, TensorRT-LLM selected a CUTLASS FP4 GEMM that rejected SM90 during target warm-up with the BF16 drafter. With the NVFP4 drafter, it reached the same down-projection shape mismatch as B200. AX's initial H200 launches with the default FA3 attention path failed during warm-up when FA3 indexed a missing custom verification mask. The retries used `--attention-backend triton` for the trees, `AX_CHAIN_ATTN=fa3` for chain rounds, Humming 0.1.20, and `--disable-flashinfer-autotune`.

On RTX 5090, stock SGLang's width-16 launch ran out of KV budget. The measured retry used a draft block of eight, 256-token prefill chunks, a 4,096-token KV pool, and a 0.95 static memory fraction. The separate width-16 retry with native ReplaySSM failed argument validation because this model family was outside SGLang's `--language-model-only` allowlist.

The measured RTX 5090 vLLM launch used a fixed 5.5 GiB KV cache and a 1,024-token batch budget. Its logs showed two active requests at once. A separate 15-token launch with a 4 GiB KV cache measured 185.67 tok/s at one client and 185.04 tok/s at two clients, with one active request and one queued during grouped passes. The initial 1.25 GiB cache failed the startup check for a 4,096-token context.

Both TensorRT-LLM RTX 5090 configurations exhausted GPU memory during model loading. A retry for each drafter with the multimodal encoder disabled, one weight-loading worker, one HTTP frontend, a 1,024-token batch budget and a 0.45 KV free-memory fraction still had only 1.33 GiB free for a 2.37 GiB allocation.

## H200 follow-up

At one and four clients H200 reached 57% and 53% of the B200 AX NVFP4-drafter rate. The BF16-drafter stock baselines also slowed down. H200 reached 70% and 61% of B200 with SGLang and 65% and 56% with vLLM. Across active samples with at least 90% GPU utilization, both GPUs held their reported SM clocks (1,980 MHz on H200 and 1,965 MHz on B200) with no active clock-event flags. These samples give no evidence of clock throttling during those intervals.

H200 has 4.8 TB/s of memory bandwidth and uses 16-bit activations with the packed FP4 weights via Humming or Marlin for these linears. B200 has up to 8 TB/s and runs native FP4 GEMMs. The serving routes also differed. On the NVFP4-drafter runs, the first 1,000 rounds included 359 chain rounds on H200 and 342 batched tree rounds on B200. These measurements show the hardware and serving-policy differences together. [NVIDIA HGX specifications](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components) · [H200 GEMM profile](../h200_humming/REPORT.md)

The measured H200 runs used Triton for tree verification. The FA3 launch failed in three places.

1. SGLang's dummy DFlash verify input omits the custom mask, which the FA3 tree planner indexes. AX supplies the runner's preallocated warm-up mask. Live requests build their own tree masks.
2. FA3's FP8 tree suffix pass expects key and value scale rows for every node. SGLang passed one row per request. AX expands the existing layer scales to the suffix batch size.
3. The FA3 drafter inherited the target's top-k 2 mode. Draft graph replay takes the linear DFlash path and provides no tree mask. AX keeps the FA3 draft backend at top-k 1.

### Same-pod validation and four-client tuning

A second H200 used the same SHA-256-verified checkpoints and prompt files, driver 595.112.07, CUDA toolkit 13.2, SGLang 0.5.23, and Humming 0.1.20. The published `ax-engine-sglang` 0.7.2 wheel reproduced the target warm-up crash. With the warm-up fix applied, the next launch failed the FA3 suffix `k_descale` shape check. Fixing the scales exposed the missing mask during draft graph replay. With all three changes, one FA3 server per drafter completed two timed passes at each client count with FlashInfer autotuning enabled.

The target and drafter used FP8 E4M3 and BF16 KV storage, respectively, in every row. The Triton runs used `--disable-flashinfer-autotune`, `AX_CHAIN_ATTN=fa3`, four slots, 512-token prefill chunks, and a 16,384-token cache. All measured launches passed the four arithmetic questions at each client count.

| Tree and chain settings | Drafter | Launches | 1 client | 4 clients |
|---|---|---:|---:|---:|
| FA3 trees and grouped chains, repaired | BF16 | 1 | 343.21 | 796.30 |
| FA3 trees and grouped chains, repaired | NVFP4 | 1 | 349.82 | 811.27 |
| Triton trees and grouped chains | BF16 | 1 | 343.82 | 809.48 |
| Triton trees and grouped chains | NVFP4 | 2 | 351.00 | 800.71 |
| Triton trees, 16 nodes per grouped request | BF16 | 1 | 339.79 | 860.02 |
| Triton trees, 16 nodes per grouped request | NVFP4 | 2 | 350.51 | 873.92 |
| Triton trees, 16 nodes per grouped request, GDN replay | NVFP4 | 1 | 359.75 | 867.97 |

Output tok/s across the interleaved code, math, and chat prompts, pooled by elapsed time. The BF16 four-client change from 809.48 to 860.02 tok/s (+6.2%) comes from one launch per setting. The NVFP4 runs measured 798.64 and 802.79 tok/s with grouped chains and 879.56 and 868.34 tok/s with 16-node batched trees (+9.1% pooled). The FA3 and Triton rows also differ in autotuning and the draft backend.

For this workload and four slots, set `AX_BTREE=4 AX_BTREE_NODES_BY_BATCH=2:16` and keep `FC1_TREE_N=32`. With the Triton settings above, the target keeps a 32-node tree at one request and verifies a 16-node tree for each request in batches of two through four. In the first NVFP4 batched run, the first 1,000 rounds contained 331 batched trees and zero chain rounds. The 16- and 32-node GPU tests matched the one-request kernels, including convolution, Gated DeltaNet verification and committed state. The single-client comparison varies across launches, and Humming's split-K reduction changes output hashes between passes. [Earlier H200 concurrency sweep](../h200_tree_replay/REPORT.md)

To reproduce the tuned lane, point `TARGET` and `DRAFTER` at the pinned snapshots above and use
the package and Humming build described in the [Hopper setup](../../ax-engine-sglang/README.md#humming-on-hopper).

```sh
AX_TREE=1 AX_LATTICE=1 FC1_FUSED=1 FC1_TREE64=1 FC1_BRANCH_PILOT=1 FC1_TREE_N=32 \
AX_CHAIN_WIDTH=8 AX_CHAIN_GRAPH_WIDTHS=8 AX_CHAIN_DRAFT_WIDTHS=8 AX_SSM_POSITIONS=8 \
AX_CHAIN_ATTN=fa3 AX_BTREE=4 AX_BTREE_NODES_BY_BATCH=2:16 AX_NVFP4_HUMMING=1 \
ax-engine-sglang serve "$TARGET" --speculative-algorithm FC1_DFLASH_TREE \
  --speculative-draft-model-path "$DRAFTER" --speculative-num-draft-tokens 16 \
  --attention-backend triton --disable-flashinfer-autotune --fp4-gemm-backend marlin \
  --chunked-prefill-size 512 --context-length 4096 --max-total-tokens 16384 \
  --max-running-requests 4 --cuda-graph-max-bs-decode 4 --mem-fraction-static 0.85 \
  --disable-radix-cache --random-seed 42 --served-model-name qwen --host 127.0.0.1 --port 30517
```

With the server running, set `RECEIPTS` to the directory containing the
[prompt IDs and family labels](../rtx_pro_6000_tendem/REPORT.md#workload).

```sh
python benchmarks/sglang/bench_tendem.py "$RECEIPTS" passes.json --clients 4
```

## Output repeatability

Each measured AX launch returned the expected answer on all four arithmetic prompts at each client count.

Full-text hashes matched between the two passes as follows. Grouped means four clients on B200 and H200 and two on the RTX 5090.

| GPU | Engine | Drafter | 1 client | Grouped |
|---|---|---|---:|---:|
| B200 | AX Engine | BF16 | 24/24 | 4/24 |
| B200 | AX Engine | NVFP4 | 24/24 | 24/24 |
| B200 | Stock TensorRT-LLM | BF16 | 24/24 | 3/24 |
| B200 | Stock SGLang | BF16 | 24/24 | 4/24 |
| B200 | Stock vLLM | BF16 | 24/24 | 4/24 |
| H200 | Stock SGLang | BF16 | 24/24 | 18/24 |
| H200 | AX Engine | BF16 | 5/24 | 4/24 |
| H200 | AX Engine | NVFP4 | 8/24 | 9/24 |
| H200 | Stock vLLM | BF16 | 8/24 | 5/24 |
| RTX 5090 | AX Engine | BF16 | 24/24 | 24/24 |
| RTX 5090 | AX Engine | NVFP4 | 24/24 | 24/24 |
| RTX 5090 | Stock SGLang | BF16 | 24/24 | 12/24 |
| RTX 5090 | Stock vLLM, 15 draft tokens | BF16 | 24/24 | 24/24 |
| RTX 5090 | Stock vLLM, 7 draft tokens | BF16 | 24/24 | 19/24 |
