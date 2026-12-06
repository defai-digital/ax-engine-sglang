# Jetson Thor · Qwen4-35B-A3B NVFP4 · stock engines and AX Engine

## What is compared

The baseline uses the RadixArk Qwen4-35B-A3B NVFP4 target at
`7d83fac3c8f038eebf69d6373e332853fb5001a7`. DFlash2 lanes use the
RadixArk drafter at `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`.
The prompts are the fixed token-ID screening set from the
[Thor HC study](../qwen4_thor_stable_hc/REPORT.md#serving-comparison),
including eight distinct warmups and 24 measured requests per pass.
The SHA-256 of the normalized prompt list is
`94078eb49520a2bb7b66d2fdbeed81c6a64ff071bf4ac018e1ebc58253b635e3`.

Both Thor hosts use SM110, aarch64, driver 595.78, and the 120 W power
mode. Host is recorded per row. The two hosts are not pooled, and a
stock-engine comparison uses the AX receipt from the same host.

The serving measurement is output tokens over client wall time. A
complete pass checks 24 requests and exactly 128 greedy generated
tokens per request, with EOS ignored. Differences in decoding algorithm,
quantized kernel, response schema, and tokenizer behavior are recorded
with each engine. Reported throughput does not establish token parity.

## Stock SGLang DFlash2

Thor-02 ran upstream SGLang `0.5.24.dev1+gcd1dc28`, PyTorch
`2.14.1+cu130` and FlashInfer 0.7.4 in the same pinned aarch64 image as
the AX runs. This is a direct SGLang launch with no AX plugins. The
checked `/server_info` fields were identical to the earlier AX native
launch. Both use width-four DFlash2, FlashInfer CUTLASS MoE, four slots,
BF16 KV, and the matching prefill and verify graphs. The native and
non-atomic AX paths remain distinct rows.

| Clients | Stock output tok/s, pass 1 / 2 | Stock median | Stock p95 TTFT (ms) | Stock exact repeats |
|---:|---:|---:|---:|---:|
| 1 | 56.80 / 58.85 | 57.82 | 193.77 | 1/24 |
| 2 | 92.06 / 95.11 | 93.59 | 258.19 | 0/24 |
| 4 | 141.95 / 132.35 | 137.15 | 289.70 | 0/24 |

AX native was +4.6%, −0.2%, and +1.1% at one, two, and four clients
against the stock launch. AX non-atomic was +3.0%, +2.2%, and +4.7%.
There was one server launch per route on this host. Since the
generated trajectories and accepted lengths differ, these are serving
differences and do not measure the direct cost of an HC kernel.
[Stock SGLang verified summary](../../docs/reports/data/2026-12-06-qwen4-thor-engines/sglang.json)

```bash
QWEN4_BENCH_PROFILE=thor TARGET="$TARGET" DRAFT="$DRAFT" \
  bash benchmarks/sglang/run_qwen4_5090.sh stock-matched
# In another terminal, using the same port
QWEN4_BENCH_PROFILE=thor \
  bash benchmarks/sglang/run_qwen4_5090.sh bench workloads/screen.json stock.json
```

## Stock vLLM MTP3

Thor-01 ran official vLLM `0.1.dev26393+gf247de72b` with the Python OpenAI
frontend, PyTorch `2.14.0+cu132`, and FlashInfer 0.7.6. The image digest was
`sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67`.
The same RadixArk target loaded with built-in MTP3, index sharing and
the Jetson-recommended Marlin linear path and disk PLE offload.
The stock MoE dispatcher selected Marlin W4A16 on SM110. This kept the
NVFP4 weights but used BF16 activations, unlike the SGLang CUTLASS path.
KV dtype was `auto` with the BF16 model. No prefix cache was enabled.
All 144 timed sequences contained exactly 128 returned token IDs.

| Clients | vLLM output tok/s, pass 1 / 2 | vLLM median | Pass p95 TTFT (ms) | Exact repeats |
|---:|---:|---:|---:|---:|
| 1 | 50.79 / 54.87 | 52.83 | 221.62 / 222.89 | 3/24 |
| 2 | 85.72 / 85.80 | 85.76 | 305.03 / 297.79 | 2/24 |
| 4 | 136.82 / 141.69 | 139.26 | 404.30 / 416.52 | 1/24 |

On Thor-01, AX non-atomic was +13.4%, +11.9%, and +4.3% at one, two,
and four clients. At four clients AX native was 5.9% below vLLM.
The runtimes use different speculative decoders and quantized kernels.
[vLLM verified summary](../../docs/reports/data/2026-12-06-qwen4-thor-engines/vllm.json) ·
[Jetson AI Lab Qwen4 recipe](https://www.jetson-ai-lab.com/models/qwen4-35b-a3b/)

```bash
docker run --rm --runtime=nvidia --ipc=host --network=host \
  -v "$TARGET:/model:ro" -e HF_HUB_OFFLINE=1 -e VLLM_USE_RUST_FRONTEND=0 \
  -e OMP_NUM_THREADS=4 -e MAX_JOBS=4 --entrypoint vllm \
  vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67 \
  serve /model --host 127.0.0.1 --port 32996 --served-model-name qwen \
  --trust-remote-code --tensor-parallel-size 1 --max-model-len 1792 \
  --max-num-seqs 4 --gpu-memory-utilization 0.60 --disable-prefix-caching \
  --disable-flashinfer-autotune --language-model-only --kv-cache-dtype auto \
  --kernel-config.linear_backend marlin --engram-config '{"disk_offload":true}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

## Stock SGLang AR control

Thor-01 also ran stock SGLang without a drafter, with the same CUTLASS
backend, 8,192-token KV capacity, four slots and 1,792-token context.
The first launch was refused before timing because AR defaults captured
batch sizes 1, 2 and 4. The valid launch explicitly captured 1, 2, 3 and
4, like the DFlash2 test.

| Clients | AR output tok/s, pass 1 / 2 | AR median | p95 TTFT (ms) | Exact repeats |
|---:|---:|---:|---:|---:|
| 1 | 38.01 / 37.67 | 37.84 | 153.17 | 1/24 |
| 2 | 65.94 / 66.39 | 66.17 | 245.98 | 0/24 |
| 4 | 112.36 / 112.35 | 112.35 | 316.54 | 2/24 |

Both early and late C1-to-C4 comparisons matched 0/24 sequences.
The same seven prompts disagreed at the first generated token in both
pairings. This control shows that Qwen4 can drift without the drafter,
but its poor same-load repeatability makes it unsuitable as a golden
output. [Stock AR verified summary](../../docs/reports/data/2026-12-06-qwen4-thor-engines/sglang-ar.json)

## TensorRT Edge-LLM DFlash2

Thor-02 built NVIDIA TensorRT Edge-LLM v0.12.1 from its released source
(`23aa9e4da4a549f15cf0357e0ab1b1d26071132e`) with TensorRT 10.16.2.10
and CUDA 13.2.78. The Jetson AGX Thor image was L4T R39.2.0
(JetPack 7.2-b187). The unmodified runner built the target, draft and
vision engines directly from the same NVFP4 target and DFlash2
checkpoints, and served the text-only test through its stock
OpenAI-compatible HTTP endpoint.

The released runtime rejected width four because the DFlash2 proposal
count has to equal the published drafter's block size minus one.
The timed lane used the checkpoint's width eight, seven proposals,
and linear DFlash2 without DDTree. Edge uses FP16 KV, with a
2,048-token capacity per slot and four in-flight slots, compared with
BF16 KV and an 8,192-token total cap in the SGLang study.

The client sent the same pretokenized IDs, checked each prompt token
count against the server usage, required 128 generated tokens with
`finish_reason=length`, and waited for the SSE end marker.
Edge-LLM v0.12.1 exposes neither output token IDs nor a seed field
on this endpoint. No token repeatability or token-based TTFT is
claimed for this lane. [NVIDIA Qwen4 DFlash2 documentation](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/examples/speculative-decoding.html)

| Clients | Edge-LLM output tok/s, pass 1 / 2 | Median | Exact returned text |
|---:|---:|---:|---:|
| 1 | 56.35 / 56.03 | 56.19 | 24/24 |
| 2 | 90.57 / 90.43 | 90.50 | 24/24 |
| 4 | 137.10 / 137.00 | 137.05 | 24/24 |

The text column compares decoded strings from the first and second
pass at each concurrency. It is not a token-ID check. All 144 timed
requests passed the length and stream checks, for 18,432 output tokens
in total. AX non-atomic on the same host was +6.0%, +5.7%, and +4.7%
at one, two, and four clients. [Edge-LLM verified summary](../../docs/reports/data/2026-12-06-qwen4-thor-engines/edge.json)

The native `trtedge` launch was equivalent to the command below.
The client set `reuse_context=false` on each request.

```bash
spec=$(printf '{"method":"dflash","model":"%s","num_speculative_tokens":7,"draft_top_k":1,"verify_tokens":8}' "$DRAFT")
trtedge serve "$TARGET" --host 127.0.0.1 --port 32987 --served-model-name qwen \
  --cache-dir "$ENGINE_CACHE" --max-input-len 1792 --max-kv-cache-capacity 2048 \
  --max-batch-size 4 --enable-in-flight-batching --max-spec-draft-tokens 8 \
  --max-spec-verify-tokens 8 --speculative-config "$spec"
```
