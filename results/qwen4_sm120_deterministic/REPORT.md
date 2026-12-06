# Qwen4 NVFP4 deterministic serving on SM120

This follow-up separates a repeatable batch-shape effect from run-to-run
noise and checks a serving route that needs no activation substitution.
It builds on the [128/752-row prefill trace](../qwen4_pro6000_hc_vram/REPORT.md#layer-zero-interventions-in-the-752-token-prefill).

## Frozen operators

The layer-zero GDN projection inputs, output and BF16 weights were
captured from the 128-row singleton and the 752-row group with the
attention HC read substituted. For the FFN HC, the capture also includes
the actual incoming residual after both preceding substitutions. The
worker kept the actual grouping, request order and fresh prefixes.

A fresh Python process, without a model worker, checks that the canary
rows and weights are bitwise identical before replaying them with
the real companions, cloned input, all-zero companions, repeated
canary rows and canary rows moved to the end. The tensor comparison
uses both numeric differences and byte hashes. The latter distinguishes
signed zeros and can verify that a standalone replay reproduced the
live activation.

| GDN projection replay · unequal canary elements out of 262,144 | RTX 5090 | RTX PRO 6000 |
|---|---:|---:|
| Native BF16 | 121,716 | 123,005 |
| FP32 projection rounded back to BF16 | 95 | 92 |
| SGLang batch-invariant matmul | 0 | 0 |

The native `F.linear` replay matched the live solo and grouped outputs
bit for bit on both cards, regardless of companion content or canary
position. Every replay was bitwise repeatable with the same shape.
The batch-invariant matmul matched itself across shapes, but its
singleton differed from the native BF16 singleton.

On both cards the incoming FFN HC residual and the normalized rows
matched bit for bit after the two upstream substitutions. The live FFN
HC read still differed. The standalone eager formula showed a difference
starting in its down projection, but it did not bitwise reproduce the
live compiled mixer. On RTX 5090, substituting the invariant GEMM for
both linears in that standalone formula made its intermediates and
final output equal across all tested shapes and canary placements.
These checks do not identify a specific CUDA kernel tactic.
See [PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html#batched-computations-or-slice-computations)
for why deterministic inputs alone do not ensure that different shapes
use the same floating-point reduction.
[RTX 5090 operator receipt](../../docs/reports/data/2026-12-06-qwen4-sm120-deterministic/rtx5090-operator.json) ·
[RTX PRO 6000 operator receipt](../../docs/reports/data/2026-12-06-qwen4-sm120-deterministic/pro6000-operator.json)

## Serving configuration

The pinned SGLang revision is `cd1dc2840977f9a39c731442f09fcee9cabd2225`
with PyTorch 2.14.1+cu130, FlashInfer 0.7.4, RadixArk
Qwen4-35B-A3B NVFP4 and the RadixArk DFlash2 drafter with width four.
We use one CUDA GPU, TP/PP/DP of one, a context cap of 1,792, 8,192
KV tokens, BF16 KV, four running slots and FlashInfer CUTLASS MoE.
All runs disable radix caching and FlashInfer autotuning. Eager and
graph launches differ in the configured prefill and decode graphs.
The static memory fractions were 0.75 on RTX PRO 6000 and 0.94 on
RTX 5090 with the same fixed KV token cap.

The upstream deterministic switch alone selected FlashInfer's
graph-safe QSA Top-K branch and failed on the first prefill on RTX PRO
6000. Its `top_k_ragged_transform` reported that no supported kernel
could run the request on SM120. `AX_QSA_STABLE_TOPK=1` replaced that
selector with AX's existing stable tensor fallback. It returns block
indices rather than changing QSA scores or attention arithmetic.
The launcher now supplies this fallback automatically for explicitly
requested deterministic mode on a recognized, single-GPU SM120
Qwen4 NVFP4 MoE launch. An explicit environment value still wins.
Fast serving defaults are unchanged.

agy, Kimi Code, Claude Code and Muse reviewed the isolation design
and automatic-launch guard. The rollout checks distinguish the
automatic and explicit selector settings, and report token parity
separately from logit equality.

Under the explicit-selector diagnostic, the 128-row singleton and
752-row group chose token 271 in all four mirrored forwards on both
GPUs. All captured boundaries and the full canary logits were bitwise
equal within each device with no substitution. The canary's full
logit hash also happened to match between these two cards, which is
not a cross-GPU guarantee. The subsequent 16-token test on PRO 6000
matched all 24 prompts between C1 and C4, both within AR and DFlash2
and across the two routes. DFlash2's log showed accepted draft tokens.
All rollout comparisons are within each device and relative to its
deterministic AR, not the default fast AR route.
[RTX 5090 first-token receipt](../../docs/reports/data/2026-12-06-qwen4-sm120-deterministic/rtx5090-first-token.json) ·
[RTX PRO 6000 first-token receipt](../../docs/reports/data/2026-12-06-qwen4-sm120-deterministic/pro6000-first-token.json) ·
[RTX PRO 6000 16-token parity gate](../../docs/reports/data/2026-12-06-qwen4-sm120-deterministic/pro6000-rollouts-16.json)

### Full rollout with the automatic selector

The launcher selected the stable QSA fallback automatically with no
explicit HC override. Each route served the same 24 prompts and 128
greedy output tokens, in the pass order C1, C4, C4, C1. Each cell pairs
the number of full-sequence matches against the first deterministic AR
pass with the median of two passes at that client count.

![Deterministic AR and AX DFlash2 throughput at one and four clients on RTX 5090 and RTX PRO 6000, with eager and CUDA graph execution.](../../docs/figures/sm120-qwen4-deterministic-throughput.svg)

| GPU and execution | Route | C1 exact / tok/s | C4 exact / tok/s |
|---|---|---:|---:|
| RTX 5090 · eager | AR | 24/24 · 12.4 | 24/24 · 44.5 |
| RTX 5090 · eager | AX DFlash2 | 24/24 · 25.7 | 24/24 · 88.2 |
| RTX 5090 · graphs | AR | 24/24 · 99.4 | 24/24 · 327.5 |
| RTX 5090 · graphs | AX DFlash2 | 24/24 · 171.3 | 24/24 · 531.2 |
| RTX PRO 6000 · eager | AR | 24/24 · 22.5 | 24/24 · 87.0 |
| RTX PRO 6000 · eager | AX DFlash2 | 24/24 · 46.3 | 24/24 · 170.0 |
| RTX PRO 6000 · graphs | AR | 24/24 · 92.7 | 24/24 · 321.1 |
| RTX PRO 6000 · graphs | AX DFlash2 | 24/24 · 177.1 | 24/24 · 533.8 |

All 32 pass hashes matched across GPUs, execution modes, client counts
and routes for this workload. On PRO 6000 the first 16 tokens also
matched the prior explicit-selector tests, across fresh launches and
without requiring the opt-in HC patch. The graph launches used full
decode graphs and breakable prefill buckets of 32, 64, 128 and 256 rows.
Larger prefills could stay eager. The logs confirm replay in both
routes. At C4, graph DFlash2 was 62% to 66% faster than graph AR.
This establishes token parity for the tested runs, not bitwise logits
throughout decoding or a general cross-GPU guarantee. These timings
compare deterministic routes, not the default stock engines.
[RTX 5090 eager receipt](../../docs/reports/data/2026-12-06-qwen4-sm120-deterministic/rtx5090-rollouts-128.json) ·
[RTX 5090 CUDA graph receipt](../../docs/reports/data/2026-12-06-qwen4-sm120-deterministic/rtx5090-rollouts-128-graphs.json) ·
[RTX PRO 6000 eager receipt](../../docs/reports/data/2026-12-06-qwen4-sm120-deterministic/pro6000-rollouts-128.json) ·
[RTX PRO 6000 CUDA graph receipt](../../docs/reports/data/2026-12-06-qwen4-sm120-deterministic/pro6000-rollouts-128-graphs.json)

### Cost of deterministic execution on RTX PRO 6000

A separate graph run on this card removed
`--enable-deterministic-inference` and kept the same model, runtime,
graph settings, cache policy and workload. This compares the whole
deterministic configuration against ordinary AX execution, not just the
cost of the QSA selector.

| Route | C1 fast / deterministic (tok/s) | C4 fast / deterministic (tok/s) |
|---|---:|---:|
| AR | 142.9 / 92.7 | 449.2 / 321.1 |
| AX DFlash2 | 240.5 / 177.1 | 631.1 / 533.8 |

With deterministic mode disabled, neither C4 AR pass matched the first
C1 AR pass on any of the 24 full sequences, and the second C1 AR pass
matched only 2/24. With it enabled, all passed. Deterministic DFlash2
was 15.4% below fast DFlash2 at C4, but remained above fast AR at both
client counts. No vLLM or TensorRT-LLM baseline was rerun here.
[RTX PRO 6000 fast-path control](../../docs/reports/data/2026-12-06-qwen4-sm120-deterministic/pro6000-rollouts-128-fast.json)

## Reproduce

Capture the tensors with the [existing worker and client setup](../qwen4_pro6000_hc_vram/REPORT.md#reproduce-the-boundary-probe),
adding `AX_PREFILL_BOUNDARY_REPLAY=/absolute/path/to/empty-directory`
to the worker environment. Then replay in a fresh CUDA process in the
same pinned environment.

```bash
python benchmarks/sglang/replay_qwen4_prefill_ops.py "$CAPTURES" --sglang-invariant-mm
```

For the serving run, with the required SGLang version and the AX plugin
installed, use the same target and flags for AR and DFlash2. There is
no activation capture in these runs.

```bash
AX_ALLOW_UNTESTED_SGLANG=1 ax-engine-sglang serve "$TARGET" \
  --host 127.0.0.1 --port 32990 --served-model-name qwen --trust-remote-code \
  --tp-size 1 --max-running-requests 4 --context-length 1792 --max-total-tokens 8192 \
  --mem-fraction-static "$FRACTION" --kv-cache-dtype bf16 --random-seed 42 \
  --moe-runner-backend flashinfer_cutlass --disable-radix-cache \
  --disable-flashinfer-autotune --skip-server-warmup \
  --disable-prefill-cuda-graph --disable-decode-cuda-graph \
  --enable-deterministic-inference
```

For DFlash2 add `--speculative-algorithm DFLASH`,
`--speculative-draft-model-path "$DRAFT"`, `--speculative-dflash-block-size 4`
and `--speculative-use-block-verification`. Without AX launch defaults,
set `AX_QSA_STABLE_TOPK=1` and explicitly supply BF16 draft KV.

For the graph runs replace the two `--disable-*-cuda-graph` flags with
`--cuda-graph-backend-decode full --cuda-graph-max-bs-decode 4` and
`--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 32 64 128 256`.

```bash
python benchmarks/sglang/bench_qwen4_dflash2.py "$PROMPTS" ar.json \
  --url http://127.0.0.1:32990/v1/completions --stream-token-ids \
  --concurrency 1 4 4 1 --max-tokens 128 --seed 42
# Run after restarting with the DFlash2 flags.
python benchmarks/sglang/bench_qwen4_dflash2.py "$PROMPTS" dflash.json \
  --url http://127.0.0.1:32990/v1/completions --stream-token-ids \
  --concurrency 1 4 4 1 --max-tokens 128 --seed 42 --reference ar.json
python benchmarks/sglang/check_qwen4_determinism.py ar.json dflash.json
```

The offline gate scores each pass against the first AR pass using token
IDs, rejects incomplete or mismatched receipts, and exits nonzero on
any divergence. Do not infer invariant logits throughout generation
from matching token sequences.
