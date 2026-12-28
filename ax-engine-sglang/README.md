# AX Engine for SGLang

`ax-engine-sglang` is the SGLang add-on for AX Engine's Linux CUDA edition.
Deploy it on Linux amd64 (x86_64) or arm64 (aarch64) with a CUDA-enabled
SGLang environment and NVIDIA GPU. SGLang 1.0.1 is the reference release.
[Platform and model support](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/README.md) · [Side-by-side throughput](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/performance.md)

The Python distribution is `ax-engine-sglang`, the import is
`ax_engine_sglang`, and the SGLang plugin name is `ax-engine`. The plugin
integrates with the installed SGLang worker for DFlash-family speculative
verification. Its tree worker is generated at startup from installed
SGLang code and validates the expected upstream integration points.
[DForkTree attribution](https://github.com/defai-digital/ax-engine-sglang/blob/main/ax-engine-sglang/NOTICE)

## Install and run

Use Python 3.11 or 3.12 and a CUDA 13-compatible NVIDIA driver on Linux. In a
fresh virtual environment, this installs add-on version 1.3.0, SGLang 1.0.1 and
PyTorch's CUDA 13.4 build:

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu134 \
  ax-engine-sglang==1.3.0 'torch==2.15.0+cu134'
```

Without the extra index, pip takes PyTorch's CUDA 13.2 build from PyPI.
SGLang 1.0.1 is built and tested with CUDA 13.4. From a checkout, replace
`ax-engine-sglang==1.3.0` with `./ax-engine-sglang`. For SGLang 1.0.0, install
`ax-engine-sglang==1.0.1`. uv also needs `--index-strategy unsafe-best-match`.

Then run `ax-engine-sglang download-kernels` once. It installs the
[prebuilt FlashInfer kernels](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/README.md#prebuilt-flashinfer-kernels)
for your GPU, which shortens the first start.

Add `--no-deps` only when SGLang 1.0.1 and the other dependencies are
already installed. The separate v0.8.3 release wheel pins SGLang 0.5.23.
[Upgrade from 0.8.x](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/README.md#upgrade-from-08x)

```bash
ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 \
  --speculative-algorithm FC1_DFLASH_TREE \
  --speculative-draft-model-path incoai/Qwen3.8-27B-DFlash2 \
  --speculative-num-draft-tokens 16
```

### Automatic launch

`--ax-auto` completes the launch for a Qwen3.8-27B target, for `serve` and
`doctor`. Give it `dflash2` or `tendem` to choose the drafter. The default is
DFlash2, or Tendem on a card with less than 36 GiB:

```bash
ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 --ax-auto
ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 --ax-auto tendem
```

| Setting | Value | Left out when |
|---|---|---|
| `--speculative-algorithm` | `FC1_DFLASH_TREE` | never; an explicit algorithm is refused |
| `--speculative-draft-model-path` | the drafter of the chosen family | you pass one |
| `--speculative-num-draft-tokens` | 16 | you pass it or `--speculative-dflash-block-size` |
| `--max-running-requests` | 8. With less than 36 GiB: 4 for Tendem, 2 for DFlash2 | you pass it |
| `--mem-fraction-static` | on a Jetson Thor only: 0.70 for an NVFP4 target, 0.80 for BF16 | you pass it |
| `--mem-fraction-static`, `--max-total-tokens` | with less than 36 GiB only: 0.94 and 16,384 for Tendem, 0.90 and 8,192 for DFlash2 | you pass it |
| `--chunked-prefill-size` | with less than 36 GiB only: 512 | you pass it |
| `--disable-radix-cache` | with less than 36 GiB only | never |
| `MAX_JOBS=4` | on a Jetson Thor only: compiler processes at one time. The first start compiles FlashInfer kernels, and each process can take more than 3 GB of the shared memory | you set it |
| `--cuda-graph-max-bs-decode` | the number of slots | you pass a decode graph size or `--cuda-graph-config` |
| `AX_TREE=1 AX_LATTICE=1 AX_CHAIN_WIDTH=8 AX_CHAIN_GRAPH_WIDTHS=8 AX_CHAIN_DRAFT_WIDTHS=8 AX_SSM_POSITIONS=8` | width-8 chain rounds beside the tree | one slot, or you already set one of them, `AX_CHAIN_SCHEDULE`, `AX_CHAIN_WIDTH_BY_BATCH`, `AX_DRAFT_MODEL` or `AX_POLICY_MODE=adaptive` |

The [launch defaults](#launch-defaults) derive the rest from the GPU and the
checkpoints. The command prints what it added. It reads the target's
`config.json` and refuses other models, and `--config` files. Without the
option `serve` behaves as before: it adds no drafter.

The settings for less than 36 GiB are the ones that served requests on a 32 GB
RTX 5090, where eight slots ran out of memory. Running requests share the
`--max-total-tokens` pool, so they suit short prompts and replies. A BF16 target
does not fit such a card and is refused. With `--tp-size` or `--pp-size` above 1
these settings are left out.
[GPU memory](https://github.com/defai-digital/ax-engine-sglang/blob/main/README.md#gpu-memory) · [Launch checks for 1.0.1](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/wheel_smoke_1.0.1/REPORT.md)

The command enables the plugin, passes the server flags to SGLang and stops
startup if AX fails to load. An existing `SGLANG_PLUGINS` allowlist retains
its entries. To use the upstream launcher directly, set `SGLANG_PLUGINS=ax-engine`.
Activate the virtual environment first (or prepend its `bin` directory to
`PATH`) so SGLang's JIT compiler can find tools such as `ninja`.
On Jetson Thor, the 0.2.1 wheel served a 32-token request with six tree
rounds and rejected a checkpoint setting mismatch before loading weights.
That check records startup and serving for the 0.2.1 candidate wheel.
[Smoke test and exact launch flags](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/README.md#installed-wheel-smoke-on-jetson-thor-v021)

## Qwen4-35B-A3B with DFlash2

Use a Qwen4-capable SGLang runtime with DFlash hidden-state capture, such
as `lmsysorg/sglang:qwen4`. In that environment, install the plugin from
the checkout with `python -m pip install --no-deps ./ax-engine-sglang`.
If this build uses a different version than the default SGLang 1.0.1 pin,
the recipe below is an explicit compatibility override. It still requires
Qwen4 DFlash hidden-state capture.

```bash
AX_ALLOW_UNTESTED_SGLANG=1 ax-engine-sglang serve RadixArk/Qwen4-35B-A3B-NVFP4 \
  --trust-remote-code --disable-radix-cache \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 \
  --speculative-dflash-block-size 8 --speculative-use-block-verification
```

AX defaults the draft KV cache to BF16 before SGLang selects the target
KV format. Keep the target KV cache on `auto` or `bf16` for this pair.
When using SGLang directly without AX, pass
`--speculative-draft-kv-cache-dtype bf16` explicitly. This route uses the
native DFlash verifier. [Drafter model card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

For a reproducible reference, explicitly request SGLang's
`--enable-deterministic-inference`. As of v0.8.3, single-GPU SM120
Qwen4 NVFP4 launches then select `AX_QSA_STABLE_TOPK=1` unless you set it
explicitly. The stable selector avoids an unsupported FlashInfer
deterministic Top-K call. On v0.8.2, set it explicitly. Use the tested
radix-off configuration for the reference. Eager and CUDA graph runs
both matched AR and width-four DFlash2 for the tested 128-token
outputs on RTX 5090 and RTX PRO 6000. This is separate from the fast
path and from `AX_QUALITY_PROFILE=verified`.
[Deterministic serving recipe and scope](../results/qwen4_sm120_deterministic/REPORT.md#serving-configuration)

`AX_QWEN4_STABLE_HC=1` is an experimental, opt-in target hyperconnection
(HC) route for one SM110 or SM120 GPU (TP1/PP1/DP1). It uses SGLang's own
non-atomic fallback for the target's attention, FFN and final mixers.
It does not change the drafter or the QSA, GDN or MoE backends, and is
not an exact-output or deterministic-serving guarantee. Set it before
launch with `ax-engine-sglang serve` and look for `selected non-atomic HC
mix` in the worker log. Leave it unset for native HC or when using
`AX_QUALITY_PROFILE=verified`. The original Thor measurements used width
four and `--moe-runner-backend flashinfer_cutlass`.
[Thor serving results](../results/qwen4_thor_stable_hc/REPORT.md#serving-comparison) ·
[RTX 5090 fixed-state diagnosis](../results/qwen4_rtx5090_hc_repeat/REPORT.md)

On one Jetson Thor (SM110, TP1/PP1/DP1), AX resolves the automatic
Qwen4 NVFP4 MoE runner to `flashinfer_cutlass` for native DFlash2.
This avoids the missing `g1_scale_c` during TRT-LLM warmup on the
Qwen4 day-0 image. Explicit runner choices take precedence. AX keeps
the drafter's block size on Thor unless you choose a width. Use
`--speculative-dflash-block-size 4` to reproduce the original setting.
[Thor NVFP4 measurements and launch commands](../results/thor_nvfp4_hotpath/REPORT.md)

For the [Thor throughput recipe](../benchmarks/sglang/README.md#qwen4-throughput-tuning-on-jetson-thor),
set `TARGET` and `DRAFT` and run
`bash benchmarks/sglang/run_qwen4_5090.sh thor-throughput 8` from the
repository root. Omit `8` for four slots. This opts into Triton draft
attention, stable HC, short QSA and the reduced draft vocabulary for
eligible batches. Recheck your application's outputs before switching.

For a deterministic Qwen4 launch on Thor, `--enable-deterministic-inference` selects
FlashInfer for any unspecified phase when the common attention backend
is unset. It defaults
`SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0` to use the
batch-invariant Triton matmul. This avoids the day-0 runtime's FA3
and DeepGEMM failures on SM110. Explicit settings take precedence.
The effect on throughput depends on the workload. Leave
`AX_DFLASH_DRAFT_VOCAB` unset for deterministic inference. The verified quality profile is separate.
For the measured local profile with Triton draft attention, set
`TARGET` and `DRAFT` and run
`bash benchmarks/sglang/run_qwen4_5090.sh thor-deterministic triton`
from the repository root. Append `8` for eight slots. The four-slot
shortcut defaults to Triton if you omit the backend name. The draft block
defaults to eight positions. Use `QWEN4_TUNE_WIDTH=4` for the
short eight-client streaming comparison. Thor accepts widths two
through eight. [Time complete replies](../benchmarks/sglang/README.md#normal-eos-and-numerical-answers-on-thor)
with the application's stopping rule before choosing a width.

With deterministic FlashInfer prefill on Thor, set a positive
`--chunked-prefill-size` to at least the split size (4,096 by default).
For a 1,024-token chunk, also set
`SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE=1024`. Recheck outputs when
changing the split. AX catches undersized explicit chunks before
loading weights. SGLang checks the final size when it chooses one.

The experimental `AX_THOR_BF16_TILES=1` option changes the output tiles
of selected small BF16 matrix multiplications in deterministic Qwen4
inference. Use the command above with Triton draft attention, width
four or eight, four or eight slots and a BF16 DFlash2 draft. It requires
the day-0 build `0.5.24.dev1+gcd1dc28`, PyTorch `2.14.1+cu130`,
Triton `3.8.0` and a Jetson Thor GPU with 20 SMs. The worker checks
the launch choice and installed kernel source before loading weights.
Unset this flag and start a new process
to restore SGLang's original tiles. This option leaves the NVFP4
weight kernels unchanged.

For clients sharing a batch with sampled requests, try
`AX_DFLASH_MIXED_GREEDY=1` with `thor-deterministic` at width four or eight.
The day-0 selector's top-k can pick a different token from the greedy
argmax when several tokens tie. This experimental fix uses the greedy
tie rule for greedy rows after the usual selector call. It keeps the
sampled rows from that call. The extra argmax costs time on mixed
batches. Later batch composition and sampled replies can still change.
For Qwen4 this requires `0.5.24.dev1+gcd1dc28`, the usual
`AX_ALLOW_UNTESTED_SGLANG=1`, deterministic inference and block
verification on one SM110 GPU. Leave the draft subset, stable HC,
short QSA and stable QSA top-k off. Unset the flag and restart to
restore the original selector. See the
[mixed-request test](../benchmarks/sglang/check_qwen4_mixed.py) and
[Thor measurements](../results/thor_nvfp4_hotpath/REPORT.md#greedy-replies-in-a-mixed-batch).

`AX_QSA_SHORT_CONTEXT=1` enables a shorter QSA indexing path on one SM110 or SM120
GPU with the radix cache disabled. It applies when the entire physical
request table fits 2,048 tokens, including SGLang's speculative lookahead
and padding. At `--context-length 1792`, Thor allocated 1,863 slots per
request with width four and 1,871 with width eight.
Larger tables use native scoring from the first token so growing
requests retain their index keys. The first forward logs whether the
shortcut engaged or stayed native (a `--context-length 2048` launch exceeds
the budget once lookahead and padding are included). The stable-selector and QSA ring
diagnostic options take precedence. See the settings, throughput and
same-forward index checks in the [short-context report](../results/qwen4_short_context/REPORT.md).
On bounded SM110 and SM120 prefill the shortcut emits expanded token indices in one
Triton launch for batches of up to 256 query rows, including graph padding.
Larger batches use SGLang’s block expansion. On SM110, when the paged
backend defers expansion, one kernel constructs the 512 relative block
indices from each row's compressed count for up to 32 query rows.
See the [RTX 5090 index and serving measurements](../results/qwen4_rtx_5090_prefill/REPORT.md).

For the NVFP4 MoE target on one SM120 GPU with eight running slots and a
measured width (four or eight), AX admits a prefill as soon as one slot is
free. Pass `--min-free-slots-delay 2` to restore the measured upstream
threshold. See the [streaming benchmark](../results/qwen4_dflash2_followup/REPORT.md)
for timings and the prefill graph settings.

On one SM120 GPU with four or eight running slots, AX defaults an
eight-position DFlash2 drafter to `--speculative-dflash-block-size 4` when
no width is given. AX caps automatically selected prefill buckets at
`32 64 128 256` independently of the width or slot count. The larger
automatic buckets exhausted memory during capture on the RTX 5090.
Explicit prefill settings win, and SGLang decides whether prefill graphs
are supported for the launch. The measured width-four configuration
served 242.4 / 1,001.4 output tok/s at one and eight clients against
241.5 / 825.3 at width eight, both with breakable prefill. Exact output
parity remains unverified.

See the [matched RTX 5090 retest](../results/qwen4_rtx5090_main_retest/REPORT.md)
for the current stock and AX width-four throughput at one, two and four
clients. The [fixed-input HC diagnostic](../results/qwen4_rtx5090_hc_repeat/REPORT.md)
is separate from these uninstrumented timings.

## Experimental AX Draft checkpoint

SGLang 0.5.23 could run a seven-token AX Draft checkpoint with the native
chain verifier and accepted-prefix GDN replay. **SGLang 1.0.x currently rejects
`AX_DRAFT_MODEL` at startup; use a DFlash2 drafter instead.** The following
historical recipe is not a supported v1 launch. In this mode the
proposal model uses the target's last committed normalized hidden row. It
loads AX Draft weights and keeps one feature row per request without a
separate draft KV cache.

```bash
AX_DRAFT_MODEL="$draft_dir" AX_GDN_CHAIN_REPLAY=1 ax-engine-sglang serve "$target_dir" \
  --speculative-algorithm DFLASH --speculative-draft-model-path "$draft_dir" \
  --speculative-num-draft-tokens 8 --disable-radix-cache \
  --max-running-requests 8 --cuda-graph-max-bs-decode 8
```

Use a version 1 AX Draft checkpoint with `model_type: ax_draft` and
`depth: 7`. The experimental verifier accepts 2, 4 or 8 rows, including
the anchor. The `DFLASH` flag selects the native verifier and scheduler.
The experimental route uses a single GPU, standard prefill and the
dense Qwen 3.8 27B target. On one B200 the recorded serving checks stayed
below DFlash2. A fitted 49,152-row head was timed as a readout only
(0.110 ms against 0.374–0.375 ms for the full projection) and has no
end-to-end throughput number.
[B200 AX Draft report](../results/ax_draft_b200/REPORT.md)

## Experimental GDN replay for DFlash2 chains

AX can keep the recurrent GDN verifier and replay just the accepted prefix
into the FP32 state. The width-eight DFlash2 worker allocates compact replay
buffers in place of full speculative SSM snapshots. Use a single CUDA GPU.
The historical SGLang 0.5.23 measurements below used the radix cache off.
The replay fold can also write the radix cache's state checkpoints, so
`--disable-radix-cache` is not required for this route.

```bash
AX_GDN_CHAIN_REPLAY=1 ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path incoai/Qwen3.8-27B-DFlash2 \
  --speculative-num-draft-tokens 8 --disable-radix-cache \
  --max-running-requests 8 --cuda-graph-max-bs-decode 8
```

AX selects FP32 GDN state, Triton verify, and fold-after-accept replay for
this standalone chain. The option is experimental and currently covers
the dense Qwen3.8-27B target with static, width-eight verification. On
SGLang 1.0.1 it rejects unified memory; the TreeSpec route also rejects
`SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1` and non-static
`SGLANG_RAGGED_VERIFY_MODE` until those layouts are ported. SGLang 1.0.1 turns
the ring on by itself for some drafters on the `trtllm_mha`, `fa3` and `fa4`
backends; the tree route keeps it off.
[RTX 5090 validation](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/rtx_5090_gdn_chain_replay/REPORT.md)

On SGLang 0.5.23 with an RTX PRO 6000, replay raised warmed NVFP4 chat
throughput by 16–18% at C8 and 26–27% at C16 across both launch orders. Timed replay batches
recorded zero fallbacks. A 96-request stress run confirmed 12 cancellations,
zero errors, and identical reference outputs before and after. The
width-eight chain's `AX_QUALITY_PROFILE=verified` qualification applies
only to that runtime. [RTX PRO 6000 hot-path validation](../results/rtx_pro_6000_hotpath_validation/REPORT.md)

Add `AX_NVFP4_B12X_DOWN128=1` to this launch to try FlashInfer's b12x kernel
only for the 27B NVFP4 down projection at 128 rows. It requires an SM12x GPU,
a dense ModelOpt NVFP4 target, SGLang 1.0.1 and
`--fp4-gemm-backend flashinfer_cutedsl` (derived by the launcher), and is not
available with the parity or verified profiles. Other projections and row
counts stay on cute-dsl, so C1 is unchanged. On the earlier runtime, RTX PRO 6000 A/B
runs at 512 tokens per request measured +2.3–3.9% at C16. Later runs remained
workload-dependent, and C16 outputs can diverge on near-ties.

Add `AX_DFLASH_KV_GRAPH=1` to this launch to try CUDA graph replay for
the draft-context KV commit after verify. It captures per live batch size
through 16 when the draft uses the standard unquantized KV layout. Prefill
and incompatible rounds use the native eager writer. The CUDA cache check
matched eager exactly. On an RTX PRO 6000 at eight clients, the graph
raised streamed chat throughput by 0.8% and lowered frozen-prompt
throughput by 3.8%.
[RTX PRO 6000 measurements](../results/rtx_pro_6000_kv_graph/REPORT.md)

Use `AX_DFLASH_KV_DIRECT=1` with the GDN replay launch to test direct
BF16 draft KV writes. A single kernel handles the accepted rows across
all draft layers. Prefill and other KV layouts use the native writer.
The RTX PRO 6000 test measured a 0.25% gain on eight-client streamed chat.
[Direct writer measurements](../results/rtx_pro_6000_kv_direct/REPORT.md)

`AX_DFLASH_PLAN_REUSE=1` tests fixed-offset reuse and in-place page-ID
packing on the native FA2 verify CUDA graph. It requires the GDN replay
launch. Eight-client streamed chat was 1.45% slower on the RTX PRO 6000.
[Replay planning measurements](../results/rtx_pro_6000_plan_reuse/REPORT.md)

Add `AX_DFLASH_DRAFT_VOCAB=1` to this launch to try Splash-style draft
vocabulary reduction. Use `--attention-backend flashinfer` and
`--fp4-gemm-backend flashinfer_cutlass` for the NVFP4 checkpoint.
On eligible greedy batches, the draft graph projects
148,736 of 248,320 Qwen vocabulary rows and returns full-vocabulary token
IDs for verification. Batches with sampling, grammar constraints, or an
excluded token in any request's last 64 scheduler-visible tokens use the
full draft head. The packed head is for a static checkpoint. Keep the option
off for hot weight replacement.
[Thor validation and benchmark commands](../results/dflash_draft_vocab/REPORT.md)

On Thor, native Qwen4 NVFP4 DFlash2 also accepts
`AX_DFLASH_DRAFT_VOCAB=1` together with `AX_QWEN4_STABLE_HC=1`.
The Qwen4 subset requires SGLang `0.5.24.dev1+gcd1dc28` even with
`AX_ALLOW_UNTESTED_SGLANG=1`. Use a single GPU with the BF16 head.
FlashInfer draft attention remains the default. The subset also supports
`--speculative-draft-attention-backend triton` for the measured
2,048-token sliding window. The plugin checks the window and KV
buffers at graph capture and keeps the full graph for unknown layouts.
This route reads two slices of the original weight. Rebuild both graphs
if you replace the storage. The subset can change candidate ranking and
the accepted sequence, even though the target always verifies against
the full vocabulary. Leave it off for deterministic inference and
`FC1_DFLASH_TREE`. A tree requires the full partition for its lattice.
[Thor DFlash2 measurements](../results/thor_nvfp4_hotpath/REPORT.md)

### Tree server with replay chain rounds

`AX_GDN_CHAIN_REPLAY=1` also works with `FC1_DFLASH_TREE`. A tree server
runs a tree round for one eligible greedy request and chain rounds for
grouped requests. With replay, the chain rounds write SGLang's ReplaySSM
ring and fold the accepted prefix, as the standalone replay route does,
and the pool holds no per-position state snapshots (10.1 GB at eight
slots on Qwen3.8-27B). Tree rounds are unchanged: the fused tree verify
writes the accepted state itself.

```bash
AX_TREE=1 AX_CHAIN_WIDTH=8 AX_CHAIN_GRAPH_WIDTHS=8 AX_CHAIN_DRAFT_WIDTHS=8 AX_SSM_POSITIONS=8 \
ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 \
  --speculative-algorithm FC1_DFLASH_TREE \
  --speculative-draft-model-path incoai/Qwen3.8-27B-DFlash2 \
  --speculative-num-draft-tokens 16 \
  --max-running-requests 8 --cuda-graph-max-bs-decode 8 --disable-radix-cache
```

The command above is the measured launch with the radix cache off. Leaving
the cache on is accepted on one GPU: the fused tree, the batched trees and
the replay fold write the state checkpoint a round crosses. Every expected
checkpoint was served on an RTX PRO 6000, RTX 5090, B200 and H200, and on
the RTX PRO 6000 and the B200 two servers of one launch restored identical
states (`radix_multiturn.py --reference`). With the cache on, SGLang sizes the state cache larger (28.0
GB against 1.3 GB at eight slots on the RTX PRO 6000) and NVFP4 greedy
outputs are no longer repeatable, on stock SGLang as well, so keep
`--disable-radix-cache` where repeatable outputs or memory matter.
[Radix cache checks](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/sm120_batched_trees/REPORT.md#radix-cache)

On SM100, SM110 and SM120 this launch gets `AX_GDN_CHAIN_REPLAY=1` and the three
`AX_GDN_VERIFY_*` kernels from the [launch defaults](#launch-defaults),
including a fused `AX_BTREE` launch. Set `AX_GDN_CHAIN_REPLAY=0` to keep
the snapshots. `AX_BTREE_NATIVE=1` keeps SGLang's kernels and does not
take the replay default. On other GPUs set `AX_GDN_CHAIN_REPLAY=1`
yourself. It needs the fused tree (`FC1_FUSED=1`, `AX_TREE=1`) with
`AX_SSM_POSITIONS` and chain width 8, plus every rule of the standalone
replay launch, and is refused with `AX_CHAIN_SCHEDULE`,
`AX_POLICY_MODE=adaptive` and the parity profiles. `AX_CHAIN_ATTN` is
accepted: the chain rounds then verify and fold on the private runners'
attention backend (measured with `trtllm_mha` on a B200 and `fa3` on an
H200; on SM110 and SM120 the default applies only without it). A batched tree round writes the
accepted state itself, the same way a one-request tree round does, and on
SM110 and SM120 the launch defaults turn batched trees on (`AX_BTREE`, up to eight
requests).

On an RTX PRO 6000 (27B NVFP4) the tree server with replay chain rounds ran
436.1 / 366.6 / 211.5 output tok/s at one client and 1,403.7 / 1,340.6 /
826.2 at eight (eight servers). Mean request time at eight clients was
33.2 / 35.3 / 15.3% below six stock vLLM servers on the same pod, and
13.2 / 11.5 / 14.8% below the same tree server with state snapshots.
One-client throughput rose 0.9%, peak GPU memory fell from 41.1 to 31.2 GB,
and one-client greedy outputs were identical on 24 of 24 prompts. A
600-request stress run (53 cancellations) returned every slot and left the
reference outputs unchanged.
[RTX PRO 6000 tree server with replay](../results/rtx_pro_6000_tree_replay/REPORT.md)

On a B200 (SM100, `AX_CHAIN_ATTN=trtllm_mha`) replay chain rounds, the GDN
prefill graph and the ring verify kernels took the tree server from 15-26%
behind AX GDN replay 8 at two to eight clients to within 3% of it, while it
stayed 26.7 / 14.4 / 6.6% ahead at one client; peak memory fell from 45.5 to
35.4 GB and one-client outputs were identical on 24 of 24 prompts. A
2,000-request stress run with cancellations completed with 0 errors.
[B200 tree server report](../results/b200_tree_replay/REPORT.md)

## Humming on Hopper

On SM90 SGLang serves ModelOpt NVFP4 weights with Marlin W4A16; vLLM serves the same checkpoints with
[humming-kernels](https://pypi.org/project/humming-kernels/). With `AX_NVFP4_HUMMING=1` the plugin
converts each Marlin NVFP4 linear (MLP and lm_head) to Humming's layout at load time, keeping the
per-shard global scales that Marlin collapses to their maximum. Install it into the SGLang environment
with `uv pip install --no-deps humming-kernels==0.1.20`. The launcher enables that build for dense
NVFP4 DFlash and tree launches on H200. Other SM90 GPUs can opt in with `AX_NVFP4_HUMMING=1`.
The launcher sets `SGLANG_DISABLE_SILU_FP4_QUANT_FUSION=1` to give Humming 16-bit activations.
The throughput measurements below cover the 27B checkpoint.
On an H200 at eight clients it took replay 8 from 2-14% behind same-pod vLLM
to 3-10% ahead on code and math, and with `--min-free-slots-delay 1` (five servers each) replay 8 to
+5.6 / +7.2 / +1.1% and tree 32 to +9.2 / +9.3 / +1.1% (code / math / chat); one client moved within ±3%. Humming's split-K reduces
through locks, so its outputs are not run-to-run deterministic and differ from Marlin's; the parity and
verified profiles refuse it. [H200 report](../results/h200_humming/REPORT.md)

### Tendem DFlash2 on H200

The FA3 tree path supplies a mask during target warm-up, expands the FP8
key and value scales for the tree suffix, and keeps the drafter's CUDA graph
in linear DFlash mode. Both Tendem drafters passed serving checks on H200
with SGLang 0.5.23 and FlashInfer autotuning enabled.

For the measured four-slot configuration, use `--attention-backend triton`,
`--disable-flashinfer-autotune`, and `AX_CHAIN_ATTN=fa3`. Set
`FC1_TREE_N=32 AX_BTREE=4 AX_BTREE_NODES_BY_BATCH=2:16` to use 16 nodes
per request in grouped batches. The other launch settings and both drafter
results are in the report. [H200 Tendem follow-up](../results/b200_h200_rtx5090_tendem/REPORT.md#h200-follow-up)

FA3 tree verification requires `FC1_BRANCH_PILOT=1`. FA3 decode graphs capture
one tree width per backend. Use Triton for tree verification with a static table
that mixes node counts. Ordinary FA3 chain rounds can use a separate graph as
in the measured configuration above.

## Launch defaults

On SGLang 1.0.1 the plugin fills in launch defaults while SGLang resolves
the server arguments. The launcher prints each derived value and its origin
(`auto` or `env`). Explicit values take priority. A mismatch with the
checkpoint stops the launch and reports the reason. `AX_AUTO_DEFAULTS=0`
turns off these defaults. The measurements used to motivate the defaults
below apply to the runtimes recorded in the reports.

| Applies to | Default | Derived from |
|---|---|---|
| `FC1_DFLASH_TREE` | `AX_GDN_LAYERS`, `AX_GDN_HEADS` | the target's `layer_types` and `linear_num_value_heads` (48 / 48 for Qwen3.8-27B, 24 / 32 for Qwen3.5-9B) |
| `FC1_DFLASH_TREE` | `FC1_DRAFT_BLOCK` | `--speculative-num-draft-tokens` (or its `--speculative-dflash-block-size` alias), else the drafter's `tendem.json` pairing record, else the checkpoint's nested or top-level `block_size` |
| `FC1_DFLASH_TREE` | `AX_LATTICE=1` | a DFlash2 drafter; a DFlash (v1) drafter needs `FC1_NGRAM_PATH` (checked at launch) |
| `FC1_DFLASH_TREE` | `FC1_TREE64=1 FC1_BRANCH_PILOT=1 FC1_OURS=1 FC1_FUSED=1 FC1_COMPILE_BUILD=1 AX_FAST=1 FC1_TREE_N=32` | the measured tree configuration |
| `FC1_DFLASH_TREE` with `AX_LATTICE=1`, not `AX_TREE=0` | `AX_TREE_TEMP=1.55` | the measured lattice tree shape: +3.9% (RTX PRO 6000) and +3.0% (RTX 5090) at one request for tree 16, +2.7% for tree 32 on the RTX 5090. It shapes which nodes are verified, not their number, so a round costs the same; not set under `AX_NVFP4_VERIFY_PARITY=1` or `AX_QUALITY_PROFILE=verified` |
| `FC1_DFLASH_TREE` | `--max-running-requests 1 --cuda-graph-max-bs-decode 1` | only when `--max-running-requests` is not given; set it (and `AX_CHAIN_*`) for multi-user chain rounds |
| Qwen4-Exp target with any speculative algorithm | `AX_QSA_RING=16` | the stock 4-slot ring is wrong for verify windows that cross a group and refuses windows above 4 |
| Dense NVFP4 target on SM12x | `--fp4-gemm-backend flashinfer_cutedsl` | only when left at `auto`, and not with `AX_NVFP4_VERIFY_PARITY=1` or `AX_QUALITY_PROFILE=verified` (they keep CUTLASS). SGLang 0.5.23 `auto` picks CUTLASS; on the RTX PRO 6000 cute-dsl ran the 27B MLP GEMMs 23-37% faster at 8-64 rows (no gain at 128) and the served routes 6-19% faster at one client with identical greedy outputs. On the RTX 5090 (two slots, 32 GB) the tree ran 4-5% faster at one request and 8-10% at two, stock DFlash2 9-14% faster, with identical one-request outputs ([report](../results/rtx_pro_6000_fp4_backend/REPORT.md)). cute-dsl compiles a kernel the first time it meets a shape: warm the server up |
| `DFLASH` or `FC1_DFLASH_TREE` with `--max-running-requests 8` | `--min-free-slots-delay 1` | SGLang 0.5.23 holds each new DFlash prefill until two of eight slots are free, so eight clients ran as seven and the first-token p90 reached 0.19-0.27 s. Admitting one at a time cut it to 0.10-0.12 s on H200, B200 and RTX PRO 6000 and, with Humming, put H200 ahead of vLLM at eight clients ([report](../results/h200_humming/REPORT.md)). Parity profiles keep the upstream threshold. For released Qwen4, this default applies only to NVFP4 MoE with native DFlash2 width four or eight on one SM120 GPU ([Qwen4 report](../results/qwen4_dflash2_followup/REPORT.md)). |
| Qwen4-35B-A3B NVFP4 MoE target with a DFlash2 drafter, `DFLASH` on one SM120 GPU | `--speculative-dflash-block-size 4` and bounded prefill buckets `32 64 128 256` | Width four applies with four or eight slots when the drafter declares width eight and the user gives no width flag. The bucket bound applies independently when no prefill settings are given; SGLang still selects the supported backend. TP, PP and DP must be 1. Parity profiles keep their own settings ([width-four follow-up](../results/qwen4_dflash2_followup/REPORT.md), [RTX 5090 capture limit](../results/sm120_qwen4_launch_defaults/REPORT.md)) |
| Gated-DeltaNet target, `DFLASH` or `FC1_DFLASH_TREE`, on SM100 with CUDA 13+ | `--linear-attn-prefill-backend flashinfer` | only with prefill chunks of 1-8,192 tokens and no `--linear-attn-backend`, deterministic inference, dynamic chunking or parity profile. SGLang picks FlashInfer prefill on SM100 only for a bf16 state; with the fp32 state the B200 ran the Triton chunk kernels. FlashInfer raised replay 8 at eight clients 9-11% and the tree at one client 2-10% on a B200; verify stays on Triton. The RTX PRO 6000 (SM120) showed no gain and keeps Triton ([report](../results/b200_gdn_prefill/REPORT.md)) |
| Gated-DeltaNet target (128-dimension heads), `DFLASH` or `FC1_DFLASH_TREE`, on SM100 | `AX_GDN_VERIFY_TILES=1`, and `AX_GDN_VERIFY_VIEWS=1` for `DFLASH` and for a tree server with replay chain rounds | not under the parity profiles; `0` turns either off. The tiles launch SGLang's fp32 ReplaySSM ring verify on a 16-wide value tile and the window-saving verify conv on 64 channels; the views feed target verify from the projection's own strided views instead of a per-layer copy (fp32-state GDN ReplaySSM fold only). On a B200 they took 27B NVFP4 replay 8 from −5.5 / −6.7 / −7.2% to +2.6 / −3.6 / +2.0% against same-pod vLLM at eight clients. The views and the conv tile leave outputs bitwise unchanged; the ring tile sums in another order and changed 5 of 24 one-client greedy outputs ([report](../results/b200_gdn_verify/REPORT.md)) |
| Gated-DeltaNet target (128-dimension heads), `DFLASH` or `FC1_DFLASH_TREE` with replay chain rounds, on SM100 | `AX_GDN_VERIFY_CONV=1` | not under the parity profiles; `0` turns it off. SGLang's chain verify conv saves the K − 1 window columns after every draft token, 24 stores for the 10 columns of the deduplicated window view, after a tile that rebuilds the conv state. The plugin's kernel reads the state and each input once and stores each column once: 5.0 µs per launch against 9.4 µs at eight requests on a B200, outputs, states and windows bitwise equal. Only for launches of four requests or more (at one client SGLang's kernel served 0.5% faster); tree verify, decode and dense windows keep SGLang's kernel. Six servers each way lowered the eight-client mean request time 1.0 / 0.1 / 2.7% ([report](../results/b200_gdn_prefill_break/REPORT.md)). On the tree server's replay chain rounds the views and this conv together took requests from −2.1 / −1.0 / −4.3% to +2.3 / +2.7 / −0.3% against replay 8 at two clients and from −3.2 / −4.1 / −4.5% to −0.2 / −2.0 / −2.9% at eight ([report](../results/b200_tree_replay/REPORT.md)) |
| Gated-DeltaNet target (128-dimension heads), `DFLASH` or `FC1_DFLASH_TREE`, on B200 (SM100 only, not SM103) | `AX_VERIFY_COMBINE=1` | without `AX_CHAIN_ATTN` and not under the parity profiles; `0` turns it off. SGLang's Triton chain verify joins the shared prefix with the draft tokens in a kernel compiled for one warp, which unrolls every draft token: 113 KiB of machine code at eight tokens. With the CUDA 13.4 stack it took 111 µs per launch in an eight-client server, against 58 µs before. On four warps it takes 13 µs and 54 KiB. Changes fp32 summation order ([report](../results/sglang_1_0_1_port/REPORT.md#b200)) |
| Gated-DeltaNet target (128-dimension heads), `DFLASH` or `FC1_DFLASH_TREE`, on SM100 | `AX_GDN_PREFILL_POOL=1` outside the parity profiles | FlashInfer uses the fp32 pool directly without state checkpoints. Set `AX_GDN_PREFILL_POOL=0` to disable this. SGLang retains its own prefill graphs. The AX FlashInfer graph is opt-in on SGLang 1.0.0. See [GDN prefill on SM100](#gdn-prefill-on-sm100). |
| Qwen3.8-27B dense target with a DFlash2 drafter, `FC1_DFLASH_TREE` with `--max-running-requests` of 2 or more, `AX_CHAIN_WIDTH=8` and `AX_SSM_POSITIONS`, on SM100, SM110 or SM120 | `AX_GDN_CHAIN_REPLAY=1` (with `--enable-linear-replayssm-spec`, `--mamba-ssm-dtype float32`, `--linear-attn-verify-backend triton`) | only when the launch meets every [replay rule](#experimental-gdn-replay-for-dflash2-chains) and uses the fused tree, including fused `AX_BTREE`, without `AX_BTREE_NATIVE`, `AX_CHAIN_SCHEDULE`, `AX_POLICY_MODE=adaptive` or a parity profile, and on SM110 and SM120 without `AX_CHAIN_ATTN`; `AX_GDN_CHAIN_REPLAY=0` keeps the state snapshots. Tree rounds and batched tree rounds write the accepted state themselves. Chain rounds write SGLang's ReplaySSM ring and fold the accepted prefix, so the pool holds no per-position state snapshots. On one GPU the radix cache may stay on. On a B200 with `AX_CHAIN_ATTN=trtllm_mha` the tree server then serves two to eight clients within 3% of AX replay 8 (it was 7-18% behind with snapshots), 26.7 / 14.4 / 6.6% ahead at one client, with 10 GB less memory. On a Jetson Thor (four slots) replay chain rounds were 4.8 / 5.3 / 6.1% faster by mean request time at two clients and 9.7 / 10.5 / 11.9% at four, with 10 GB less ([report](../results/thor_batched_trees/REPORT.md)). Hopper keeps the snapshots: on an H200 replay chain rounds were faster at eight clients and slower at two ([report](../results/h200_tree_replay/REPORT.md)). See [Tree server with replay chain rounds](#tree-server-with-replay-chain-rounds) |
| `FC1_DFLASH_TREE` with `AX_GDN_CHAIN_REPLAY=1` (set or from the row above), `--max-running-requests` of 2 or more, on SM110 or SM120 | `AX_BTREE=min(8, --max-running-requests)` | only with the fused tree and a DFlash2 lattice (`AX_LATTICE=1`, `FC1_TREE64=1`, `FC1_BRANCH_PILOT=1`), `FC1_TREE_N` of 16 or 32, no `AX_BTREE_NATIVE`, no `AX_TREE_SAMPLING` set by hand on SM120, and not under a parity profile; `AX_BTREE=0` keeps chain rounds. Two to eight grouped greedy requests get one tree each in one target pass instead of a chain round. Against the 0.6.2 default by mean request time: +28.0 / +19.3 / +13.0% at two clients, +19.8 / +14.9 / +3.2% at four and +3.4 / +4.8 / −0.9% at eight on an RTX PRO 6000 (eight slots), and +33.8 / +36.1 / +19.0% against same-pod vLLM at two requests on an RTX 5090, where chain rounds were level with it. On a Jetson Thor against replay chain rounds: +21.7 / +27.6 / +17.8% at two clients and +29.0 / +22.2 / +7.4% at four (four slots), and +22.4 / +17.2 / +2.4% at eight (eight slots). Not on SM100 or SM90: with the SM100 defaults on a B200 batched trees were 6.7% faster on code at two clients and 10-18% slower on chat from two, and on an H200 slower at eight clients and on chat ([SM120 report](../results/sm120_batched_trees/REPORT.md), [Thor report](../results/thor_batched_trees/REPORT.md), [B200 report](../results/b200_tree_replay/REPORT.md)) |
| Gated-DeltaNet target (128-dimension heads), `DFLASH` or `FC1_DFLASH_TREE` with `AX_GDN_CHAIN_REPLAY=1`, on SM110 or SM120 | `AX_GDN_VERIFY_TILES=1 AX_GDN_VERIFY_VIEWS=1 AX_GDN_VERIFY_CONV=1` | not under the parity profiles; `0` turns each off. The same kernels as the SM100 rows above, here only for the ReplaySSM ring verify (stock DFlash2 and a tree server with state snapshots keep SGLang's). See [Tree server with replay chain rounds](#tree-server-with-replay-chain-rounds) |
| Dense ModelOpt NVFP4 target, `DFLASH` or `FC1_DFLASH_TREE`, on H200 with `humming-kernels==0.1.20` | `AX_NVFP4_HUMMING=1 --fp4-gemm-backend marlin` | with the FP4 backend left at `auto` or `marlin` and the parity profiles off. `AX_NVFP4_HUMMING=0` keeps Marlin. See [Humming on Hopper](#humming-on-hopper) |
| Qwen3.8-27B dense NVFP4 target with a DFlash2 drafter, `FC1_DFLASH_TREE` with 32-node trees and deterministic inference, on SM110 (Jetson Thor) | `--attention-backend triton` | only when the launch names no attention backend (`--attention-backend`, `--decode-attention-backend`, `--prefill-attention-backend`) and has no `AX_CHAIN_ATTN`, `--enable-mis` or parity profile, and only with one slot or with the replay chain rounds and batched trees of the two rows above. SGLang 1.0.1 would pick FA3 there, and turns the radix cache off with FlashInfer attention. SGLang gives the drafter the same backend. Without deterministic inference these launches keep SGLang's FlashInfer attention: see [Attention backend on Jetson Thor](#attention-backend-on-jetson-thor) |
| The SM120 tree server with replay chain rounds and batched trees (the rows above), 32-node trees, with `--max-running-requests` and `AX_BTREE` of 4 or more | `AX_BTREE_NODES_BY_BATCH=2:32,4:16` | only with the fused batched trees, and only when three requests replay a decode graph of their own size: SGLang captures every size up to eight unless `--cuda-graph-bs-decode` lists others, and a list without size 3, or `--cuda-graph-max-bs-decode` below 4, keeps 32 nodes, as do `FC1_TREE_N` other than 32, `AX_BTREE_NATIVE` and the parity profiles; `AX_BTREE_NODES_BY_BATCH=0` keeps 32 nodes at every batch size. Batches of two and three keep 32-node trees and batches of four or more take 16-node trees, read at the replayed graph's batch size. On an RTX PRO 6000 (eight slots) the 16-node batched launch against the 32-node one, mean request time over chain rounds (code / math / chat): +37.1 / +16.4 / +9.8% against +19.8 / +14.9 / +3.2% at four clients and +9.0 / +4.3 / +0.3% against +3.4 / +4.8 / −0.9% at eight, while 32 nodes led at two clients, so the table switches at four. The [RTX 5090 four-slot retest](../results/sm120_qwen4_launch_defaults/REPORT.md#qwen38-27b-batched-trees-on-the-rtx-5090) directly compared the table with fixed 32 nodes. At C4, mean request time fell by 3.6% / 5.4% on code, 0.1% / 2.6% on math and 2.7% / 2.6% on chat across two launches. Up to three requests the rounds and greedy outputs are the 32-node launch's; from four the outputs differ from it, as on Thor ([report](../results/sm120_batched_trees/REPORT.md)) |
| Qwen3.8-27B dense NVFP4 target with a DFlash2 drafter, `FC1_DFLASH_TREE` with 32-node trees, replay chain rounds and batched trees (the rows above), on SM110 (Jetson Thor), with `--max-running-requests` and `AX_BTREE` of 5 or more | `AX_BTREE_NODES_BY_BATCH=2:32,5:16` | under the conditions of the SM120 row, with size 4 in place of size 3 and a largest decode graph of 5 or more, with FlashInfer or Triton attention, and without `AX_CHAIN_ATTN`, `--enable-mis` or deterministic inference; `AX_BTREE_NODES_BY_BATCH=0` keeps 32 nodes at every batch size. With FlashInfer attention on two Thors, mean request time improved by +4.3% and +5.0% at eight clients with short prompts and by +14.1% and +14.4% with 24,576 cached tokens a request; six clients showed no clear gain. From five requests the greedy outputs differ from the 32-node launch's ([report](../results/thor_batched_trees/REPORT.md#the-table-with-flashinfer-attention)) |
| The same SM110 server with `--max-running-requests` of 2 or more and SGLang's FlashInfer attention | `AX_TREE_SAMPLING=1`, `AX_TREE_MAX_CONTEXT=65536` | since 1.2.0; not with Triton attention or deterministic inference. A sampled request that runs alone gets a tree, and a single request with more than 65,536 tokens of context gets chain rounds. With one client on two Thors, sampled decoding with trees was 38% to 46% faster than with chain rounds on short prompts, 12% to 16% at 32,768 cached tokens and 4% to 11% at 65,536. Chain rounds were 4% to 6% faster at 98,304. The limit is a precaution: the exact crossover is not measured ([report](../results/tree_context_crossover/REPORT.md)). `AX_TREE_SAMPLING=0` keeps chain rounds for sampled requests, and `AX_TREE_MAX_CONTEXT=0` keeps the tree at every length |
| NVFP4 MoE target on SM110 (Jetson Thor) / SM120 | `--moe-runner-backend flashinfer_cutlass`, and `--speculative-moe-runner-backend` with speculative decoding | only when left at `auto`: SGLang 0.5.23 picks TRT-LLM (SM100 only) |

The tree is refused on Qwen4-Exp targets. If the target's or drafter's `config.json` cannot be read (offline, a wrong revision), a tree launch stops instead of guessing: set `AX_GDN_LAYERS` and `AX_GDN_HEADS`, or `AX_LATTICE` (`1` for DFlash2, `0` for DFlash v1), explicitly. It also stops when neither `--speculative-num-draft-tokens` (or its alias), the drafter's `tendem.json` pairing record, the drafter config nor `FC1_DRAFT_BLOCK` gives the draft block length. The published DFlash2 drafters list `block_size` 8; the measured lanes draft 16 tokens per round, so keep `--speculative-num-draft-tokens 16` or rely on the pairing record (the launcher prints a note about the difference). For a stock speculative route (MTP) with an unreadable target config, the launcher notes that the NVFP4 MoE backend and `AX_QSA_RING` defaults were not derived. A speculative launch that passes `--disable-prefill-cuda-graph` outside the parity path (`AX_NVFP4_VERIFY_PARITY`, `AX_QUALITY_PROFILE=verified`) gets a note: eager prefills stall the decode batch. On two B200s they cost Flash Next 26-45% of the four-client throughput, and on an RTX PRO 6000 they cost the 27B stock, tree and replay routes 7-16% at one client and 16-34% at eight ([B200](../results/b200x2_flash_next_prefill_graph/REPORT.md), [RTX PRO 6000](../results/rtx_pro_6000_prefill_graph/REPORT.md)).

| Variable | Meaning |
|---|---|
| `FC1_TREE_N` | nodes verified per round, root included. The launch default is 32, which is the tree in the serving retests. A 64-node tree was fastest in the earlier pooled RTX sweep. 16, 32 and 64 use the plugin's host-length FlashInfer plan; other sizes use SGLang's own plan |
| `FC1_DRAFT_BLOCK` | tokens drafted per round (16 on the 9B and the 27B; at most 32 with `FC1_TREE64=1`) |
| `AX_LATTICE=1` | build the tree from the DFlash2 selector lattice (needs a DFlash2 drafter). With `AX_TREE=0` (chain rounds only) and no `AX_LATTICE_TRACE`, nothing reads the lattice, so the drafter graph is captured without it: the same greedy draft without the full-vocabulary partition (0.31 ms per round on a B200 trace) |
| `AX_FAST=1` | avoid reading prefix lengths back from the GPU on eligible [tree verification](#tree-verification-lengths) rounds |
| `AX_GDN_LAYERS`, `AX_GDN_HEADS` | Gated-DeltaNet shape of the target: 48 / 48 for Qwen3.8-27B, 24 / 32 for Qwen3.5-9B |
| `FC1_FUSED=1` | fused tree verifier; `0` uses SGLang's own tree verify (slower, a reference). Supports TP1 and PP1 only: it indexes every Gated-DeltaNet layer and head in one GPU's state, so a TP or PP launch with tree rounds is refused (`AX_TREE=0` chain-only launches are not). Each GDN layer's shapes are checked against `AX_GDN_LAYERS` / `AX_GDN_HEADS` before its first tree kernel, and each state pool before its first commit |
| `FC1_NGRAM_PATH` | n-gram table of the DForkTree release, used to score trees with a DFlash (v1) drafter; lattice trees (`AX_LATTICE=1`) do not use it. The measured runs set it, so the example does too |
| `AX_CHECK=1` | validation only: checks the mask and length bound every round (synchronous, slow) |
| `AX_TREE_SAMPLING=1` | a sampled request that runs alone gets a tree instead of a chain round, unless it uses `min_p`, a grammar, logprobs or a custom logit processor. Off unless the [launch defaults](#launch-defaults) set it (Jetson Thor). Two or more requests with a sampled one among them keep chain rounds. Since 1.2.0 it can be combined with `AX_BTREE` |
| `AX_TREE_MAX_CONTEXT=N` | since 1.2.0: a single request whose prompt and output so far exceed N tokens gets chain rounds, because the extra cost of a tree round grows with the context. `0` is no limit. Off unless the [launch defaults](#launch-defaults) set it (Jetson Thor) |
| `AX_BTREE=K` | a greedy decode batch of 2..K requests (K at most 8) gets one DFlash2 lattice tree per request (`FC1_TREE_N` nodes each), verified in one target forward, instead of a chain round. Off (`0`) unless the [launch defaults](#launch-defaults) set it: on SM120, with replay chain rounds, K is `--max-running-requests` up to 8. Needs `AX_LATTICE=1`, `FC1_TREE64=1` and `FC1_BRANCH_PILOT=1`. With `FC1_FUSED=1`, `FC1_TREE_N` is 16, 32 or 64, so the 32-node default can serve one request and a batch of 2..K. With `AX_SSM_POSITIONS=P` the fused kernels commit the accepted state in place, as for the one-request tree, so the intermediate SSM cache keeps P positions per slot (needed on a 32 GB RTX 5090); `AX_BTREE_NATIVE=1` leaves the rounds to SGLang's native GDN tree verify and then needs the radix cache off when `AX_SSM_POSITIONS` is set. On SM120 a fused `AX_BTREE` launch takes the replay default for its chain rounds. The earlier RTX PRO 6000 study used 16-node trees (`results/rtx_pro_6000_tree_width/REPORT.md`): +17% at two requests and +26% at four over the chain rounds, while the native kernels gain 0-2%. |
| `AX_BTREE_NODES_BY_BATCH` | experimental, and off by default except on the SM110 and SM120 replay tree servers (see [Launch defaults](#launch-defaults)): batched-tree size by live request count. Either a static table of ascending `requests:nodes` entries starting at 2, read once at launch, or `adaptive` (next row). The table does not measure acceptance or round time. With `FC1_TREE_N=32 AX_BTREE=8 AX_BTREE_NODES_BY_BATCH="2:32,5:16"`, one to four requests use 32 nodes and batches of five to eight use 16. The table is read at the batch size of the CUDA graph the round replays (the smallest captured size that holds the requests), so a step between two captured sizes follows the larger one. Each `(batch size, node count)` has its own lattice builder and fused context, and each graph captures its selected size. `AX_BTREE` may come from the launch defaults. Table entries are 16 or 32 nodes (a fixed `FC1_TREE_N=64` launch stays supported, without the table), no entry may exceed the static `FC1_TREE_N` buffers, and it requires fused `AX_BTREE` (not `AX_BTREE_NATIVE`). On Jetson Thor with eight slots and Triton attention, `2:32,5:16` improved mean request time by 7.2% at eight clients and 5.4% at six against 32 nodes, with the same rounds and outputs at one, two and four; `2:32,3:16` +6.0% at eight clients with chat −4.2% at four. Where a round takes 16 nodes the greedy outputs differ from the 32-node launch and depend on which requests share a round; teacher-forced, 16-node batched trees disagreed with the reference no more than the default launch or the stock chain did ([report](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/thor_batched_trees/REPORT.md#tree-size-by-batch-ax_btree_nodes_by_batch-experimental)). Leave unset for one fixed tree size; `0` keeps one tree size where the launch defaults would set a table |
| `AX_BTREE_NODES_BY_BATCH=adaptive`, `AX_BTREE_NODES_MARGIN` | experimental, off by default, since 0.6.7: the server chooses 16 or 32 nodes for batched trees itself, per batch-size group (2, 3 to 4 and 5 to 8 requests). The 16-node tree is the best 15 nodes of the 32-node tree, so every 32-node round also counts the tokens a 16-node round would have committed. The round time of the other size comes from probes of four consecutive rounds, as a ratio to the current size's last rounds at the same batch size; a probe is one sample, and a round time counts only when it agrees within 10% with the round before it. The gain of 16 nodes is the share of tokens kept divided by the round-time ratio. A group moves to 16 nodes when the gain less two standard errors exceeds 1 + `AX_BTREE_NODES_MARGIN` (0.03), and back to 32 when the gain is below 1 / (1 + margin). `AX_ADAPTIVE_MIN_SAMPLES`, `AX_ADAPTIVE_COOLDOWN` and `AX_ADAPTIVE_EXPLORE` apply. A group probes every `AX_ADAPTIVE_EXPLORE` rounds; a group on 32 nodes whose probes say that 16 is not better probes every `8 × AX_ADAPTIVE_EXPLORE` and has its tokens counted in about one round of eight. The 16-node graphs live on a private runner (0.39–0.44 GB on Jetson Thor at eight slots). Needs `FC1_TREE_N=32`, fused `AX_BTREE`, `AX_CHAIN_GRAPH_WIDTHS` and a decode graph size between 2 and `AX_BTREE`; refused with `AX_POLICY_MODE=adaptive`, with TP, PP or DP above 1 and with `--enable-pdmux`. The one-request tree keeps `FC1_TREE_N`. Greedy outputs follow the node counts it chooses, probes included, so they can differ between runs of one launch. Measured only on Jetson Thor with eight slots, as mean request time against the default launch on two hosts (five and three servers): +6.5% and +6.4% at eight clients, about one point behind the table `2:32,5:16`; +2.1% and +1.8% at four; −0.5% and −1.7% at two, where the group keeps 32 nodes and probes and counting are what the setting costs ([report](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/thor_batched_trees/REPORT.md#tree-size-from-measurements-ax_btree_nodes_by_batchadaptive)) |
| `AX_TREE_TEMP`, `AX_TREE_BRANCH_PENALTY`, `AX_TREE_TAIL`, `AX_TREE_LMAX` | need `AX_LATTICE=1`. The launch defaults set `AX_TREE_TEMP=1.55` (see above); `AX_TREE_TEMP=1` with the other defaults `0`, `1`, `99` keeps the plain lattice search. They shape which `FC1_TREE_N` nodes the lattice tree verifies (one tree per request, `AX_BTREE` included): rows and tail divided by the temperature before the softmax, a log-score cost per branch off a row's argmax, whether the mass outside the top-k counts, and at most `AX_TREE_LMAX` such branches along a path. These choices affect acceptance and can change greedy replies on [Thor NVFP4](../results/thor_nvfp4_hotpath/REPORT.md#tendem-nvfp4). `benchmarks/sglang/tune_tree_optuna.py` searches them offline on lattice traces |
| `AX_LATTICE_TRACE=<file>` | diagnostics only, needs `AX_LATTICE=1`: one JSON line per request and decode round with the round's verified tokens, its accept length and, when the draft graph ran, the DFlash2 lattice it was drafted from. `benchmarks/sglang/simulate_lattice_tree.py` replays the recording to price chain widths and tree shapes offline. Reads back to the host every round; keep it out of speed runs |
| `AX_QSA_RING=16` | Qwen4-Exp (Qwen3.8-Flash-Next) QSA sparse attention: widen the per-request pending index-key ring from 4 to 16 slots. Fixes compressed index keys built from overwritten ring members whenever a verify window crosses a 4-token group (stock SGLang 0.5.23, MTP 1-3 included) and allows verify windows up to 13 tokens (stock refuses more than 4). Works with stock MTP (`--speculative-algorithm EAGLE`); the tree is not supported on Qwen4-Exp |
| `AX_NORM_FP4=1` | experimental, off by default: fuse the Qwen3.5 dense post-attention Gemma add-RMSNorm with gate_up's NVFP4 input quantization (vLLM's kernel). It normalizes the fp32 sum where FlashInfer normalizes the rounded bf16 sum, so greedy outputs change (18 of 24 one-client outputs on a B200). Refused with `AX_NVFP4_VERIFY_PARITY=1`; skipped on Humming layers ([report](../results/b200_gdn_verify/REPORT.md)) |
| `AX_QSA_CHECK=1` | validation only: counts QSA groups compressed from ring members that do not hold their group's positions (eager, `--disable-cuda-graph`) |
| `AX_PLE_FRESH_FILE` | on by default. With `--ple-offload-backend file`, unlink the previous boot's PLE table file so the full rewrite goes to a new sparse file (a filled file under SGLang's `MADV_RANDOM` wrote at 27 MB/s on a Jetson Thor). `0` keeps SGLang's reuse |
| `AX_ADAPTIVE_LIVE=<file>` | tuning only: with `--speculative-adaptive`, re-read the adaptive policy (the `--speculative-adaptive-config` format plus `"version"`) from this file when it changes, polled at most every `AX_ADAPTIVE_LIVE_POLL_S` seconds (0.5). Only steps captured at boot are accepted; `<file>.ack` reports each reload and the verify batches per step under the previous policy. `benchmarks/sglang/optuna_spec.py` drives it |

B200 multi-user server for the 27B (tree at one request, chain rounds of width 16 / 8 with their own
CUDA graphs on `trtllm_mha`): see `benchmarks/sglang/run_stage1a.sh` for the full flag set
(`AX_CHAIN_ATTN=trtllm_mha AX_CHAIN_GRAPH_WIDTHS="16 8" AX_CHAIN_DRAFT_WIDTHS=8`, 16 slots bf16 or 32
NVFP4, prefill on `trtllm_mha`, tree verify on `triton`). Set `HYBRID=0` to use Triton
for the target, drafter and private chain runners.

Qwen3.8-Flash-Next with stock MTP and the ring fix (`AX_QSA_RING=16` is the launch default for
Qwen4-Exp; it is spelled out here because SGLang 0.5.22 needs it):

```bash
AX_QSA_RING=16 ax-engine-sglang serve RadixArk/Qwen3.8-Flash-Next-NVFP4 \
  --speculative-algorithm EAGLE --speculative-num-steps 7 --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 8
```

The measurement lanes `axtree<spec>` (venv SGLang) and `axotree<spec>` (0.5.22 overlay) in
`benchmarks/sglang/run_tree_plugin.sh` run the standalone plugin's DFlash tree configuration.
The `axtree` lanes use `AXSITE` and the venv. Lattice lanes use DFlash2 scores
and can run without an n-gram table.

### GDN tree verification on Thor

For the mixed Tendem NVFP4 drafter and Qwen3.8-27B NVFP4 target,
the [Thor launcher](../benchmarks/sglang/run_tendem_thor.sh) sets the
chain widths and SSM positions before loading the plugin. From the
repository root, set `TARGET` and `DRAFT` to the checkpoint directories
and run `bash benchmarks/sglang/run_tendem_thor.sh doctor 4` to inspect
the settings. Replace `doctor` with `serve` to start the loopback
server. Use `8` for the eight-slot configuration.

For the repeatability tests, append `deterministic` after the slot
count. For example, use
`bash benchmarks/sglang/run_tendem_thor.sh serve 8 deterministic`.
This requests Triton attention and 32 verification nodes at every
batch size. On the tested 1.0.0 runtime, 64-token pages aligned the
partial prefills for 1,024-token chunks. The server allocates 4,608
KV positions per slot, including a 512-position speculative reserve.
Use `deterministic-unchunked` for the control with unit pages and
4,160 positions per slot. Test both on your own long prompts.
The default throughput profile uses 512-token chunks and can switch
to 16 nodes at batch five. All four profiles keep a 4,096-token
context. Even with deterministic inference, the tree's greedy
replies can differ from [target-only generation](../results/thor_nvfp4_hotpath/REPORT.md#matching-the-target-only-server).

Use the original BF16 tiles on Tendem. The
[smaller-tile experiment](../results/thor_nvfp4_hotpath/REPORT.md#tendem-with-smaller-bf16-tiles)
slowed eight-client throughput. The `AX_THOR_BF16_TILES` switch
applies only to Qwen4.

Keep traffic on the deterministic tree greedy-only when repeatability
matters. [Sampled peers](../results/thor_nvfp4_hotpath/REPORT.md#tendem-with-sampled-peers)
switch the whole batch to chain verification. The measured greedy
replies changed even when sampled peers left after four tokens.
Log probabilities, grammars and custom processors can also prevent
the tree from running.

For mixed traffic, try
`bash benchmarks/sglang/run_tendem_thor.sh serve 8 mixed` or use
four slots. This uses native DFlash2 on SGLang 1.0.0, one SM110,
GDN replay, deterministic Triton attention and a fixed width of
eight. It keeps the chunked profile's KV budget and prefill graphs.
`AX_DFLASH_MIXED_GREEDY=1` applies the greedy tie rule inside mixed
batches. The chain gives up the tree's greedy throughput and has its
own serial reference. Check your outputs with the
[mixed clients](../benchmarks/sglang/README.md#tendem-repeatability-on-jetson-thor)
before deploying. Restart with the previous profile to roll back.

The throughput launcher allocates 4,160 KV positions per slot for a
4,096-token context. The extra 64 positions cover speculative
allocation at the context limit with unit pages and up to 32 nodes.
Overriding `FC1_TREE_N=64` doubles that reserve and leaves the
16/32-node automatic batching policy. Check
[occupancy and recovery](../results/thor_nvfp4_hotpath/REPORT.md#occupancy-at-the-context-limit)
with your own workload before reducing the pool.

For an eligible SM110 tree launch with deterministic inference, AX
declares its automatic Triton backend before SGLang chooses a
deterministic backend. For this
single-GPU NVFP4 pair it also defaults
`SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0`. The DeepGEMM
build on the tested image rejects SM110 during warmup, even with
Triton attention. Explicit matmul, attention, node policy and prefill
settings still take precedence in the general launcher. See the [boundary tests](../results/thor_nvfp4_hotpath/REPORT.md#chunked-prefill-and-output-differences).

For DFlash2, the single-request and batched tree graphs read the sampler's
live lattice buffers. If the sampler or its captured storage changes, AX
stops the request and asks for both graphs to be rebuilt. This protects
against replaying stale lattice data.

Use `AX_BTREE_FUSED_BUILD=1` to try Triton beam expansion and tree
construction on SM110. It keeps PyTorch's top-k tie order and supports
one to eight requests, 16 or 32 nodes, 15 draft positions and 16 candidates
per position. The first build checks the result against PyTorch before
graph capture. A mismatch disables the kernel for that graph. Other
shapes, eager builders, forced greedy spines, branch limits below 15 and
the compiled single-request builder retain their existing search.
Set `FC1_COMPILE_BUILD=0` explicitly to try the kernel at one request.
The fused search defaults to off. See the
[search timings and end-to-end comparisons](../results/thor_nvfp4_hotpath/REPORT.md).

On matching SM110 lattice tree launches, AX selects three kernel settings
independently. The parity profiles do not enable them automatically.

With `AX_GDN_TREE_CONV=1`, one warp shares convolution weights across four
nodes and 64 channels. Every node gathers its own ancestors and saves its
own history. This applies to one to eight requests with 16 or 32 nodes,
the bias-free 10,240-channel BF16 projection with a 16,384-element row
pitch, and dense three-column history windows. Set `AX_GDN_TREE_CONV=0`
to process one node at a time. The chain setting `AX_GDN_VERIFY_CONV`
is independent.

With `AX_GDN_TREE_FINISH=1`, the fused GDN tree kernels on SM110 use four
warps for the final projection. Preparation and the triangular inverse keep
their original launch settings. This applies to 16 or 32 nodes and one to
eight requests with BF16 inputs, 16 key heads, 48 value heads, 128 channels
per head and FP32 state. At 32 nodes and four to eight requests each
block processes 128 value channels. Smaller launches retain the 64-channel tile.

`AX_GDN_TREE_FINISH=0` restores the original final projection.
`AX_GDN_VERIFY_TILES` controls the replay ring and convolution separately.

The independent experiment `AX_GDN_TREE_INVERSE=1` reads each diagonal
row directly during forward substitution on the same SM110 tree shapes.
It preserves the four-warp launch and the 32-node merge. The original
inverse remains the default, including for 64 nodes.

When the same launches set `AX_SSM_POSITIONS` to a positive value,
`AX_GDN_TREE_SNAPSHOT=1` also tunes the in-place update of the accepted
state. A block writes 16 key rows and all 128 value columns. Each output
retains the original 32-position reduction. The wide tile requires 48
layers, contiguous 128 × 128 FP32 head matrices and a path width of at
most 16. Other shapes, intermediate states and prefix checkpoints keep
the 32 × 32 tile. Use `AX_GDN_TREE_SNAPSHOT=0` to disable this change
independently of tree verification.

### Tree verification lengths

With `AX_FAST=1`, single and batched trees can use SGLang 1.0.0's draft
KV reservation to size a Triton verification mask. This requires a full
mask with enough capacity, a backend that can run without CPU lengths and
a batch without a CPU mirror. The GPU packs the live rows using the actual
prefix of each request. The reservation stays out of the CPU mirror.

Backends such as FlashInfer need exact offsets. For overlapping decode,
AX can reuse the published lengths while the scheduler passes the same
request slots to both length lookups. AX reads back the device lengths
after a merge or filter rebuilds the indices, or when the mirror has yet
to be resolved. `AX_FAST=0` forces exact readback on tree rounds.

For diagnostics, `AX_CHECK=1` checks the published mirror or compares the
live GPU mask and its reservation against the exact prefixes.
`AX_FORCE_SYNC=1` inserts a CUDA synchronization in the Triton fast path
to measure the cost of waiting. Both switches affect timings.

### GDN prefill on SM100

The [B200 comparison](../results/b200_sglang_v1_speed/REPORT.md) used
`AX_GDN_PREFILL_GRAPH=0` with the published 1.0.0 wheel. Version 1.0.1
leaves the AX graph off by default. To test it, set `AX_GDN_PREFILL_GRAPH=1`
with breakable prefill graphs enabled. The v1 integration uses SGLang's
routed layer state and metadata refresh. It requires target-side FlashInfer
prefill, a contiguous fp32 state pool, contiguous convolution buffers and
the standard chunk size. Draft workers, unified memory, MIS, extra Mamba
checkpoints and external prefill bodies keep SGLang's native selection.

- `AX_GDN_PREFILL_GRAPH_KERNEL=break` launches FlashInfer between graph
  segments over the current sequences. The default table has eight slots
  and grows with `--max-running-requests` above eight.
- `AX_GDN_PREFILL_GRAPH_KERNEL=graph` captures FlashInfer over all table
  slots. Empty sequences use the static pool's reserved slot zero.
- `AX_GDN_PREFILL_GRAPH_SEQS` overrides the table capacity. Larger
  batches fall back to eager execution.

The [capture](../results/b200_gdn_prefill_graph/REPORT.md),
[segment](../results/b200_gdn_prefill_break/REPORT.md) and
[tree](../results/b200_tree_replay/REPORT.md) measurements used earlier
SGLang versions. On SGLang 1.0.0 one B200 gained 17.4% (replay 8) and 14.6%
(tree) at eight clients with the `break` kernel, over two server starts per
setting. The [v1 measurement](../results/b200_gdn_prefill_graph_v1/REPORT.md)
is small, so the graph stays off by default. To check the kernels, run
`python ax-engine-sglang/tests/gpu_gdn_prefill_graph.py` from the
repository root with the plugin installed. Only SM100-class devices
exercise FlashInfer in that check.

### Qwen4-35B-A3B native MTP3

`AX_QWEN4_MTP3=1` is an opt-in profile for the Qwen4-capable SGLang build
`0.5.24.dev1+gcd1dc28` (`cd1dc2840977f9a39c731442f09fcee9cabd2225`).
Use the native MTP head inside the target checkpoint. The profile
validates three draft steps, top-k one, and four verification positions
including the bonus slot, then leaves serving to SGLang's native worker.
It does not install AX optimization patches and makes no speed or
exact-output claim. The regular SGLang 1.0.1 installation pin is unchanged.

In an environment with the Qwen4 build already installed, install the AX
checkout without resolving its regular SGLang dependency. From the
repository root, preflight the launch with `doctor`, then use `serve`
with the same flags.

```bash
python -m pip install --no-deps ./ax-engine-sglang
AX_QWEN4_MTP3=1 ax-engine-sglang doctor /models/Qwen4-35B-A3B-NVFP4 \
  --speculative-algorithm NEXTN --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
```

[B200 results and reproduction](../results/qwen4_b200_mtp3/REPORT.md)

## Benchmark results

The landing page lists benchmarks by GPU: B200, H200, RTX PRO 6000,
GeForce RTX 5090, then Jetson Thor. Within each GPU it lists Qwen4-35B-A3B
with DFlash2 first, then Qwen3.8-27B, then Flash Next where it was measured.
The tables on this page are the Qwen3.8-27B records for B200, RTX PRO 6000,
RTX 5090, and Jetson Thor.
The [top-level README](../README.md#measured-throughput) summarizes the
current serving retest. The full tables are in
[Serving performance](../docs/performance.md).

### B200

Two studies, both greedy, SGLang 0.5.23, one B200. Read the serving retest
when comparing routes on the shared 128-token corpus. Read the earlier study
for concurrency up to 64 and for TensorRT-LLM 1.4. Jetson Thor is measured
separately. [Jetson Thor](#jetson-thor)

**Latest same-pod comparison with stock vLLM, one to eight clients.** Since
0.6.3 the tree server takes the SM100 launch defaults too (GDN prefill pool
and graph, replay chain rounds, ring verify views and conv). Output tok/s and
mean request time against four stock vLLM DFlash2 servers on the same pod
(code / math / chat, positive is faster):

| Lane | Servers | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock vLLM DFlash2, tok/s | 4 | 748.2 / 624.6 / 412.3 | 994.8 / 926.1 / 596.9 | 1,331.2 / 1,396.5 / 926.0 | 2,080.3 / 2,190.7 / 1,449.6 |
| AX GDN replay 8, tok/s | 5 | 858.7 / 761.3 / 470.7 | 1,254.0 / 1,273.3 / 757.8 | 2,075.7 / 2,224.2 / 1,348.2 | 3,087.0 / 3,434.8 / 2,128.8 |
| **AX tree 32, tok/s** | 4 | **1,087.7 / 870.3 / 501.6** | **1,312.2 / 1,327.2** / 754.1 | **2,162.6 / 2,259.4** / 1,310.0 | **3,295.9 / 3,494.4** / 2,088.3 |
| AX GDN replay 8 against vLLM | | +14.8 / +22.0 / +14.2% | +33.4 / +37.9 / +27.2% | +61.1 / +59.6 / +49.1% | +54.8 / +62.9 / +51.3% |
| **AX tree 32 against vLLM** | | **+45.6 / +39.5 / +21.7%** | +36.4 / +41.7 / +26.9% | +61.2 / +60.4 / +45.9% | +54.4 / +59.7 / +46.8% |
| AX tree 32 against AX GDN replay 8 | | +26.7 / +14.4 / +6.6% | +2.3 / +2.7 / −0.3% | +0.1 / +0.5 / −2.1% | −0.2 / −2.0 / −2.9% |

The tree launch is `--attention-backend triton --speculative-draft-attention-backend trtllm_mha
--chunked-prefill-size 8192` with `AX_CHAIN_WIDTH=8 AX_SSM_POSITIONS=8 AX_CHAIN_ATTN=trtllm_mha`; the
other settings come from the launch defaults. With the 0.6.2 defaults the same launch was 15-26%
behind replay 8 from two clients. vLLM ran 9-27% slower on this pod than the same build on the pod of
the next paragraph; against that pod's request times the tree server is +30.8 / +26.0 / +12.0% at one
client and +14.3 / +23.5 / +18.4% at eight. `--prefill-attention-backend trtllm_mha` adds 0.7 / 2.7 /
3.5% at one client and changes greedy outputs.
[B200 tree server report](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/b200_tree_replay/REPORT.md)

**Earlier same-pod comparison, replay 8.** With the SM100 launch defaults
(GDN verify tiles, views and conv, `AX_GDN_PREFILL_POOL`, `AX_GDN_PREFILL_GRAPH`),
AX GDN replay 8 ran 2,899.5 / 3,304.1 / 2,170.8 tok/s at eight clients, +9.6% /
+19.5% / +21.7% against five stock vLLM DFlash2 servers on the same pod, and
835.3 / 740.7 / 457.6 at one client (+0.3% / +7.2% / +2.1%); six AX servers.
Eight-client code tok/s follows one request with two greedy continuations
(sweeps read about 2,700 or 3,300 tok/s); a code request took 0.265 s on
average against 0.299 s on vLLM.
[Report](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/b200_gdn_prefill_break/REPORT.md)

**Serving retest, 128 tokens, eight slots, package 0.5.1.** Code / math /
chat output tok/s. The add-on used a 32-node tree at one request and a
width-eight chain when requests were grouped.

![B200 Qwen3.8-27B NVFP4 serving retest at one and eight clients, with stock AR, stock DFlash2, AX tree/chain, and AX GDN replay.](https://raw.githubusercontent.com/defai-digital/ax-engine-sglang/main/docs/figures/b200-27b-nvfp4-serving-retest.svg)

| Clients | Stock DFlash2 | AX tree/chain | AX GDN replay |
|---:|---:|---:|---:|
| 1 | 448.5 / 408.1 / 281.3 | 632.5 / 516.5 / 333.8 | 456.6 / 415.3 / 286.6 |
| 8 | 1,438.4 / 1,172.9 / 903.2 | 1,503.0 / 1,206.6 / 790.1 | 1,599.5 / 1,428.3 / 949.6 |

GDN replay led at eight clients by 11.2% / 21.8% / 5.1%.
[Retest](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/blackwell_nvfp4_serving_retest/REPORT.md)

**Earlier 1,024-token study.** 64 prompts per family. Full records:
[dual attention backend](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/decisions/2026-11-16-dual-attention-backend.md),
[Flash-Next](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/decisions/2026-11-17-qwen38-flash-next-feasibility.md).

![B200 NVFP4 throughput for stock DFlash2 and the add-on at concurrency 1 and 16.](https://raw.githubusercontent.com/defai-digital/ax-engine-sglang/main/docs/figures/b200-27b-nvfp4-throughput.svg)

| Model | Mode | Result vs. stock SGLang |
|---|---|---|
| Qwen3.8-Flash-Next NVFP4 | stock MTP 7 + `AX_QSA_RING=16` vs. stock MTP 3 | code 1.22x-1.30x, math 1.05x-1.15x, chat 0.80x-0.86x |
| Qwen3.8-27B bf16 | tree at 1 request, chain width 8 / 16 above (16 slots) | c = 1: 1.09x-1.15x vs. the faster stock block; c = 2-16: 0.93x-1.09x |
| Qwen3.8-27B NVFP4 | tree at 1 request, chain width 8 / 16 above (32-64 slots) | c = 1: code 1.42x, math 1.33x, chat 1.14x; c = 2-64: 1.01x-1.21x |
| Qwen3.8-27B, both | vs. TensorRT-LLM 1.4 DFlash2 | c = 1: 1.07x-1.72x; c = 16 chat 0.81x-0.90x (engine round cost) |
| Qwen3.8-27B, both | tree 32 vs. TensorRT Edge-LLM 0.12.0 DDTree 32 on Jetson Thor | c = 1: code 1.54x-1.58x, math 1.31x-1.37x, chat 1.01x |

Correctness checks: greedy token identity against the plugin's earlier builds (192 / 192), fp32
teacher audit at the stock mismatch rate, stress runs with aborts, sampled tree verify matching plain
decoding on 28 / 28 distribution tests (bf16), QSA ring consistency check (Flash-Next).

Limits:
- Tree rounds serve one greedy request without grammar or logprobs, one sampled request with
  `AX_TREE_SAMPLING=1` (the default on Jetson Thor), and greedy batches with `AX_BTREE`. Every other
  batch, and a request longer than `AX_TREE_MAX_CONTEXT`, runs a stock DFlash2 chain round.
- Tested targets: Qwen3.5-9B and Qwen3.8-27B (Gated-DeltaNet hybrids). On Qwen3.8-Flash-Next
  (Qwen4-Exp) only the QSA ring fix applies; SGLang does not expose its aux hidden states (needed by
  DFlash2) and the tree needs the PLE n-gram context.
- MTP 12 on Flash-Next needs `--max-running-requests 32` (the GDN state pool grows with the draft
  length). Wider MTP is slower on chat; choose the step count per workload.

### RTX PRO 6000

The AX tree route loads the AutomatosX Tendem NVFP4 DFlash2 drafter directly on SGLang 0.5.23. It reads the checkpoint's ModelOpt configuration to load packed MLP weights and BF16 attention and selector weights. Pass the checkpoint to `--speculative-draft-model-path`. [Tendem launch and cross-engine measurements](../results/rtx_pro_6000_tendem/REPORT.md)

A drafter repository may carry an optional `tendem.json` pairing record (schema
`tendem-pairing-v1`). When the launch names no draft-tokens flag, the record's
`serve.speculative_num_draft_tokens` becomes the draft block (and `FC1_DRAFT_BLOCK`) ahead of
the checkpoint's nested or top-level `block_size`, so a Tendem drafter trained on 16-token blocks launches correctly from
its name alone; an explicit flag still wins, and a contradicting `FC1_DRAFT_BLOCK` is refused. The
record's block reaches every derived default (replay eligibility, the tree block, the SM110
attention choice) exactly as if the flag had been given. An unreadable or missing record falls back
silently to the ordinary checkpoint/default rules (a hub error and an absent file look the same). The
launcher notes a target that differs from the record's `target.repo`/`target.revision` (a mismatch
is advisory, not an error) and prints every `requires` entry. A record with an unknown schema is
ignored with a note; without a record nothing changes. The parity and verified lanes keep their
measured block, and `AX_AUTO_DEFAULTS=0` ignores the record. `doctor` reports the record under `drafter.pairing`.

**Same-pod comparison with stock vLLM on the earlier DFlash2 corpus.** With the SM120 launch
defaults (GDN replay for the tree server's chain rounds and the three
verify kernels), the tree server led vLLM DFlash2 on every workload: 436.1 /
366.6 / 211.5 output tok/s at one client (+48.4 / +30.1 / +23.8%) and
1,403.7 / 1,340.6 / 826.2 at eight (+40.0 / +47.7 / +17.6%), eight servers
against six. Use the launch in
[Tree server with replay chain rounds](#tree-server-with-replay-chain-rounds).
[Report](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/rtx_pro_6000_tree_replay/REPORT.md)

The current single-request default is a 32-node tree (`FC1_TREE_N=32`).
On the earlier per-workload NVFP4 retest that tree led stock DFlash2 at one client
(324.7 / 270.9 / 152.2 against 229.3 / 188.5 / 125.2 output tok/s on code /
math / chat). At eight clients, accepted-prefix GDN replay led
(996.8 / 898.1 / 580.8). For that chain, set `AX_CHAIN_WIDTH=8`,
`AX_CHAIN_GRAPH_WIDTHS=8`, `AX_CHAIN_DRAFT_WIDTHS=8`, and
`AX_SSM_POSITIONS=8`.
[Retest](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/rtx_pro_6000_retest/REPORT.md)

An earlier sweep pooled ten frozen prompts. There a 64-node tree reached
**156.87 output tok/s** at **0.818 s median request latency** (2.88× packed
AR, 1.26× stock DFlash2). At eight requests, stock DFlash2 averaged
**489.86** tok/s and tree 32 with a width-eight chain averaged **484.78**.
Packed AR reached **388.29**. Tree 64 matched packed AR on one of ten
complete outputs per pass.
[Pooled sweep](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/rtx_27b_nvfp4_speed/REPORT.md)

On SGLang 0.5.23, `AX_QUALITY_PROFILE=verified` with `AX_TREE=0` and a draft
block of 8 matched serialized AR on RTX PRO 6000 at 128 and 1,024 tokens.
The profile rejects the tree route on that runtime and rejects all routes
on SGLang 1.0.x pending new qualification.

**Batched lattice trees.** `AX_BTREE=K` gives each of two to K greedy requests its own tree in one
target pass, in place of a chain round. With replay chain rounds it is the SM120 default
(`AX_BTREE = min(8, --max-running-requests)`): on the 128-token retest with 32-node trees and eight
slots, requests ran 28.0 / 19.3 / 13.0% faster at two clients, 19.8 / 14.9 / 3.2% at four and
3.4 / 4.8 / −0.9% at eight than on the same server with chain rounds (mean request time, four servers
against three),
with one-client outputs identical on 24 of 24 prompts and 0.7 GB more memory. 16-node trees were the
better batch tree from four clients (36.0 / 16.4 / 9.2% at four) and the worse one below; a node
count per batch size is not implemented.
[SM120 batched trees](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/sm120_batched_trees/REPORT.md)

The earlier study used 16-node trees on 200 prompts with 256 tokens: 395.1 / 678.8 tok/s at C2 / C4
against 336.6 / 536.8 for tree 16 with chain rounds (+17% / +26%), and 407.7 / 689.0 with
`AX_TREE_TEMP=1.55`. SGLang's native GDN tree kernels (`AX_BTREE_NATIVE=1`) gained 0-2%.
[Batched trees](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/rtx_pro_6000_tree_width/REPORT.md)

![RTX PRO 6000 batched lattice trees at one, two and four requests.](https://raw.githubusercontent.com/defai-digital/ax-engine-sglang/main/docs/figures/rtx-pro-6000-27b-batched-trees.svg)

### RTX 5090

One 32 GB RTX 5090 fits the 27B NVFP4 tree lanes with two slots, 4,096 KV tokens and
`AX_SSM_POSITIONS=8` (`--mem-fraction-static 0.94 --chunked-prefill-size 512`).

**Latest same-pod comparison with stock vLLM** (128-token retest, code / math / chat). The SM120
launch defaults give this launch replay chain rounds and batched trees (`AX_BTREE=2`):

| Lane | Servers | Output tok/s, 1 client | Output tok/s, 2 clients | Request time against vLLM, 1 client | 2 clients |
|---|---:|---:|---:|---:|---:|
| Stock vLLM DFlash2 | 3 | 328.2 / 281.2 / 183.5 | 511.3 / 483.8 / 301.5 | | |
| Stock SGLang DFlash2 | 2 | 352.4 / 287.2 / 172.8 | 473.9 / 475.8 / 284.0 | +7.4 / +2.2 / −5.8% | −3.1 / +0.6 / −6.2% |
| AX tree 32, chain rounds (0.6.2 default) | 5 | 459.0 / 372.5 / 221.5 | 514.4 / 518.0 / 301.9 | +39.9 / +32.5 / +20.7% | +4.2 / +7.1 / −0.4% |
| **AX tree 32, batched trees (default)** | 5 | **458.8 / 372.1 / 221.2** | **646.0 / 655.0 / 356.4** | **+39.8 / +32.3 / +20.6%** | **+33.8 / +36.1 / +19.0%** |

The batched launch peaks at 28.9 GB; with four slots and 8,192 KV tokens it peaks at 30.1 GB and
serves four clients 8.4 / 18.3 / 11.8% faster than chain rounds by mean request time. A tree server with
state snapshots did not start with four slots.
[SM120 batched trees](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/sm120_batched_trees/REPORT.md#rtx-5090)

An earlier study, with `AX_TREE_TEMP=1.55`, 200 prompts and 256 tokens, output tok/s:

| Route | C1 | C2 |
|---|---:|---:|
| AX GDN replay, DFlash2 chain 16 | 187.6 | 338.5 |
| AX tree 16, chain 8 above one request | 220.4 | 307.7 |
| AX tree 32 (`FC1_TREE_N=32`) | **237.8** | 310.6 |
| AX batched trees (`AX_BTREE=2`) | 220.2 | **370.6** |

That study used 16-node batched trees. The fused kernels now also run 32-
and 64-node trees, so one server can keep tree 32 when one request is live
and when two are live. [RTX 5090 results](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/rtx_pro_6000_tree_width/REPORT.md#5-rtx-5090-low-concurrency)

![RTX 5090 trees at one and two requests.](https://raw.githubusercontent.com/defai-digital/ax-engine-sglang/main/docs/figures/rtx-5090-27b-batched-trees.svg)

### Jetson Thor

Jetson Thor (SM 11.0, aarch64, 122 GB unified memory) runs the same commands as above on
`lmsysorg/sglang:v0.5.23-cu130`; the launch defaults detect SM110. Measured single-request output
throughput (greedy, 12 prompts, 512 tokens; 27B bf16: 8 prompts, 384 tokens), code / math / chat:

![Jetson Thor throughput for stock SGLang, TensorRT Edge-LLM and the add-on, grouped by BF16 or NVFP4 and prompt family.](https://raw.githubusercontent.com/defai-digital/ax-engine-sglang/main/docs/figures/jetson-thor-27b-throughput.svg)

| Target | AR | Stock chain 16 | TensorRT Edge-LLM DDTree 32 | ax-engine-sglang tree |
|---|---|---|---|---|
| Qwen3.8-27B bf16 | 4.6 / 4.6 / 4.6 | 43.1 / 29.6 / 12.5 | 30.1 / 28.8 / 18.2 | 47.5 / 37.6 / 18.3 |
| Qwen3.8-27B NVFP4 | 13.4 / 13.5 / 13.5 | 93.7 / 73.5 / 30.8 | 70.6 / 68.7 / 43.7 | 113.2 / 94.7 / 47.5 |
| Qwen3.5-9B bf16 | 14.8 / 14.9 / 14.9 | 118.7 / 78.0 / 31.3 | not run | 125.5 / 98.2 / 46.2 |

The SGLang rows use FlashInfer attention, except the NVFP4 tree, which ran with Triton attention
(three servers in the table), the default from 0.6.5 to 1.1.0. With FlashInfer attention, the
default now, it reached 108.8 / 93.8 / 44.3 with different greedy outputs. The NVFP4 chain 16,
DDTree 32 and tree columns are the
November 29 rerun on one host ([report](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/thor_batched_trees/REPORT.md)). Since 0.6.4 the launch defaults on SM110 also turn on replay chain rounds
and batched trees: with eight slots, two to eight clients are served 22-46% faster by mean request
time than by the 0.6.3 default, and 16-45% faster than by stock vLLM DFlash2 on the same host
(22-45% with Triton attention).
TensorRT Edge-LLM 0.12.0 served the same
checkpoints, drafter and prompts; its AR matched SGLang AR. On Flash Next NVFP4 its MTP3 ran 6%
below stock SGLang MTP3. [Edge-LLM results](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/edgellm_thor/REPORT.md). Full tables (Triton, vLLM, MTP, teacher checks) and the
two-host Flash-Next run are in the [Thor report](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/reports/2026-11-19-jetson-thor.md).

#### Attention backend on Jetson Thor

Since 1.1.1, the Qwen3.8-27B NVFP4 tree server on SM110 starts with SGLang's FlashInfer attention
again. Versions 0.6.5 to 1.1.0 chose Triton. On those versions add `--attention-backend flashinfer`
for long contexts.

One Thor ran both with one client and about 100,000 cached tokens in context (two sessions, 512
output tokens a turn, four turns per setting):

| Mean seconds per turn | Stock SGLang, block 8 | `--ax-auto`, Triton | `--ax-auto`, FlashInfer |
|---|---:|---:|---:|
| Temperature 0.55 | 15.59 | 22.13 | 14.20 |
| Temperature 1.0 | 17.25 | 24.35 | 15.52 |
| Greedy | 15.76 | 30.72 | 16.54 |
| Loading 98,304 tokens | 116.0 | 143.6 | 116.3 |

The gap between the two AX columns is far above the spread between sessions. The gap between
FlashInfer and stock SGLang is not, so this run does not show AX ahead at this length.

With short prompts Triton was 1.3 to 4.9% faster by mean request time (120 prompts per workload,
[report](../results/thor_batched_trees/REPORT.md#triton-attention)). With eight clients and 24,576
cached tokens a request, mean request time was 64.7% and 62.1% better with FlashInfer on two Thors.

Batches of five or more requests keep the 16-node trees that came with Triton in 0.7.0. They help
with FlashInfer attention too: +4.3% and +5.0% at eight clients with short prompts, +14.1% and +14.4%
at 24,576 cached tokens ([report](../results/thor_batched_trees/REPORT.md#the-table-with-flashinfer-attention)).
If every request is short, `--attention-backend triton` gives the launch of 1.1.0 back.

Settings that differ from a discrete GPU:

- `--mem-fraction-static` is a fraction of the memory free at start-up, and CUDA's free figure on
  Jetson excludes page cache. Drop the page cache before starting the server
  (`sync; echo 3 > /proc/sys/vm/drop_caches` as root) and pass
  `--mem-fraction-static 0.70 --chunked-prefill-size 2048` for the 9B and the 27B NVFP4, `0.80`
  for the 27B bf16. With other services holding about half of the memory, `0.70` still serves the
  9B and the 27B NVFP4 tree (about 87k KV tokens on the 27B NVFP4).
- Stock MTP on the 27B bf16 also needs `--max-running-requests 4`: the Gated-DeltaNet state pool
  for the default request count leaves no KV cache.
- One Thor served Qwen3.8-Flash-Next NVFP4 with the FP8 PLE table on NVMe
  using `--ple-offload-embedding --ple-offload-backend file`. The study
  used an 8,192-token KV pool and up to four simultaneous client requests.
  [Single-Thor memory settings and adaptive MTP results](../docs/reports/2026-11-21-flash-next-single-thor.md)
- The two-host Flash Next NVFP4 run used SGLang pipeline parallelism
  (`--pp-size 2 --nnodes 2 --dist-init-addr <rank-0 host>:29500
  --node-rank {0,1}`, `SGLANG_PP_LAYER_PARTITION=4,44`, `--mem-fraction-static 0.90`,
  `--max-running-requests 4`, and `SGLANG_ENABLE_PP_SPEC=1` for MTP), each host loading a stage
  directory that lists only its own shards. Without InfiniBand, set `NCCL_IB_DISABLE=1` and
  `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` to the Ethernet interface. The report gives the
  coordinator script. Flash-Next bf16 does not fit two Thors.
- NVFP4 targets: a fresh prefill and AR decoding disagree on about 3% of tokens on SM110, for
  stock AR as well, so greedy identity and the teacher check cannot qualify NVFP4 routes on Thor.
  Qualify exact-output requirements on bf16.

Also measured on Thor with the 9B: sampled tree verify (`AX_TREE_SAMPLING=1`) matched stock AR
on 28 of 28 distribution tests, as it did with the 27B in BF16 on 1.2.0. With the 27B in NVFP4,
tree and chain rounds both differ slightly from AR, because the NVFP4 kernels compute other
probabilities for other row counts
([checks](../results/tree_context_crossover/REPORT.md#the-120-defaults)). A 9B server with
`--max-running-requests 4` passed the mixed
request and stress checks (2,000 requests, 178 cancelled) at the stock DFlash rate for two and
four requests. Not qualified on Thor: `AX_EAGLE_JOINT_SAMPLING` and `AX_DFLASH_JOINT_SAMPLING`
on a served model (their kernel-level checks pass on SM110), and `AX_QSA_STABLE_TOPK` on a
served model. The CUDA checks used in the Thor report passed on SM110. The NVFP4 parity check
requires SM120.

## Launch check, quality profile and adaptive chain width

`ax-engine-sglang doctor` applies the launcher's rules to the target's and
drafter's `config.json` without loading weights or starting SGLang. It takes
the model and the speculative flags of the launch and reads the same `AX_*`
variables. `--sm 12.0` checks another GPU's compute capability and `--json`
prints the report for scripts. Flags outside the launch rules, such as
`--port`, are listed as not checked. The command exits with status 1 when the launch
would be refused.

```bash
ax-engine-sglang doctor RadixArk/Qwen3.8-27B-NVFP4 \
  --speculative-algorithm FC1_DFLASH_TREE \
  --speculative-draft-model-path incoai/Qwen3.8-27B-DFlash2 \
  --speculative-num-draft-tokens 16
```

The report gives `supported`, `experimental` or `unsupported`, the derived
settings, the exact-output qualification of the GPU, target and route, and
whether the launch could use GDN replay. It claims exact output only for a
verified-profile launch the launcher would start: a verified launch it
reports as unsupported makes no claim. It does not estimate GPU memory.

| Variable | Meaning |
|---|---|
| `AX_QUALITY_PROFILE=verified` | run the parity path (`AX_NVFP4_VERIFY_PARITY=1` and its defaults) and refuse to start unless `qualification.py` lists an exact-output measurement for the SGLang runtime, GPU, target and route. The existing measurements cover SGLang 0.5.23 only, so this profile currently refuses SGLang 1.0.0. For the historical 0.5.23 lane it sets the measured configuration and refuses other values. Speculative serving needs the chain route: `AX_TREE=0` with `--speculative-num-draft-tokens 8` (the launcher sets `FC1_TREE_N=8` and `AX_CHAIN_WIDTH=8`); the tree route is refused. Every route: `--chunked-prefill-size 4096` (larger is accepted) and `--disable-prefill-cuda-graph`; `AX_TREE_SAMPLING=1` is refused. The launcher prints how many sequences were measured and the conditions of the measurement |
| `AX_QUALITY_PROFILE=fast` | the launcher prints that the launch makes no exact-output claim; refuses `AX_NVFP4_VERIFY_PARITY=1` |
| `AX_CHAIN_WIDTH_BY_BATCH` | chain width by the number of requests in the round, as `requests:width` entries from 1 request upwards: `1:16,4:8` verifies 16 tokens with up to three requests and 8 with four or more. Every width needs a graph in `AX_CHAIN_GRAPH_WIDTHS`. Replaces `AX_CHAIN_WIDTH`; refuses `AX_CHAIN_SCHEDULE`, `AX_POLICY_MODE=adaptive`, `AX_NVFP4_VERIFY_PARITY=1`, the verified profile, `--dp-size` above 1 and `--disable-decode-cuda-graph`. Needs `--max-running-requests` above 1 to have an effect. The doctor reports it as experimental. `1:16,4:8` and `1:16,5:8` were measured on RTX PRO 6000 (below) |
| `AX_POLICY_MODE=adaptive` | experimental: choose each chain round's width among `AX_CHAIN_GRAPH_WIDTHS` (at least two) from measured accepted tokens and round time, per batch-size group. `AX_CHAIN_WIDTH`, else the widest graph width, serves until every width is measured. One GPU (TP1, PP1, DP1). Refuses `AX_CHAIN_SCHEDULE`, `AX_NVFP4_VERIFY_PARITY=1`, `AX_GDN_CHAIN_REPLAY=1`, `--speculative-adaptive` and a graph width above the draft block |
| `AX_ADAPTIVE_MIN_SAMPLES`, `AX_ADAPTIVE_MARGIN`, `AX_ADAPTIVE_COOLDOWN`, `AX_ADAPTIVE_EXPLORE` | adaptive policy: samples per width before a decision (32), gain needed to switch (0.08), rounds between switches (50), rounds between samples of the other widths (32) |

The historical SGLang 0.5.23 qualification rows cover Qwen3.8-27B NVFP4 on
SM120 (RTX 5090 and RTX PRO 6000). AR and chain 8 are `exact_measured`.
On an RTX PRO 6000 every sequence equalled the AR reference at concurrency
1, 2 and 8 (1,000 of 128 tokens, 120
of 1,024 tokens, ten distinct prompts). The tree route is `experimental`: it
matched for 128 tokens, and two of ten prompts differed in 1,024-token outputs.
See `docs/reports/2026-11-21-verified-profile-gate.md`.

On an RTX PRO 6000 the better fixed chain width depends on the batch. With 200
distinct prompts (256 tokens each, radix cache off, two sweeps), width 8 was
4.7% slower than width 16 with two requests, 3.0% faster with four and 9.8%
faster with eight. `AX_CHAIN_WIDTH_BY_BATCH="1:16,5:8"` with
`AX_CHAIN_GRAPH_WIDTHS="16 8"` matched width 16 with two requests (+1.4%) and
four (+0.3%) and was the fastest lane with eight (+10.6% over width 16), but
with four requests it still ran width 16, 2.6% below width 8.

`AX_CHAIN_WIDTH_BY_BATCH="1:16,4:8"` was within 1% of the better fixed
width with two, three, four and eight requests (+0.7% over width 16 with three,
−0.2% against width 8 with four) in a second fixed-concurrency comparison.
On mixed waves of 1, 2, 4, and 8 clients, fixed width 8 led at 445.6 tok/s
and the table reached 434.0. [Mixed-wave results](../results/rtx_pro_6000_hotpath_validation/REPORT.md#mixed-request-waves)

`1:16,3:8` was 1.8% below width 16 with
three requests, where width 16 is still slightly faster than width 8. A schedule alternating 31 rounds of width 16
with one of width 8 (two switches every 32 rounds) stayed within 1% of fixed
width 16, so switches at that rate cost nothing measurable.

Compare widths on many distinct prompts. Without the verified profile, greedy
outputs depend on the batch and the chain width, so the generated text and its
acceptance differ between lanes. On ten prompts the same schedule was 4% to 9%
below width 16 with two requests, a loss the 200 prompts did not reproduce.

The adaptive policy stays experimental and the default stays `static`. On the
200 prompts it was 2.3% below width 16 with two requests, 1.2% above width 8
with four (its two sweeps differed by 3%) and 0.6% below width 8 with eight. Its
choices appear under `adaptive` in the round statistics the worker prints every
1,000 rounds.

The same statistics count `tree_eligible`, the rounds the policy chose a tree
for, and `tree_fallback`, those verified as a chain because the drafter had no
folded sampler (`no_sampler`) or drafted without its CUDA graph
(`eager_draft`). The first fallback of each reason is also logged. A speed run
whose `tree + btree` falls short of `tree_eligible` did not measure the tree.

With the radix cache on, SGLang may run fewer requests than
`--max-running-requests`: it logs `max_running_requests is capped to N by the
mamba state cache`. Eight slots became three on a 97 GB GPU at
`--mem-fraction-static 0.82`; `--disable-radix-cache` or a larger
`--max-mamba-cache-size` restores them.

## Maintenance and validation

Startup parses and validates the tree/chain configuration before installing
upstream hooks. QSA/RNG fixes can load without constructing a DFlash worker;
tree hooks load when their flags or the custom algorithm request them.
Regular routes support SGLang 1.0.1. The [Qwen4 native MTP3 profile](#qwen4-35b-a3b-native-mtp3)
opts into a specific Qwen4 build. Earlier 0.5.x and 1.0.0 measurements do
not qualify 1.0.1. `AX_ALLOW_UNTESTED_SGLANG=1` permits an explicit porting
experiment for regular routes, subject to exact source-anchor checks.

Round policy is pure Python in `policy.py`. `runtime.py` keeps round decisions,
planning lengths and fused GDN buffers on each worker. Startup patches use
`compat.py` to restore replaced attributes on failure. SSM allocation and budget
hooks are compiled together before either replacement is published.
Tree rounds read fresh logits or a lattice from the drafter's sampler folded
into its CUDA graph. Eager drafts and draft graph misses use chain verification
for the round, including when the server was launched with the tree algorithm.
When chain verification keeps a prefix of a wider draft, it keeps the sampled
candidate IDs and proposal probabilities for those same positions.

The package owns `ax_fast.py` and `ax_lattice.py`; `benchmarks/sglang/dft_*.py` preserve the
older research imports. Legacy DForkTree overlays copy the package-owned files.
Shared commit fixtures and benchmark evidence schemas live in `../contracts/`;
see [maintenance boundaries](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/decisions/2026-11-17-maintenance-boundaries.md).

Run the CPU checks from the repository root. Install `setuptools>=77`, `wheel`,
`scipy` and `jsonschema` in the test environment, as in the CPU workflow.

```bash
python -m unittest discover -s ax-engine-sglang/tests -v
python scripts/check_engine_contracts.py --validate-schema
python scripts/check_engine_contracts.py --peer /path/to/ax-engine
python benchmarks/sglang/test_dft_lattice.py --plugin ax-engine-sglang/ax_engine_sglang
python benchmarks/sglang/test_paired_ci.py
```

CUDA checks include `benchmarks/sglang/test_dft_fast.py`, `benchmarks/sglang/test_tree_gdn.py`, and
`ax-engine-sglang/tests/gpu_runtime_check.py` (its header lists the flags).
`gpu_ple_offload_check.py` checks pinned-host PLE reads and CUDA replay, including
large offsets. `gpu_qsa_diagnostic_check.py` checks multimodal QSA diagnostics
against real ring-overwrite and RoPE-store negative controls.
`gpu_nvfp4_moe_check.py` checks SM110 (Jetson Thor) / SM120 CUTLASS weight preparation, nonzero MoE
execution and changed-input graph replay before loading Flash Next weights.
`scripts/check_model_regression.py --help` describes the bounded comparison
against an earlier checkout with local target/drafter checkpoints. It checks
greedy identity, mixed request types and post-request state reuse. Optional
`--stress-requests`, `--sampling-n`, `--sampling-seed` and `--long-context` controls
exercise cancellation, sampled distributions and longer contexts. The stress
check requires matching idle pool usage and an observed abort when cancellation
is enabled. Use
`--candidate-only --route ar|mtp3|mtp7|mtp12` for Flash Next, with a local model
and `--model-override` for pinned FP8 PLE on a 96 GB card. `--qsa-ring 16
--qsa-check --eager` enables the synchronous ring diagnostic. The runner refuses
Flash Next tree verification until PLE/QSA tree support exists. The RTX
development checks cover correctness and lifecycle behavior. See the
[RTX validation plan](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/decisions/2026-11-17-rtx-development-validation.md)
and [installed-wheel QA results](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/reports/2026-11-18-development-qa.md).
The independent RTX BF16 distribution control passes; the NVFP4 AR/chain
comparison fails and remains outside cross-route lossless qualification.

For Flash Next NVFP4 on SM110 (Jetson Thor) and SM120 the runner must be
`flashinfer_cutlass` for the target and the MTP draft. SGLang 0.5.23's automatic
NVFP4 MoE selection can prepare a different weight layout from the runner it
later chooses (`g1_scale_c` missing during graph warmup). The plugin's launch
defaults select CUTLASS when both are left at `auto`; benchmark harnesses still
pass the backends explicitly so they appear in the saved launch command.

Sampling defaults to the server RNG. Paired comparisons use `--server-seed` for
the baseline and the next seed for the candidate, and enforce
`sampling_dist_check.py compare A B --require-independent-seeds`. A single lane
uses the requested server seed unchanged and records
`sampling_comparison: not_run_single_lane`. Collection sidecars record the
effective seed mode, tokenized prompt hashes, and a hash of the completed sample file.
Request-seed collection requires `--candidate-only` and
`--enable-deterministic-inference`; correlated request-seed cohorts cannot be
used for the independent two-sample test. SGLang otherwise ignores that request
field. The distribution gate requires at least 10 samples per prompt in each
cohort and reports an inconclusive result when low expected counts force all
observed differences into one cell.

For failure diagnosis, `--repeat-reference` checks reference stability before
stress, and stress records retain the before/after token arrays.
`--candidate-only --keep-server-on-failure` keeps an owned failed server resident
and writes its process-group stop command to `retained-server.json`. Each model
run also saves a copy of the harness source for replay.

`AX_QSA_STABLE_TOPK=1` (runner: `--qsa-stable-topk`) selects a fixed-shape,
stable tensor-sort fallback for QSA on SM120, where the native deterministic
FilteredTopK path needs more shared memory than the device provides. A row with at most `topk` valid blocks returns all relative
indices in logical order, followed by `-1` padding, matching SGLang's short-row
kernel. If the entire score matrix fits, the fallback skips reading and sorting
scores. Longer rows select by descending score, prefer smaller relative indices
at a tied cutoff, and return the selected indices in ascending order as in
SGLang's deterministic QSA reference.
`gpu_qsa_topk_check.py` covers ragged rows, ties, replay and hook rollback (it also passes on
SM110; a served Flash-Next model with this option was not run on Jetson Thor).
On an RTX PRO 6000, the revised selector passed all three CUDA checks,
including graph replay with changed score and row-bound tensors. With full
decode graphs, `--enable-deterministic-inference` and this selector, Qwen4 AR
reproduced all 16 output tokens for 24/24 prompts within each of two fresh
launches and across both pairs of serial passes. Stock default AR reproduced
6/24 within its launch on the same pod.
[Run configuration and token comparisons](../results/qwen4_short_context/REPORT.md)
[Qwen4 selector checks](../results/qwen4_dflash2_followup/REPORT.md#deterministic-qsa-block-order)

`AX_EAGLE_JOINT_SAMPLING=1` matches AR's FlashInfer top-k/top-p filter during
target-only EAGLE verification on SGLang 0.5.23. Both filters use the original
probabilities. The option applies when both cutoffs are active and min-p is
disabled. NVFP4 model logits can still differ between AR and block verification.
SGLang 1.0.0 and 1.0.1 apply the same joint filter themselves, so the option
changes nothing there.
`gpu_eagle_sampling_check.py` checks the filter against FlashInfer's AR sampler.

`AX_DFLASH_JOINT_SAMPLING=1` (runner flag `--dflash-joint-sampling`) applies
FlashInfer AR's joint top-k/top-p filter to target probabilities in
`FC1_DFLASH_TREE` chain rounds. It keeps tokens tied at the top-k cutoff, which
SGLang's own filter drops. It applies when both cutoffs are active, min-p is
disabled and the batch has no seeded or watermarked request. Rejection sampling retains the drafter's
proposal probabilities, and sampling-mask capture uses the same target filter.
`gpu_dflash_sampling_check.py` checks the target support and frequencies against
the FlashInfer AR sampler on CUDA.

For the B200 Qwen3.8-27B NVFP4 sampled profile, use `--attention-backend
flashinfer --fp4-gemm-backend flashinfer_cutlass` with checkpoint-selected FP8
KV. Enable `AX_GDN_UNPACKED_DECODE=1` on the AR reference and
`AX_DFLASH_JOINT_SAMPLING=1` on the DFlash2 service with chain width 8. The
profile passed all 28 distribution checks at the specified cutoff. AR and
DFlash2 produced identical greedy token sequences for two of seven prompts.
[B200 retest and commands](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/reports/2026-11-18-b200-27b-nvfp4.md) ·
[Greedy token identity and logit example](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/reports/2026-11-18-b200-27b-nvfp4.md#greedy-follow-up)

The RTX PRO 6000 retest passed real NVFP4 serving and kernel checks. Recurrent
GDN tree and chain each matched four of seven greedy outputs against RTX AR.
[RTX PRO 6000 model and kernel results](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/reports/2026-11-19-rtx-27b-nvfp4.md)

For the dense Qwen3.8-27B NVFP4 checkpoint on SM100 and SM12x, the regression runner
accepts `--nvfp4-verify-parity` for AR, DFlash2 tree and chain.
It selects FlashInfer paged attention, CUTLASS NVFP4 and unpacked GDN.
The default per-tensor FP8 projection uses a fixed Triton tile in prefill,
decode and verification to keep the accumulation order stable. The serving
Python must be able to import `cutlass.cute` from NVIDIA CUTLASS DSL. Use the
option on both sides of a greedy comparison, because it changes the AR
numerical reference. `--nvfp4-parity-rows` (`AX_NVFP4_PARITY_ROWS`, default 0)
must also match on both sides. A value of 1, 2, 4 or 8 keeps SGLang's FP8 kernels
and pads AR decode and verification to groups of that many rows; that mode
matched only with one request in flight, and it needs SM12x. Version 1.1.0 refuses other values:
with 12 or 16 rows, cuBLASLt's CUDA 13.4 build changed a row's last bits with
its position in the group.

With the current source checkout on GeForce RTX 5090, AR, tree and chain
each matched the serialized AR reference on 100 of 100 fixed-length
requests with a 4,096-token prefill chunk limit. A 512-token limit changed
the 2,266-token prompt's output at concurrency two.
[RTX 5090 parity retest](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/rtx_5090_27b_nvfp4/REPORT.md#fp8-parity-retest)

When you launch a server yourself, `AX_NVFP4_VERIFY_PARITY=1` is enough. The launch defaults add FlashInfer attention, the CUTLASS NVFP4
GEMM and unpacked GDN decode, and disable FlashInfer autotune, which picks
GEMM tactics by row count, and the radix cache, which was not checked with
partial prefix hits. Prefill graphs stay on. With `FC1_DFLASH_TREE` they also select the
16-node tree, recurrent GDN verification with `FC1_FUSED=0` and the Triton
verify backend. Recurrent verification is one launch of SGLang's verify kernel
per layer, with a parent table that makes it match unpacked decode bit for bit.
`AX_SSM_POSITIONS=8` lets tree 64 run with eight slots: a tree round serves one
request and uses the whole capped snapshot buffer as one row. On SM12x, GDN
decode and verification use 8 value columns per program instead of SGLang's 32;
tiles of 8, 16 and 32 gave the same bits, and parity tree 32 rose from 120.05
to 131.58 tok/s alone with the same outputs. On SM100 (B200), both keep SGLang's
tile and run without Triton's multiply-add fusion, which rounded decode and
verification differently there. Plain chains keep a state snapshot per candidate
instead of SGLang 1.0.1's (u, k, g) tuples, whose replay had other last bits on a
B200. SM103 and SM107 are refused because they have not been measured. On 1.1.0 the eight-token chain matched decoding without
speculation on an RTX PRO 6000 on 180 of 180 outputs and the 16-node tree on 179 of 180. On a B200 both matched on every
output with one to three clients and on 94 of 100 at eight, where the reference did not repeat its own outputs.
[Exact-output checks on 1.1.0](https://github.com/defai-digital/ax-engine-sglang/blob/main/results/sglang_1_0_1_port/REPORT.md#exact-output-profile) A stock speculative algorithm, another attention or NVFP4 GEMM
backend, or `AX_CHAIN_ATTN` stops the launch, because those paths bypass the
matched verification. The earlier RTX PRO 6000 measurements used the generic
FP8 path and recorded matches at concurrency two, three and eight.
[RTX PRO 6000 fixed-length results](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/reports/2026-11-20-rtx-nvfp4-parity-forced-128.md) · [One-launch GDN results](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/reports/2026-11-20-rtx-nvfp4-parity-gdn-one-launch.md) · [Generic FP8 GEMM results](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/reports/2026-11-20-rtx-nvfp4-parity-invariant-gemm.md) · [Verification controls](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/reports/2026-11-19-rtx-nvfp4-parity.md) · [Row group results](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/reports/2026-11-20-rtx-nvfp4-parity-row-groups.md)

On the Flash Next AR reference server, `AX_GDN_UNPACKED_DECODE=1` selects
unpacked Triton Gated DeltaNet decode before CUDA graph capture. To reproduce
the AR profile through the plugin, set `SGLANG_PLUGINS=ax-engine` and
`AX_FI_OFFSET_FIX=0`. Both MTP7 configurations passed the 28 distribution checks
against the unpacked AR reference. The packed AR comparisons still fail.
[B200 sampling and throughput results](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/reports/2026-11-18-b200-eagle-sampling.md)

To avoid reloading unrelated target shards for Flash Next MTP, derive a compact
snapshot outside the repository with `scripts/prepare_flash_mtp.py --help`,
then pass it as `--mtp-draft`. The tool selects the loader's MTP/embedding names,
preserves model configuration and verifies every tensor's SHA-256 after writing.
It records the declared source revision in `derivation.json` and does not
requantize weights.

The [main deployment and logit report](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/reports/2026-11-18-main-deployment-and-nvfp4.md)
records clean-wheel GPU smokes and the unresolved NVFP4 AR/block-verification
differences on RTX PRO 6000, including native DFlash controls. The
[27B NVFP4 B200 retest](https://github.com/defai-digital/ax-engine-sglang/blob/main/docs/reports/2026-11-18-b200-27b-nvfp4.md) records
the follow-up attention and sampling controls. `scripts/nvfp4_forward_probe.py`
provides opt-in SGLang forward-hook factories and a matched-prefix analyzer.
Use eager execution and a single greedy request in flight; it rejects tree positions,
rejected speculative histories and incomplete/mismatched prompt sets. Its
synchronous replay probes preserve model outputs and are unsuitable for timing.
