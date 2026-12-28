# AX Engine for SGLang documentation

AX Engine for SGLang is AX Engine's CUDA edition for Linux amd64 and arm64
hosts with NVIDIA GPUs. Install the `ax-engine-sglang` Python package and run
`ax-engine-sglang serve` to start SGLang with the `ax-engine` plugin enabled.
[Quick start](../README.md#quick-start) · [How it works and why](design.md) · [Benchmarks](performance.md) · [Configuration reference](../ax-engine-sglang/README.md)

## Installation and release status

AX Engine 1.3.0 supports Python 3.11 and 3.12 and pins SGLang 1.0.1.
Get it from [PyPI](https://pypi.org/project/ax-engine-sglang/1.3.0/)
or the [GitHub release](https://github.com/defai-digital/ax-engine-sglang/releases/tag/v1.3.0).
This release adds [prebuilt kernel downloads](#prebuilt-flashinfer-kernels)
and [automatic memory settings for 32 GB GPUs](#upgrade-from-12x).

Version 1.1.0 has run on B200, H200, RTX PRO 6000, RTX 5090 and Jetson Thor
([checks and speed](../results/sglang_1_0_1_port/REPORT.md)). Version 1.0.1 pins
SGLang 1.0.0. The v0.8.3 release wheel is a separate legacy install that pins
SGLang 0.5.23. Use a CUDA 13-compatible NVIDIA driver.

| Environment | Install command |
|---|---|
| From source, in the root of a clone | `bash scripts/install.sh` checks the driver and Python, creates `.venv` or the directory you name, and installs the prebuilt kernels |
| Your own virtual environment, without a checkout | `python -m pip install --extra-index-url https://download.pytorch.org/whl/cu134 ax-engine-sglang==1.3.0 'torch==2.15.0+cu134'` |
| SGLang 1.0.0 | `python -m pip install ax-engine-sglang==1.0.1` |
| Existing SGLang 1.0.1 stack | `python -m pip install --no-deps ax-engine-sglang==1.3.0` |
| Legacy SGLang 0.5.23 deployment | `python -m pip install ./ax_engine_sglang-0.8.3-py3-none-any.whl` after downloading the [v0.8.3 release wheel](https://github.com/defai-digital/ax-engine-sglang/releases/download/v0.8.3/ax_engine_sglang-0.8.3-py3-none-any.whl). Add `--no-deps` if SGLang 0.5.23 is already installed. |

Run `ax-engine-sglang --version` to verify the install. `serve` forwards
SGLang server flags, enables AX and reports a startup error if AX fails to load.
[Launch defaults and checkpoint validation](../ax-engine-sglang/README.md#launch-defaults)

SGLang 1.0.1 is built and tested with PyTorch 2.15.0 for CUDA 13.4. PyPI's
build of that version uses CUDA 13.2, so the commands above add PyTorch's own
package index.

### Prebuilt FlashInfer kernels

On the first start FlashInfer compiles its large kernels. The FlashInfer project
publishes them ready to load, one package per GPU family. This installs the one
for your GPU:

```bash
ax-engine-sglang download-kernels
```

Run it again after an upgrade that changes FlashInfer or PyTorch: the package must
match both, and FlashInfer ignores one of another version. On a machine without the
GPU, such as an image build, name the GPU:
`ax-engine-sglang download-kernels --sm sm120`. The command runs
`python -m flashinfer install-jit-cache-wheel --mode minimal`, which also works
with AX 1.1.0 to 1.2.0.

| GPU | `--sm` |
|---|---|
| H100, H200 | `sm90` |
| B200 | `sm100` |
| B300 | `sm103` |
| RTX PRO 6000, RTX 5090 | `sm120` |
| Jetson Thor | `sm110` |

With empty caches, a first start took 12 to 34 minutes without the package,
depending on the GPU. With it, a B200 took under 7 minutes and an H200 under 4,
downloads not included. Compiling `topk` and `sampling` alone had taken about 17
minutes on the B200; the prebuilt ones loaded in 4 to 6 seconds. On a
Jetson Thor the package cut one first start from 29 to 13 minutes, and the lowest
available host memory rose from 13 to 22 GB
([check](../results/first_use_thor/REPORT.md)). Triton, CUTLASS and AX kernels still
compile on the first start. The RTX package was not run here.

To remove the package, also delete the `flashinfer_jit_cache` directory that
`pip uninstall` leaves in `site-packages`. FlashInfer 0.7.7 does not import with it.

### Upgrade from 1.2.x

The SGLang pin is unchanged. In a working 1.2.x environment, run
`python -m pip install --no-deps ax-engine-sglang==1.3.0`. Then run
`ax-engine-sglang download-kernels` if you want prebuilt FlashInfer kernels.
The source installer tries this automatically. Set `AX_KERNELS=0` to skip it.

On a single GPU with less than 36 GiB, `--ax-auto` now selects Tendem and
four request slots for Qwen3.8-27B NVFP4. Use `--ax-auto dflash2` for the
previous drafter with two slots. Both configurations share a limited token
pool across requests. Check the [memory settings](../README.md#gpu-memory)
before serving long prompts. Tensor and pipeline parallel launches with a
parallel size above one skip these defaults.

### Upgrade from 1.1.x

In addition to the [1.3.0 changes](#upgrade-from-12x), version 1.2.0
changed how the Qwen3.8-27B NVFP4 tree server runs on a Jetson Thor. A
sampled request that runs alone now gets tree rounds up to 65,536 tokens of
context, and a longer single request gets chain rounds, also a greedy one. Texts
can differ from 1.1.x, and NVFP4 token probabilities differ slightly between tree
rounds, chain rounds and plain decoding
([checks](../results/tree_context_crossover/REPORT.md#the-120-defaults)). Set
`AX_TREE_SAMPLING=0 AX_TREE_MAX_CONTEXT=0` to keep the 1.1.1 rounds.

### Upgrade from 1.0.x

Install 1.3.0 in a new virtual environment and keep the old one for rollback.
The upgrade also moves PyTorch from 2.14.1 to 2.15.0 and FlashInfer from
0.7.4 to 0.7.7. AX 1.1 through 1.3 refuse to start on SGLang 1.0.0.

These options changed:

| Option on AX 1.0.x | On AX 1.1 through 1.3 |
|---|---|
| `AX_MINIMAX_PP_EAGLE3=1` | Refused at startup. SGLang 1.0.1 changed the pipeline-parallel verify step that this option extends. Keep the old environment for it, or serve MiniMax M2.7 [without speculative decoding](minimax-thor.md). |
| `AX_SSM_CONV_SHARE` | Removed and ignored. The memory budget now uses the exact size of the convolution states. |
| `AX_SSM_POSITIONS` with `--enable-unified-memory` | Refused. Remove one of the two. |
| `AX_NVFP4_PARITY_ROWS` other than 0, 1, 2, 4 or 8 | Refused. With PyTorch's CUDA 13.4 build, groups of 12 and 16 rows no longer gave a row the same bits at every position. The default 0 is unchanged. |
| `AX_DFLASH_KV_GRAPH`, `AX_DFLASH_KV_DIRECT` or `AX_DFLASH_PLAN_REUSE` with `FC1_DFLASH_TREE` | Refused. They never took effect on the tree route. Use them with `--speculative-algorithm DFLASH`. |
| `AX_VERIFY_COMBINE` | New. On B200, chain rounds run one attention kernel of SGLang on four GPU threads per program instead of one, which removed a slowdown at eight clients. It changes the order of fp32 sums. `0` turns it off. |
| `AX_NVFP4_VERIFY_PARITY=1` | Now also runs on B200. Tree servers with it start again: on AX 1.0.x they stopped with an `AttributeError`. |
| `AX_DFLASH_KV_DIRECT=1` | Works again. On SGLang 1.0.0 it logged `fused prefix-direct KV append failed` and fell back to a slower write. |

On an RTX PRO 6000, greedy texts of batched requests can now change with the
order in which the requests arrive. Repeating a batch in the same order gives
the same texts. Speed at eight clients did not measurably change.
[Measurements](../results/sglang_1_0_1_port/REPORT.md#why-batched-outputs-now-depend-on-request-order)

### Upgrade from 0.8.x

Keep your old virtual environment for rollback and install 1.3.0 in a
new one. `--no-deps` does not upgrade an existing SGLang 0.5.23 stack.
Check both installed versions and the dependency set before starting a
server:

```bash
ax-engine-sglang --version
python -c 'from importlib.metadata import version; print(version("sglang"))'
python -m pip check
```

They should report `1.3.0` for AX and `1.0.1` for SGLang. Before reusing a launch,
run `ax-engine-sglang doctor` with the same model and speculative flags.
Some options from the older runtime do not carry over:

| Previous launch option | On SGLang 1.0.x |
|---|---|
| `AX_DRAFT_MODEL` | Not supported. Use a compatible DFlash2 drafter, or keep the old environment for AX Draft. |
| `AX_QUALITY_PROFILE=verified` | Refused because exact-output qualification is specific to SGLang 0.5.23. Use the old environment if that qualification is required. |
| `FC1_DFLASH_TREE` with `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1` or non-static `SGLANG_RAGGED_VERIFY_MODE` | Leave both unset. AX keeps the drafter's KV ring off for the tree, also where SGLang 1.0.1 would turn it on by itself. |
| `AX_GDN_CHAIN_REPLAY=1` with `--enable-unified-memory` | Disable unified memory or use a route without GDN chain replay. Replay also requires static verify windows and the default KV layout. |

Re-measure performance and output parity on the new runtime if either is
part of your deployment criteria. Use the earlier reports as references
for their recorded versions.

### Publishing a release

Push a version tag to the public `defai-digital/ax-engine-sglang` repository
to build and check the distributions. The workflow checks the tag against
the installed wheel version. To publish on PyPI, run the **Publish Python
package** workflow manually on that tag with `publish` enabled. Attach the wheel
and source distribution from that run to the GitHub release. [Release workflow](../.github/workflows/pypi.yml) · [GitHub releases](https://github.com/defai-digital/ax-engine-sglang/releases)

## Runtime boundaries

| Component | Responsibility |
|---|---|
| SGLang | Server and client-facing API, model loading, request batching, KV cache allocation and CUDA execution |
| AX Engine for SGLang | SGLang launch defaults, tree and chain speculative verification, GDN state handling and the Flash Next QSA pending-ring fix |
| AX Engine for Apple Silicon | The MLX inference runtime |
| AX Quant | AXQ model packs: MXFP for MLX and NVFP4 for NVIDIA GPUs |
| AX Serving | Fleet orchestration and NVIDIA/CUDA worker management |

This edition ports the acceleration approach into SGLang's execution
model. Both editions use target-verified speculative decoding and pin the
same speculative commit rules and benchmark record schema. The CUDA edition
uses SGLang-compatible target and draft checkpoints and executes SGLang's
CUDA path. The Apple Silicon edition uses its own MLX runtime and model
formats. [Shared contracts](../contracts/) · [AX Engine](https://github.com/defai-digital/ax-engine) · [AX Serving](https://github.com/defai-digital/ax-serving)

## Platforms

The supported deployment scope is Linux with NVIDIA CUDA on amd64
(`x86_64`) or arm64 (`aarch64`). SGLang 1.0.1 is the supported runtime for
the regular AX routes. The [opt-in Qwen4 MTP3 profile](../ax-engine-sglang/README.md#qwen4-35b-a3b-native-mtp3)
uses a pinned Qwen4 build. The benchmark reports apply only to their
recorded runtimes and configurations.

Support follows the CUDA compute capability. The measured board is the
run recorded here. H100 is the same Hopper SM90 target as H200 and takes
the same launch defaults, except that Humming is a default only on H200.
The recorded H200 runs are the package 0.5.1 cross-engine retest (27B BF16,
FP8, and NVFP4 through Marlin W4A16) and the later NVFP4 rerun, where
the launcher uses Humming on H200 when `humming-kernels==0.1.20` is installed.
An H100 keeps Marlin unless `AX_NVFP4_HUMMING=1` opts in; no H100 run is
recorded. B300 is SM103. The launcher reads the major compute capability,
so a B300 takes the SM100 launch defaults of a B200; its recorded run is
Flash Next BF16 on two GPUs from package 0.2.0. The Jetson row is SM110.

| Platform | Host | Capability | Supported GPUs | Measured board | Evidence |
|---|---|---|---|---|---|
| NVIDIA Hopper | Linux amd64 | SM90 | H100, H200 | H200 | [Tendem FA3 repair and batched trees](../results/b200_h200_rtx5090_tendem/REPORT.md#h200-follow-up) · [27B NVFP4 Humming rerun](../results/h200_humming/REPORT.md) · [27B BF16, FP8 and NVFP4 retest](../results/cross_engine_2026-11-25/REPORT.md#h200-qwen38-27b-bf16-fp8-and-nvfp4) · [SGLang 0.5.22 baselines](../results/track_a_stage0_h200/REPORT.md) |
| NVIDIA Blackwell | Linux amd64 | SM100 | B200 | B200 | [27B and Flash Next serving retest](../results/blackwell_nvfp4_serving_retest/REPORT.md) · [Dense NVFP4 verification](reports/2026-11-18-b200-27b-nvfp4.md) |
| | | SM103 | B300 | B300 SXM6 (two GPUs) | [Flash Next BF16 MTP, package 0.2.0](../results/b300-flash-next-bf16/REPORT.md) |
| | | SM120 | RTX PRO 6000, GeForce RTX 5090 | RTX PRO 6000 Blackwell Server Edition | [27B NVFP4 serving](reports/2026-11-19-rtx-27b-nvfp4.md) · [Speed sweep and launch commands](../results/rtx_27b_nvfp4_speed/REPORT.md) |
| | | SM120 | | GeForce RTX 5090 | [Qwen4-35B prefill retest](performance.md#geforce-rtx-5090--qwen4-35b-a3b-nvfp4) · [27B NVFP4 throughput and launch settings](../results/rtx_5090_27b_nvfp4/REPORT.md) |
| NVIDIA Jetson | Linux arm64 | SM110 | Jetson Thor | Jetson Thor | [Container, aarch64 kernel checks and model measurements](reports/2026-11-19-jetson-thor.md) · [Single-host Flash Next](reports/2026-11-21-flash-next-single-thor.md) · [TensorRT Edge-LLM comparison](../results/edgellm_thor/REPORT.md) |

Each report records its exact model, precision, CUDA stack and workload.
The Flash Next arm64 reports cover one Thor with the PLE table on NVMe
and two Thors with pipeline parallelism.

Version 1.0.1, on SGLang 1.0.0, started and answered requests with both `--ax-auto` drafters on
B200, H200, RTX PRO 6000, RTX 5090 and Jetson Thor. The RTX 5090 needed fewer
slots and extra memory flags. [Launch checks](../results/wheel_smoke_1.0.1/REPORT.md)

Version 1.1.0, on SGLang 1.0.1, did the same on all five.
[Checks and comparison with stock SGLang 1.0.1](../results/sglang_1_0_1_port/REPORT.md)

## Model routes

SGLang owns standard serving on Linux. Stock AR, MTP and built-in DFlash
are available according to SGLang's model and backend support. The add-on
adds the verification and attention paths listed here. Each validation
record applies to its checkpoint, GPU and serving configuration.

| Model family | Measured target precision | Add-on route | Evidence |
|---|---|---|---|
| Qwen3.5-9B (Gated DeltaNet) | BF16 | DFlash v1 tree on eligible single requests. The tree launcher takes a matching drafter and n-gram table | [Jetson Thor 9B benchmark](reports/2026-11-19-jetson-thor.md#2-qwen35-9b-bf16-dflash-drafter-z-labqwen35-9b-dflash) |
| Qwen3.8-27B dense (Gated DeltaNet) | BF16 and NVFP4 | DFlash2 tree for eligible single requests, with chains or batched trees for grouped requests. Eligible tree launches on SM100, SM110 and SM120 use accepted-prefix GDN replay by default for chain rounds. Use `doctor` to check the settings for your launch. | [Dense 27B performance](performance.md) |
| Qwen4-35B-A3B | NVFP4 | Opt-in native MTP3 on a pinned Qwen4 build. AX delegates to SGLang's MTP worker without its DFlash2 patches. | [B200 MTP3 results](../results/qwen4_b200_mtp3/REPORT.md) |
| Qwen3.8-Flash-Next (Qwen4-Exp) | BF16 and NVFP4 | SGLang MTP with the QSA pending-ring fix. DFlash2 stays unavailable: this target does not expose the auxiliary hidden states the drafter reads. BF16 needs two GPUs | [NVFP4 serving retest](../results/blackwell_nvfp4_serving_retest/REPORT.md) · [BF16 on two B200s](performance.md#qwen38-flash-next-bf16-mtp) · [Single Thor NVFP4](reports/2026-11-21-flash-next-single-thor.md) |
| MiniMax M2.7 | NVFP4 experts, BF16 KV | Opt-in W8A16 attention projections with native autoregressive PP2 on two Thor hosts | [Launch and precision scope](minimax-thor.md) · [Matched serving benchmark](../results/minimax_thor_speed/REPORT.md#pp2-autoregressive-serving-with-w8a16-attention) |

### NVFP4 deployment

Start with a checkpoint quantized for SGLang. The measured dense target is
`RadixArk/Qwen3.8-27B-NVFP4` with the BF16 drafter
`incoai/Qwen3.8-27B-DFlash2`. The target used FlashInfer CUTLASS NVFP4 GEMM
and an FP8 E4M3 KV cache. Choose the GEMM and attention backend from the
report for your GPU. Flash Next uses its own NVFP4 MoE and PLE settings.
[Current serving retest](../results/blackwell_nvfp4_serving_retest/REPORT.md) · [Earlier RTX sweep commands](../results/rtx_27b_nvfp4_speed/REPORT.md) · [Flash Next launch details](../ax-engine-sglang/README.md#maintenance-and-validation)

The target verifies each proposal on the configured numerical path. The
default speed profile uses batched verification. On SGLang 0.5.23,
`AX_QUALITY_PROFILE=verified` used matched AR and verification settings.
On RTX PRO 6000, AR and the width-eight chain matched serialized AR at
128 tokens and at 1,024 tokens.
The 16-node tree matched at 128 tokens and diverged on two of ten prompts
at 1,024 tokens, so the profile refuses it.
[Verified profile](../ax-engine-sglang/README.md#launch-check-quality-profile-and-adaptive-chain-width) · [Hot-path validation](../results/rtx_pro_6000_hotpath_validation/REPORT.md)

## Validate a deployment

Published benchmarks are ordered by GPU: B200, H200, RTX PRO 6000, GeForce RTX 5090, then Jetson Thor. Within each GPU, Qwen4-35B-A3B with DFlash2 comes first, then Qwen3.8-27B.
[Measured throughput](../README.md#measured-throughput)

- [SGLang 1.0.0 measurements on Jetson Thor](performance.md#sglang-100-on-jetson-thor)
  compare stock AR and DFlash2 with AX replay and tree. At eight clients,
  replay improved matched block-8 throughput by 22.0%. Stock block 8, Replay
  and Tree answered the same 32 of 33 targeted questions correctly. These
  answer-quality checks are separate from exact-output qualification.
- [Thor 1.0.0 Tendem refresh and QSFP tests](../results/thor_v1_refresh/REPORT.md)
  distinguish a two-host mean of standalone engines from two-node stock PP2.
  The report records the source revision, workload, and observed
  compatibility limits.
- [Dual-Thor MiniMax M2.7](performance.md#jetson-thor-minimax-m27-nvfp4)
  compares whole-replica AR throughput on stock SGLang 1.0.0 and the AX
  Engine 1.0.0 W8A16 projection option at one, two and four clients.
- `ax-engine-sglang doctor <model> <speculative flags>` applies the launch
  rules to a planned launch without loading weights. It reports whether the
  launch is supported, which settings it would derive, and whether that GPU,
  target, and route have an exact-output measurement.
- `AX_QUALITY_PROFILE=verified` refuses SGLang 1.0.x because the exact-output
  qualification only covers SGLang 0.5.23. On RTX PRO 6000, the historical
  AR and width-eight DFlash2 chain routes matched serialized AR at 128 and
  1,024 tokens. The profile refuses the tree route.
  [Gate report](reports/2026-11-21-verified-profile-gate.md)
- [SGLang 1.0.0 measurements on B200](performance.md#sglang-100-on-b200)
  compare stock AR and DFlash2 blocks 8 and 16 with AX Engine 1.0.0 replay
  and tree at 1, 2, 4 and 8 clients. Both AX routes needed
  `AX_GDN_PREFILL_GRAPH=0` to start on this B200.
- [Serving performance](performance.md) records stock AR, stock speculation
  and the add-on. Older campaigns are labeled by runtime, output length and
  slot count.
- [SGLang benchmark guide](../benchmarks/sglang/) covers baseline launches,
  mixed requests, cancellation, greedy token identity, and sampled distributions.
- [Regression runner](../scripts/check_model_regression.py) compares
  servers on the same model and inputs.
- [Benchmark evidence schema](../contracts/benchmark-result-v1.schema.json)
  records hardware, checkpoint, workload, and throughput.
- [Results history](results-history.md) records the research through
  2026-11-17 and points at the later serving campaigns. [Original NCM plan](plan.md)

### Installed-wheel smoke on Jetson Thor (v0.2.1)

The check below used the 0.2.1 candidate wheel. It shows that the installed
wheel, with no source checkout on the import path, could serve the dense
27B tree inside the pinned container. It does not validate the 1.0.0 checkout.

On 2026-11-20, the 0.2.1 candidate wheel was installed with `--no-deps` in
`lmsysorg/sglang:v0.5.23-cu130` on one Jetson Thor (Linux arm64, SM110).
The server started from `/tmp` with no source checkout on its import path.
The test used these cached checkpoint revisions.

| Role | Checkpoint | Revision |
|---|---|---|
| Target | `RadixArk/Qwen3.8-27B-NVFP4` | `319f741cce68d7914884900c138a1fbb70a42f30` |
| Drafter | `incoai/Qwen3.8-27B-DFlash2` | `015e795645c74b1a0eeef3b570031fb62e769bc5` |

Inside the pinned container, set `TARGET` and `DRAFTER` to the corresponding
local snapshot directories. These were the launch settings for the shared
GPU, with one active request, prefix cache disabled and CUDA graphs enabled.

```bash
unset SGLANG_PLUGINS
AX_ROUND_DUMP=/tmp/ax-wheel-rounds.jsonl ax-engine-sglang serve "$TARGET" \
  --speculative-algorithm FC1_DFLASH_TREE \
  --speculative-draft-model-path "$DRAFTER" \
  --speculative-num-draft-tokens 16 \
  --attention-backend flashinfer --disable-flashinfer-autotune --disable-radix-cache \
  --mem-fraction-static 0.75 --context-length 1024 --chunked-prefill-size 512 \
  --max-total-tokens 1024 --host 127.0.0.1 --port 30000
```

After warmup, send the greedy request from a second shell in the container.

```bash
curl --fail --max-time 60 http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"rid":"ax-wheel-021-verified-request","text":"Write a short Python function that returns the first n Fibonacci numbers.\n","sampling_params":{"temperature":0,"max_new_tokens":32,"ignore_eos":true}}'
```

The launch derived `AX_GDN_HEADS=48`, `AX_LATTICE=1` and
`FC1_DRAFT_BLOCK=16`. The request returned HTTP 200 and 32 completion tokens.
The trace for that request ID recorded six tree rounds. A second check with
`AX_GDN_HEADS=1` rejected the mismatched setting and reported the expected
value of 48 before loading model weights.

The tested artifact was `ax_engine_sglang-0.2.1-py3-none-any.whl` with SHA-256
`67e8765b99d949f0cfc1c51825c6cc73bce376795f9910831bac829e53ab7d97`.
