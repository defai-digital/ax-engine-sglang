<div align="center">

<img src="docs/images/ax-engine-banner.svg" alt="" width="100%">

# AX Engine for SGLang

[![CI](https://img.shields.io/github/actions/workflow/status/defai-digital/ax-engine-sglang/ci.yml?branch=main&label=CI)](https://github.com/defai-digital/ax-engine-sglang/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ax-engine-sglang?label=PyPI)](https://pypi.org/project/ax-engine-sglang/)
[![Linux](https://img.shields.io/badge/Linux-amd64%20%7C%20arm64-FCC624?logo=linux&logoColor=black)](#supported-platforms)
[![CUDA](https://img.shields.io/badge/CUDA-13-76B900?logo=nvidia&logoColor=white)](#quick-start)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

</div>

**AX Engine's Linux CUDA edition for NVIDIA Hopper, NVIDIA Blackwell, and the NVIDIA Jetson series.**

`ax-engine-sglang` is a Python add-on for SGLang. SGLang runs the server,
schedules requests, and executes the model on CUDA. The add-on changes
speculative verification: a DFlash tree for one eligible request, chain
verification when requests are grouped, and a QSA pending-ring fix so
Flash Next multi-token prediction can verify a longer draft. The target
model still decides every emitted token.

The [Apple Silicon edition](https://github.com/defai-digital/ax-engine)
runs on MLX. The editions share acceptance rules and the benchmark record
schema. Serving paths and checkpoints stay specific to each runtime.

[Documentation](docs/README.md) · [How it works](docs/design.md) · [Benchmarks](docs/performance.md) · [Related projects](#related-projects)

## Contents

- [Components and workflow](#components-and-workflow)
- [Quick start](#quick-start)
- [What it accelerates](#what-it-accelerates)
- [How a round is chosen](#how-a-round-is-chosen)
- [Supported platforms](#supported-platforms)
- [GPU memory](#gpu-memory)
- [Measured throughput](#measured-throughput): [B200](#b200) · [H200](#h200) · [RTX PRO 6000](#rtx-pro-6000) · [RTX 5090](#rtx-5090) · [Jetson Thor](#jetson-thor) · [Exact outputs](#exact-outputs)
- [Repository](#repository)
- [Related projects](#related-projects)
- [Contributing](#contributing)
- [Community](#community)
- [License](#license)

## Components and workflow

![SGLang owns HTTP, scheduling and CUDA execution. The AX add-on configures model routes. A speculative round schedules, drafts, verifies, and commits output.](docs/images/ax-engine-sglang-components.svg)

OpenAI-compatible clients and SGLang's client use the SGLang HTTP API.
The `ax-engine-sglang serve` command loads the plugin before SGLang resolves
its launch settings. SGLang owns scheduling,
model execution and streaming. AX supplies launch defaults and
route-specific extensions for dense Qwen trees, native Qwen4 DFlash2,
and Flash Next MTP. On a dense tree launch, each round selects a tree,
batched trees, or chains according to the batch and configuration.
[How it works](docs/design.md)

## Quick start

Use Python 3.11 or 3.12 on Linux with a Hopper (H100, H200), Blackwell
(B200, B300, RTX PRO 6000, RTX 5090) or Jetson Thor GPU and a CUDA
13-compatible driver. Version 1.1.0 pins SGLang 1.0.1 and has run on B200,
H200, RTX PRO 6000, RTX 5090 and Jetson Thor. The benchmarks below used the
SGLang versions they name.
[Checks and speed of 1.1.0](results/sglang_1_0_1_port/REPORT.md)

In a new virtual environment:

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu134 \
  ax-engine-sglang==1.1.0 'torch==2.15.0+cu134'
ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 --ax-auto
```

The extra index gives PyTorch's CUDA 13.4 build, the one SGLang 1.0.1 is built
and tested with. PyPI's own PyTorch 2.15.0 is built for CUDA 13.2. `--ax-auto`
picks the drafter and fills in the speculative flags for Qwen3.8-27B, with
eight request slots:

| Option | Drafter |
|---|---|
| `--ax-auto` or `--ax-auto dflash2` | `incoai/Qwen3.8-27B-DFlash2` |
| `--ax-auto tendem` | `AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4` for an NVFP4 target, `AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2` otherwise |

The first start downloads the target and the drafter and compiles GPU kernels.
With empty caches that took 12 to 34 minutes, depending on the GPU; later
starts took under five. With
[prebuilt FlashInfer kernels](docs/README.md#prebuilt-flashinfer-kernels) the first
start took under 7 minutes on a B200 and under 4 on an H200, downloads not
included. Flags you add yourself are kept, so `--max-running-requests 2` or a local
`--speculative-draft-model-path` works with it. A 32 GB card needs
[extra memory flags](#gpu-memory).
Use `ax-engine-sglang doctor` with the same arguments to see the full launch
without loading weights.
[What `--ax-auto` sets](ax-engine-sglang/README.md#automatic-launch)

To install from source, clone the repository and run the installer. It checks
the driver and the Python version, creates `.venv` and installs the checkout
with SGLang and the same PyTorch build:

```bash
git clone https://github.com/defai-digital/ax-engine-sglang.git
cd ax-engine-sglang
bash scripts/install.sh
source .venv/bin/activate
```

Use `--no-deps` only if SGLang 1.0.1 and the other dependencies are already
installed. For SGLang 1.0.0, install `ax-engine-sglang==1.0.1`. Keep SGLang 0.5.23 deployments on the separate
[v0.8.3 release wheel](https://github.com/defai-digital/ax-engine-sglang/releases/download/v0.8.3/ax_engine_sglang-0.8.3-py3-none-any.whl).
[Install matrix](docs/README.md#installation-and-release-status) · [Upgrade from 0.8.x](docs/README.md#upgrade-from-08x)

`serve` loads the AX plugin and forwards SGLang server flags. Without
`--ax-auto` you choose the speculative flags. The launch below serves one
request at a time unless you set `--max-running-requests`. Its target and
drafter were measured on B200, RTX PRO 6000, RTX 5090, and
Jetson Thor with the earlier SGLang 0.5.23 stack. At eight slots those runs
needed about 27 GB with replay and 39 GB with the tree, or 10 GB less for
the tree on SM100 and SM120.
[GPU memory](#gpu-memory)

```bash
ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 \
  --speculative-algorithm FC1_DFLASH_TREE \
  --speculative-draft-model-path incoai/Qwen3.8-27B-DFlash2 \
  --speculative-num-draft-tokens 16
```

In those SGLang 0.5.23 runs the launcher used a 32-node DFlash2 lattice
with fused verification. One eligible greedy request used the tree, and
grouped requests used a DFlash2 chain.
`ax-engine-sglang doctor` checks a planned launch against the same rules
and does not load weights.
[Launch defaults](ax-engine-sglang/README.md#launch-defaults)

## What it accelerates

Stock autoregressive decoding, MTP, and DFlash stay available wherever
SGLang supports them. The add-on adds these routes.

| Model | Measured precision | Add-on route |
|---|---|---|
| Qwen3.5-9B | BF16 | DFlash v1 tree on an eligible request |
| Qwen3.8-27B dense | BF16 and NVFP4 | DFlash2 tree for one eligible request, with batched trees or chains for grouped requests. Eligible SM110 and SM120 tree launches with GDN replay enable batched trees by default. On SM100, SM110 and SM120, supported tree launches use accepted-prefix replay for chain rounds |
| Qwen4-35B-A3B | NVFP4 | Native DFlash2 with the RadixArk BF16 drafter. AX derives BF16 draft KV and defaults to a four-token block on eligible single-GPU SM120 launches with four or eight slots when width is unset. The opt-in native MTP3 profile uses the checkpoint's own head. [DFlash2 launch](ax-engine-sglang/README.md#qwen4-35b-a3b-with-dflash2) · [MTP3 profile](ax-engine-sglang/README.md#qwen4-35b-a3b-native-mtp3) |
| Qwen3.8-Flash-Next (Qwen4-Exp) | BF16 and NVFP4 | SGLang MTP plus a QSA pending-ring fix. This target does not expose the auxiliary states DFlash2 reads, so the tree is unavailable. BF16 needs two GPUs |

A route is faster when the tokens accepted per target pass save more time
than drafting and verification add.
[Model routes](docs/README.md#model-routes) · [Design](docs/design.md)

## How a round is chosen

On the dense Qwen tree server, launch settings define the available
verification shapes. Each decode round selects a tree, batched trees, or
chains. Eligible SM110 and SM120 launches derive batched-tree defaults.
The adaptive tree-size and chain-width policies are opt-in and cannot run
together.

| Decision | Set by | Status |
|---|---|---|
| Shape of the round | Fixed rules. One eligible greedy request gets a tree. With `AX_BTREE=K`, a batch of 2 to K greedy requests gets one tree per request in one target pass. Every other batch gets a chain round | launch default; eligible SM110 and SM120 tree launches with GDN replay enable `AX_BTREE` |
| Tree size | `FC1_TREE_N`: 16, 32 or 64 nodes, one value for the whole launch | launch default of 32, the size in the serving tables. 16 and 64 are supported and were measured; 32 stayed the default |
| Tree size by batch size | `AX_BTREE_NODES_BY_BATCH`: a static table of `requests:nodes` entries, read once at launch. Entries are 16 or 32 nodes. It does not read acceptance or round time | Eligible Qwen3.8-27B NVFP4 launches use `2:32,5:16` on SM110 or `2:32,4:16` on SM120. Deterministic SM110 launches skip this default. `AX_BTREE_NODES_BY_BATCH=0` keeps the configured fixed size. See the [eligibility rules](ax-engine-sglang/README.md#launch-defaults) |
| Tree size from measurements | `AX_BTREE_NODES_BY_BATCH=adaptive`: each batch-size group (2, 3 to 4, 5 to 8 requests) runs its batched trees at 16 or 32 nodes, whichever commits more tokens per second. A 32-node round also counts what a 16-node tree would have committed, and short probes time the other size. The one-request tree keeps `FC1_TREE_N` | experimental, off by default, since 0.6.7. With eight slots on Jetson Thor, it improved mean request time at four and eight clients but slowed it at two. The static table `2:32,5:16` did better at eight clients |
| Chain width by batch size | `AX_CHAIN_WIDTH_BY_BATCH`: a static table of `requests:width` entries | experimental, off by default. Measured on RTX PRO 6000 |
| Chain width from measurements | `AX_POLICY_MODE=adaptive`: chooses each chain round's width from the accepted tokens and round time it measures, per batch-size group. It does not choose the tree size, and it cannot run with GDN replay, which the tree servers on SM100, SM110 and SM120 use by default | experimental, off by default |
| MTP draft length on Flash Next | SGLang's own `--speculative-adaptive`, which picks the draft length from observed acceptance; the add-on supplies the wider QSA ring that longer drafts need | SGLang feature, measured with the add-on on Jetson Thor |

[Settings](ax-engine-sglang/README.md#launch-defaults) · [Static tables and the adaptive chain width](ax-engine-sglang/README.md#launch-check-quality-profile-and-adaptive-chain-width) · [Tree size by batch on Jetson Thor](results/thor_batched_trees/REPORT.md#tree-size-by-batch-ax_btree_nodes_by_batch-experimental)

## Supported platforms

Support follows the CUDA compute capability. The measured board is the
run recorded in this repository. Another product on the same capability
uses the same kernels; it is not a second report. On Linux amd64 that is
NVIDIA Hopper and NVIDIA Blackwell. On Linux arm64 it is NVIDIA Jetson at
SM110, which is Jetson Thor.

| Platform | Host | Capability | Supported GPUs | Measured board |
|---|---|---|---|---|
| NVIDIA Hopper | Linux amd64 (x86_64) | SM90 | H100, H200 | H200 |
| NVIDIA Blackwell | Linux amd64 (x86_64) | SM100 | B200 | B200 |
| | | SM103 | B300 | B300 SXM6, Flash Next BF16 on two GPUs (package 0.2.0) |
| | | SM120 | RTX PRO 6000, GeForce RTX 5090 | RTX PRO 6000 Blackwell Server Edition, GeForce RTX 5090 |
| NVIDIA Jetson | Linux arm64 (aarch64) | SM110 | Jetson Thor | Jetson Thor |

- **H100 and H200 (SM90).** Package 0.5.1 ran the 27B tree and chain
  routes on one H200 for BF16, FP8 and NVFP4 (through Marlin W4A16). An
  H100 takes the same SM90 launch defaults. The launcher selects Humming
  for dense NVFP4 speculative serving only on H200, when
  `humming-kernels==0.1.20` is installed; an H100 keeps Marlin unless
  `AX_NVFP4_HUMMING=1` opts in. The exact-output
  verification needs SM100 or SM12x and is refused on Hopper. No H100 run is recorded.
- **B200 and B300 (SM100 and SM103).** The launcher selects its defaults
  by the major compute capability, so a B300 takes every SM100 row in the
  table below, the same launch as a B200. The 27B rows were measured on
  B200 only. The recorded B300 run is Qwen3.8-Flash-Next BF16 with MTP on
  two GPUs from package 0.2.0.

[H200 retest](#h200) · [Earlier H200 baselines](results/track_a_stage0_h200/REPORT.md) · [B300 Flash Next BF16](results/b300-flash-next-bf16/REPORT.md)

The package is not limited to Blackwell: BF16, FP8 and NVFP4 checkpoints
all serve on Hopper. These parts need a Blackwell-class GPU and are selected
by compute capability:

| Part | Capability | On other GPUs |
|---|---|---|
| Native FP4 GEMMs for NVFP4 checkpoints | SM100, SM110, SM120 | on SM90 the same checkpoint runs with 4-bit weights and 16-bit activations through Marlin or Humming |
| Exact-output NVFP4 and GDN verification (`AX_NVFP4_VERIFY_PARITY`) | SM100, SM12x | refused at startup |
| Gated-DeltaNet prefill launch defaults (`AX_GDN_PREFILL_*`) | SM100 | off |
| Gated-DeltaNet verify launch defaults (`AX_GDN_VERIFY_*`) | SM100, and SM110 and SM120 with GDN replay | off |
| GDN replay for the tree server's chain rounds as a launch default | SM100, SM110, SM120 | the tree keeps state snapshots; `AX_GDN_CHAIN_REPLAY=1` opts in |
| Batched trees for two to eight grouped requests as a launch default (`AX_BTREE`) | SM110, SM120 | chain rounds; `AX_BTREE=K` opts in |
| Triton attention for the Qwen3.8-27B NVFP4 tree server as a launch default | SM110 | FlashInfer attention; `--attention-backend triton` opts in |
| 16-node batched trees from five grouped requests for the Qwen3.8-27B NVFP4 tree server as a launch default outside deterministic inference (`AX_BTREE_NODES_BY_BATCH=2:32,5:16`, since 0.7.0) | SM110 | 32 nodes at every batch size; `AX_BTREE_NODES_BY_BATCH` opts in where `AX_BTREE` is on |

The regular AX routes target SGLang 1.0.1. The opt-in Qwen4 MTP3 profile
uses a pinned Qwen4 build instead. Use `ax-engine-sglang doctor` with your
launch arguments to see which settings apply to your model and GPU.
[Platform records](docs/README.md#platforms)

## GPU memory

Measured GPU memory on SGLang 0.5.23 for Qwen3.8-27B with the DFlash2
drafter, eight request slots and 16,384 KV-cache tokens, after startup.

| Route | NVFP4 | BF16 |
|---|---:|---:|
| Weights: target + DFlash2 drafter | 20.1 + 3.7 GB | 51.1 + 3.7 GB |
| Stock autoregressive, no drafter | 22.3 GB | 53.7 GB |
| Stock DFlash2 chain | 37.1 GB | 68.4 GB |
| AX tree 32 | 38.8 GB | 70.2 GB |
| AX GDN replay 8 | 27.0 GB | not measured |

RTX PRO 6000 (96 GB), eager prefill. Prefill CUDA graphs for chunks up to
8,192 tokens add about 4 GB: AX GDN replay 8 used 30.7 GB on a B200.

- **Request slots.** Stock DFlash2 and the tree keep speculative
  Gated-DeltaNet state snapshots: 10.1 GB at eight slots, 3.4 GB at two.
  AX GDN replay allocates none (about 0.06 GB of replay buffers), so a slot
  costs about 0.15 GB of state against about 1.3 GB.
- **Tree server on SM100 and SM120.** Its chain rounds use GDN replay by
  default, so it keeps no snapshots either. Peak while serving with prefill
  graphs for 512-token chunks on an RTX PRO 6000: 31.2 GB, against 41.1 GB
  with snapshots, 38.6 GB for stock DFlash2 and 28.6 GB for AX GDN replay 8
  (32.7 GB with the batched trees SM120 now runs). On a B200 with
  8,192-token chunks: 35.4 GB against 45.5 GB. An H200 keeps the snapshots
  (45.1 GB; 35.0 GB with `AX_GDN_CHAIN_REPLAY=1`).
- **32 GB cards (RTX 5090).** NVFP4 only. Stock DFlash2 with two slots and
  4,096 KV tokens used 28.8 of 30.7 GB, and eight slots ran out of memory.
  AX GDN replay served eight slots on the same card. Those runs used SGLang
  0.5.x. On SGLang 1.0.x `--ax-auto` needs the flags below. They served four
  slots with Tendem and two with DFlash2, with short prompts and replies.
- **BF16** needs an 80 GB card or larger, such as an H100; it was
  measured on the 96 GB RTX PRO 6000 and the H200.
- **Jetson Thor** shares memory with the host:
  [Thor settings](ax-engine-sglang/README.md#jetson-thor). The first start
  compiles kernels beside the loaded model. `--ax-auto` limits that to four
  compiler processes. For another launch command, set `MAX_JOBS=4`.

On a 32 GB card, start four slots with the Tendem drafter:

```bash
ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 --ax-auto tendem \
  --max-running-requests 4 --mem-fraction-static 0.94 \
  --chunked-prefill-size 512 --max-total-tokens 16384 --disable-radix-cache
```

For DFlash2 use two slots, `--mem-fraction-static 0.90` and
`--max-total-tokens 8192`. `--max-total-tokens` is shared by all running
requests. [Launch checks on five GPUs](results/wheel_smoke_1.0.1/REPORT.md)

Host RAM was not measured.
[Replay memory on the RTX 5090](results/rtx_5090_gdn_chain_replay/REPORT.md) · [RTX PRO 6000 retest](results/rtx_pro_6000_retest/REPORT.md) · [Tree server with replay](results/rtx_pro_6000_tree_replay/REPORT.md#memory) · [B200 tree server](results/b200_tree_replay/REPORT.md)

## Measured throughput

Each ring marks a reported benchmark value. Green rows identify AX Engine routes. Select any chart to open the full-size SVG.

Serving results are ordered by GPU: B200, H200, RTX PRO 6000, GeForce RTX 5090, then Jetson Thor. Within each GPU the order is Qwen4-35B-A3B, then Qwen3.8-27B, then Qwen3.8-Flash-Next where it was measured.

Compare numbers inside one study. The SGLang 1.0.1 subsections are the current measurements: stock SGLang 1.0.1 and AX Engine 1.1.0 ran from the same environment on the same GPU, one server at a time, with the same prompts in the same order. Stock uses SGLang's own defaults and AX uses `--ax-auto`; grouped cells cover 200 prompts of 256 tokens in four orders. [Method](results/sglang_1_0_1_port/REPORT.md#stock-sglang-101-against-ax-110) In the SGLang 0.5.23 subsections, cells are code / math / chat output tokens per second from 128 greedy output tokens. Those rates do not substitute for the SGLang 1.0.1 measurements. Flash Next rows are the matched serving retest. The 27B rows are the later same-pod reruns with the launch defaults used at the time: Humming on H200 with the tested package, FlashInfer GDN prefill and the verify kernels on SM100, GDN replay for the tree server's chain rounds on SM100 and SM120, and batched trees on SM120. Studies with 256, 512, or 1,024 tokens, a different slot count, or a pooled prompt mix do not substitute for these rates. The four-B200 table is one prompt text at concurrency 32 and 64, one server per GPU, and its tok/s do not substitute for the code / math / chat cells. BF16 and FP8 results, the earlier matched corpus, the TensorRT-LLM comparison, and the kernel ablations are in [Serving performance](docs/performance.md).

### B200

#### Qwen4-35B-A3B

##### v0.8.3 on B200 and H200

This DFlash2 comparison reports median end-to-end output tok/s at
**1 / 4 clients** on 24 prompts with 128 greedy output tokens per request.

| Runtime and decoding route | B200 | H200 |
|---|---:|---:|
| Stock SGLang · DFlash2 w4 | 357.0 / 882.6 | 350.6 / 849.8 |
| Stock vLLM · DFlash2 | No result | No result |
| AX Engine 0.8.3 · DFlash2 w4 | 360.0 / 871.4 | 365.9 / 862.9 |

[![Qwen4-35B-A3B NVFP4 DFlash2 throughput on B200 and H200. Stock SGLang and AX use the same width-four draft. vLLM shows no result on either GPU.](docs/figures/b200-h200-qwen4-v083-cross-engine.svg)](docs/figures/b200-h200-qwen4-v083-cross-engine.svg)

Stock SGLang and AX used the same DFlash2 drafter and resolved server
settings on each GPU. The tested vLLM build does not support the external
DFlash2 drafter for this Qwen4 model.
[Latency, token checks and compatibility details](results/qwen4_b200_h200_v083/REPORT.md)

##### Native MTP3 on B200

All three routes used the same Qwen4-35B-A3B NVFP4 checkpoint and its
native three-step MTP head. AX runs SGLang's native worker in this opt-in
profile. DFlash2 is reported separately above.

| Native MTP3 route | C1 tok/s | C4 tok/s | C1 p95 TTFT (ms) | C4 p95 TTFT (ms) |
|---|---:|---:|---:|---:|
| Stock SGLang MTP3 | 454.76 | 1,110.43 | 61.9 | 109.1 |
| AX native MTP3 profile (dev) | 461.22 | 1,118.33 | 55.3 | 105.2 |
| Stock vLLM MTP3 | 567.53 | 1,248.06 | 39.0 | 92.6 |

[![Native MTP3 throughput for Qwen4-35B-A3B NVFP4 at one and four clients on B200.](docs/figures/b200-qwen4-mtp3-throughput.svg)](docs/figures/b200-qwen4-mtp3-throughput.svg)

[![Native MTP3 p95 time to first token at one and four clients on B200.](docs/figures/b200-qwen4-mtp3-ttft.svg)](docs/figures/b200-qwen4-mtp3-ttft.svg)

vLLM led in both throughput and p95 first-token latency at C1 and C4.
No result is available for a matched H200 MTP3 run.
[Settings, per-pass data and reproduction](results/qwen4_b200_mtp3/REPORT.md)

##### Historical MTP3 reference on B200 and H200

Earlier MTP3 reference at **1 / 4 clients**, in median end-to-end output
tok/s. This study only measured vLLM MTP3. The newer matched B200
comparison is above.

| Runtime and decoding route | B200 | H200 |
|---|---:|---:|
| Stock SGLang · MTP3 | No result | No result |
| Stock vLLM · MTP3 | 550.1 / 1,219.0 | 334.8 / 741.2 |
| AX Engine · MTP3 | No result | No result |

#### Qwen3.8-27B

##### SGLang 1.0.1

| Route on SGLang 1.0.1 | Drafter | 1 client (tok/s) | 8 clients (tok/s) | Request p50 / p95, grouped |
|---|---|---:|---:|---:|
| Stock SGLang, no speculation | none | 192.8 | 1,342.1 | 1.52 / 1.53 s |
| Stock SGLang, draft block 8 | DFlash2 | 454.3 | 1,971.2 | 0.97 / 1.58 s |
| Stock SGLang, draft block 16 | DFlash2 | 423.2 | 1,773.5 | 1.07 / 1.87 s |
| **AX Engine 1.1.0** | DFlash2 | **530.3** | **2,091.2** | 0.88 / 1.54 s |
| Stock SGLang, draft block 8 | Tendem BF16 | 475.9 | 2,076.8 | 0.95 / 1.50 s |
| **AX Engine 1.1.0** | Tendem NVFP4 | **571.8** | **2,260.8** | 0.82 / 1.39 s |

AX Engine against the faster stock route with the same drafter family, with 95% intervals:

- DFlash2: +16.7% [+13.1%, +20.5%] at 1 client and +6.0% [+2.8%, +9.3%] at 8 clients
- Tendem: +20.2% [+17.3%, +23.1%] at 1 client and +8.6% [+5.9%, +11.3%] at 8 clients

[![B200 throughput of stock SGLang v1.0.1 and AX Engine v1.1.0 with the DFlash2 and Tendem drafters.](docs/figures/b200-sglang-1-0-1-throughput.svg)](docs/figures/b200-sglang-1-0-1-throughput.svg)

Stock SGLang 1.0.1 cannot load the NVFP4 Tendem drafter, so its Tendem row uses the BF16 one. AX also
sets `--min-free-slots-delay 1`. Stock with that flag was not measured here. It could
explain most of the DFlash2 gain at eight clients.
[Method and all runs](results/sglang_1_0_1_port/REPORT.md#stock-sglang-101-against-ax-110)

##### Tendem DFlash2 on Qwen3.8-27B NVFP4

One B200 served the same 24 code, math, and chat prompts with a common
NVFP4 target and 128 greedy output tokens per request. Precision in the table
refers to the drafter.

[![B200 Tendem DFlash2 throughput at one and four clients.](docs/figures/b200-tendem-throughput.svg)](docs/figures/b200-tendem-throughput.svg)

| Engine | Drafter | 1 client (tok/s) | 4 clients (tok/s) |
|---|---|---:|---:|
| Stock SGLang | BF16 | 403.00 | 1081.74 |
| Stock TensorRT-LLM | BF16 | 324.53 | 649.66 |
| Stock vLLM | BF16 | 443.10 | 1204.44 |
| AX Engine | BF16 | 605.74 | 1493.64 |
| AX Engine | NVFP4 | 617.45 | 1551.86 |

Runs that failed before timing include Stock SGLang (NVFP4), Stock TensorRT-LLM (NVFP4), Stock vLLM (NVFP4).

[Per-pass timings, launch settings and compatibility](results/b200_h200_rtx5090_tendem/REPORT.md#b200-results)

##### Qwen3.8-27B NVFP4

The 128-token retest on one B200, with stock vLLM on the same pod. The
tree server now takes the SM100 launch defaults the replay route had: GDN
prefill in the prefill graph, replay chain rounds, and the ring verify
kernels. It led stock vLLM on every workload from one to eight clients, and
serves two to eight clients within 3% of AX GDN replay, which it trailed by
15-26% before.

[![B200 Qwen3.8-27B NVFP4 on one pod: stock SGLang DFlash2, stock vLLM DFlash2, AX tree 32 and AX GDN replay at one and eight clients.](docs/figures/b200-27b-nvfp4-prefill-graph.svg)](docs/figures/b200-27b-nvfp4-prefill-graph.svg)

| Clients | Stock SGLang DFlash2 | Stock vLLM DFlash2 | AX tree 32 | AX GDN replay |
|---:|---:|---:|---:|---:|
| 1 | 707.6 / 594.6 / 377.9 | 748.2 / 624.6 / 412.3 | **1,087.7 / 870.3 / 501.6** | 858.7 / 761.3 / 470.7 |
| 2 | 958.8 / 922.4 / 580.7 | 994.8 / 926.1 / 596.9 | **1,312.2 / 1,327.2** / 754.1 | 1,254.0 / 1,273.3 / **757.8** |
| 4 | 1,548.2 / 1,478.3 / 927.5 | 1,331.2 / 1,396.5 / 926.0 | **2,162.6 / 2,259.4** / 1,310.0 | 2,075.7 / 2,224.2 / **1,348.2** |
| 8 | 2,564.3 / 2,168.9 / 1,357.6 | 2,080.3 / 2,190.7 / 1,449.6 | **3,295.9 / 3,494.4** / 2,088.3 | 3,087.0 / 3,434.8 / **2,128.8** |

Mean request time against stock vLLM on the same pod (code / math / chat,
positive is faster):

| Clients | Stock SGLang DFlash2 | AX tree 32 | AX GDN replay |
|---:|---:|---:|---:|
| 1 | −5.4% / −4.8% / −8.3% | +45.6% / +39.5% / +21.7% | +14.8% / +22.0% / +14.2% |
| 2 | −1.5% / −1.6% / −3.9% | +36.4% / +41.7% / +26.9% | +33.4% / +37.9% / +27.2% |
| 4 | +12.5% / +6.2% / +2.2% | +61.2% / +60.4% / +45.9% | +61.1% / +59.6% / +49.1% |
| 8 | +17.1% / +3.2% / −4.7% | +54.4% / +59.7% / +46.8% | +54.8% / +62.9% / +51.3% |

Four vLLM servers, four tree servers and five replay servers, first sweep of
each dropped. vLLM ran slower on this pod than on the pod of the next table
(its first token took 51 ms at one client against 30 ms there, with the same
build and launch), while AX replay measured the same on both. Against that
pod's vLLM request times the tree server is +30.8% / +26.0% / +12.0% at one
client and +14.3% / +23.5% / +18.4% at eight. One-client greedy outputs of
the tree server are unchanged by the new defaults (24 of 24 prompts), its
first token at one client fell from 57 to 25 ms, and it uses 35.4 GB against
45.5 GB.

An earlier pod measured AX GDN replay against five stock vLLM servers. It
led vLLM on every workload at eight clients, where a request took 11% / 17%
/ 17% less time, and on math and chat at one (code was level).

[![B200 Qwen3.8-27B NVFP4: stock vLLM DFlash2 and AX GDN replay with the previous and the new launch defaults, at one and eight clients.](docs/figures/b200-27b-nvfp4-gdn-prefill-graph.svg)](docs/figures/b200-27b-nvfp4-gdn-prefill-graph.svg)

| Clients | Stock vLLM DFlash2 (n = 5) | AX GDN replay, previous defaults (n = 3) | AX GDN replay, new defaults (n = 6) |
|---:|---:|---:|---:|
| 1 | 832.5 / 691.2 / 448.1 | 813.8 / 722.8 / 451.2 | **835.3 / 740.7 / 457.6** |
| 8 | 2,644.6 / 2,764.4 / 1,783.5 | **3,088.7** / 3,192.8 / 1,961.9 | 2,899.5 / **3,304.1 / 2,170.8** |

Against stock vLLM on the same pod (code / math / chat):

| Clients | AX GDN replay, previous defaults | AX GDN replay, new defaults |
|---:|---:|---:|
| 1 | −2.2% / +4.6% / +0.7% | +0.3% / +7.2% / +2.1% |
| 8 | +16.8% / +15.5% / +10.0% | +9.6% / +19.5% / +21.7% |

Two changes since the previous defaults. FlashInfer's Gated-DeltaNet prefill
kernel now runs between the captured segments of the prefill graph over the
batch's own sequences: captured over eight table slots it took 121 µs for a
one-sequence batch against 35 µs. And the DFlash verify conv stores each
window column once (`AX_GDN_VERIFY_CONV`): 5.0 µs per launch against 9.4 µs
at eight requests, bitwise equal. One-client greedy outputs are unchanged, and
the eight-client first-token p50 fell from 42 to 35 ms (vLLM 80 ms).

Eight-client code reads lower with the new defaults although its requests
got faster (0.265 s against 0.283 s on average). A sweep is 24 requests in
about one second, and the last code request has two greedy continuations: one
needs twice the verify rounds and finishes alone. Four of the six new-default
servers took the long one and none of the three previous-default servers;
vLLM shows the same two levels (about 2,400 and 2,900 tok/s).

[B200 tree server report](results/b200_tree_replay/REPORT.md) ·
[GDN prefill between graph segments](results/b200_gdn_prefill_break/REPORT.md) ·
[GDN prefill graph report](results/b200_gdn_prefill_graph/REPORT.md) ·
[GDN verify report](results/b200_gdn_verify/REPORT.md) ·
[Cross-engine rerun](results/cross_engine_2026-11-28/REPORT.md#b200) ·
[GDN prefill report](results/b200_gdn_prefill/REPORT.md) ·
[All B200 tables](docs/performance.md#b200--qwen38-27b)

#### Qwen3.8-Flash-Next NVFP4

The 128-token retest on one B200. AX MTP7 led code at both concurrencies.
Chat stayed with a three-step MTP window.

[![B200 Qwen3.8-Flash-Next NVFP4 serving retest at one and eight clients, with stock AR, stock MTP3, AX MTP3, and AX MTP7.](docs/figures/b200-flash-next-nvfp4-serving-retest.svg)](docs/figures/b200-flash-next-nvfp4-serving-retest.svg)

| Clients | Stock MTP3 | AX MTP7 | Chat leader |
|---:|---:|---:|---|
| 1 | 304.9 / 273.3 / 223.4 | 389.7 / 297.1 / 208.9 | stock MTP3, 223.4 |
| 8 | 720.7 / 947.0 / 684.5 | 1,126.9 / 978.8 / 607.5 | AX MTP3, 715.4 |

[B200 Flash Next tables](docs/performance.md#b200-flash-next-serving-retest)

#### Four B200s

One instance with four B200s, one server on each GPU, on 2026-11-29.
Each batch sent the same 64 prompts and took exactly 128 greedy tokens.
Throughput is 8,192 output tokens divided by batch wall time. The
principal comparison is Flash Next NVFP4 with MTP3 and the QSA ring:
three warmed stock and AX batches, and two warmed vLLM batches.

[![Four B200s, one server each: Qwen3.8-Flash-Next NVFP4 MTP3 at 32 and 64 clients for stock SGLang, stock vLLM, and AX.](docs/figures/b200x4-flash-next-nvfp4-throughput.svg)](docs/figures/b200x4-flash-next-nvfp4-throughput.svg)

| Clients | Stock SGLang MTP3 | AX MTP3 | Stock vLLM MTP3 | AX vs stock | AX vs vLLM |
|---:|---:|---:|---:|---:|---:|
| 32 | 2,474.3 | **2,682.6** | 1,971.9 | +8.4% | +36.0% |
| 64 | 4,381.4 | **4,527.9** | 3,292.3 | +3.3% | +37.5% |

A later four-run check on the same prompts put AX 3.9% behind stock at
32 clients and 0.1% ahead at 64. The lead above is one warmed comparison,
not a result that held on every batch.

An earlier 27B NVFP4 pass on the same instance, at 32 clients, reached
4,051.8 tok/s against 2,971.2 for stock SGLang and 3,691.1 for vLLM.
At 64 clients the mean of three warmed AX runs was 5,055.5 against
4,204.2 for stock. vLLM's fastest single run there was 4,880.8, so that
cell is not the same kind of average.
[Report, run lists, and rejected MTP and backend trials](results/b200_nvfp4_high_concurrency/REPORT.md)

### H200

#### Qwen4-35B-A3B

##### v0.8.3

This DFlash2 comparison reports median end-to-end output tok/s at **1 / 4
clients** on the same 24 prompts and 128 greedy output tokens. See the
[B200 and H200 DFlash2 table](#v083-on-b200-and-h200) and the separate
[MTP3 table](#mtp3-on-b200-and-h200).

| Runtime and decoding route | H200 |
|---|---:|
| Stock SGLang · DFlash2 w4 | 350.6 / 849.8 |
| Stock vLLM · DFlash2 | No result |
| AX Engine 0.8.3 · DFlash2 w4 | 365.9 / 862.9 |

[![Qwen4-35B-A3B NVFP4 DFlash2 throughput on B200 and H200. vLLM shows no result on either GPU.](docs/figures/b200-h200-qwen4-v083-cross-engine.svg)](docs/figures/b200-h200-qwen4-v083-cross-engine.svg)

At C4, AX's throughput passes overlapped stock SGLang, and AX's
first-token p95 was higher. The tested vLLM build does not support the
external DFlash2 drafter for this Qwen4 model.
[Latency, token checks and compatibility details](results/qwen4_b200_h200_v083/REPORT.md)

#### Qwen3.8-27B

##### SGLang 1.0.1

| Route on SGLang 1.0.1 | Drafter | 1 client (tok/s) | 8 clients (tok/s) | Request p50 / p95, grouped |
|---|---|---:|---:|---:|
| Stock SGLang, no speculation | none | 109.7 | 782.1 | 2.62 / 2.63 s |
| Stock SGLang, draft block 8 | DFlash2 | 308.2 | 1,252.0 | 1.53 / 2.45 s |
| Stock SGLang, draft block 16 | DFlash2 | 300.6 | 925.6 | 2.03 / 3.51 s |
| Stock SGLang, draft block 8, `--min-free-slots-delay 1` | DFlash2 | — | 1,359.5 | 1.33 / 2.33 s |
| **AX Engine 1.1.0** | DFlash2 | **328.7** | **1,435.8** | 1.26 / 2.26 s |
| Stock SGLang, draft block 8 | Tendem BF16 | 313.5 | 1,292.3 | 1.46 / 2.39 s |
| **AX Engine 1.1.0** | Tendem NVFP4 | **347.3** | **1,508.5** | 1.21 / 2.09 s |

AX Engine against the faster stock route with the same drafter family, with 95% intervals:

- DFlash2: +6.6% [+3.9%, +9.4%] at 1 client and +14.2% [+11.7%, +16.8%] at 8 clients
- DFlash2, stock also with `--min-free-slots-delay 1`: +5.4% [+3.4%, +7.4%] at 8 clients
- Tendem: +10.8% [+8.4%, +13.0%] at 1 client and +17.0% [+14.9%, +19.1%] at 8 clients

[![H200 throughput of stock SGLang v1.0.1 and AX Engine v1.1.0 with the DFlash2 and Tendem drafters.](docs/figures/h200-sglang-1-0-1-throughput.svg)](docs/figures/h200-sglang-1-0-1-throughput.svg)

Stock SGLang 1.0.1 cannot load the NVFP4 Tendem drafter, so its Tendem row uses the BF16 one. More than
half of the DFlash2 gain at eight clients comes from `--min-free-slots-delay 1`, which
`--ax-auto` sets and stock users can set themselves. AX ran the NVFP4 layers with
`humming-kernels` installed.
[Method and all runs](results/sglang_1_0_1_port/REPORT.md#stock-sglang-101-against-ax-110)

##### Tendem DFlash2 on Qwen3.8-27B NVFP4

One H200 served the same 24 code, math, and chat prompts with a common
NVFP4 target and 128 greedy output tokens per request. Precision in the table
refers to the drafter.

[![H200 Tendem DFlash2 throughput at one and four clients.](docs/figures/h200-tendem-throughput.svg)](docs/figures/h200-tendem-throughput.svg)

| Engine | Drafter | 1 client (tok/s) | 4 clients (tok/s) |
|---|---|---:|---:|
| Stock SGLang | BF16 | 282.13 | 655.37 |
| Stock vLLM | BF16 | 288.06 | 672.14 |
| AX Engine | BF16 | 341.55 | 797.04 |
| AX Engine | NVFP4 | 349.47 | 816.35 |

Runs that failed before timing include Stock SGLang (NVFP4), Stock TensorRT-LLM (BF16 and NVFP4), Stock vLLM (NVFP4).

[Per-pass timings, launch settings and compatibility](results/b200_h200_rtx5090_tendem/REPORT.md#h200-results)

###### Four-client tuning and FA3 repair

On a second H200 with the same workload, AX used 16-node batched trees for
grouped requests and kept 32 nodes for a single request. Four-client
throughput rose **6.2% with the BF16 drafter** and **9.1% with the NVFP4
drafter**. The follow-up build also served both drafters with the repaired
FA3 path.

[![H200 Tendem DFlash2 follow-up at one and four clients. Grouped chains and tuned AX batched trees are shown for BF16 and NVFP4 drafters.](docs/figures/h200-tendem-batched-trees.svg)](docs/figures/h200-tendem-batched-trees.svg)

| AX verification with Triton | Drafter | 1 client (tok/s) | 4 clients (tok/s) |
|---|---|---:|---:|
| Grouped chains | BF16 | 343.82 | 809.48 |
| Grouped chains | NVFP4 | 351.00 | 800.71 |
| 16-node batched trees | BF16 | 339.79 | **860.02** |
| 16-node batched trees | NVFP4 | 350.51 | **873.92** |

[Same-pod timings, FA3 validation and launch settings](results/b200_h200_rtx5090_tendem/REPORT.md#h200-follow-up)

##### Qwen3.8-27B NVFP4

The 128-token retest on one H200 (SM90, 141 GB), with stock vLLM on the
same pod. Hopper has no FP4 tensor cores: SGLang runs NVFP4 through Marlin
W4A16 and vLLM through humming-kernels. With `humming-kernels` installed
the launcher now runs the AX routes on Humming too, and admits one DFlash
prefill at a time. Both AX routes led every workload at eight clients, and
the tree led at one.

[![H200 Qwen3.8-27B NVFP4 on one pod: stock SGLang DFlash2, stock vLLM DFlash2, AX tree 32 and AX GDN replay at one and eight clients.](docs/figures/h200-27b-nvfp4-throughput.svg)](docs/figures/h200-27b-nvfp4-throughput.svg)

| Clients | Stock SGLang DFlash2 (Marlin) | Stock vLLM DFlash2 | AX tree 32 | AX GDN replay |
|---:|---:|---:|---:|---:|
| 1 | 485.4 / 407.4 / 259.9 | 486.3 / 431.5 / 282.8 | **587.0 / 483.6 / 294.2** | 463.2 / 396.0 / 252.0 |
| 8 | 1,514.0 / 1,387.4 / 876.1 | 1,570.1 / 1,574.0 / 1,063.5 | **1,714.0 / 1,720.7** / 1,074.9 | 1,658.4 / 1,687.0 / **1,075.7** |

Against stock vLLM on the same pod (code / math / chat):

| Clients | Stock SGLang DFlash2 | AX tree 32 | AX GDN replay |
|---:|---:|---:|---:|
| 1 | −0.2% / −5.6% / −8.1% | +20.7% / +12.1% / +4.0% | −4.8% / −8.2% / −10.9% |
| 8 | −3.6% / −11.9% / −17.6% | +9.2% / +9.3% / +1.1% | +5.6% / +7.2% / +1.1% |

Change from the previous run:

| Clients | AX tree 32 | AX GDN replay |
|---:|---:|---:|
| 1 | −0.7% / +0.2% / −1.5% | +1.7% / +3.7% / +3.7% |
| 8 | +12.4% / +21.3% / +17.3% | +7.9% / +19.1% / +18.1% |

Previous run: the same pod and harness with Marlin and SGLang's admission rule.

With
Marlin both AX routes trailed vLLM by 10–14% on math and chat at eight
clients. AX cells pool five servers, vLLM the faster two of three (the
third ran 12–27% slower at eight clients; with it the tree leads by
+22.9 / +17.3 / +3.8%).

A later pod added two and four clients (three servers each, output tok/s
and mean request time against vLLM, positive is faster):

| Clients | Stock vLLM DFlash2 | AX tree 32 | Request time against vLLM |
|---:|---:|---:|---:|
| 1 | 465.1 / 424.4 / 284.1 | **569.9 / 469.7 / 296.5** | +22.5% / +10.7% / +4.4% |
| 2 | 629.4 / 699.7 / **439.6** | **739.8 / 718.3** / 429.1 | +19.5% / +2.6% / −2.5% |
| 4 | 860.9 / 1,007.9 / **660.0** | **1,098.5 / 1,064.1** / 651.2 | +29.0% / +5.6% / −0.2% |
| 8 | 1,248.6 / 1,361.4 / 999.1 | **1,695.5 / 1,683.5 / 1,020.3** | +34.1% / +25.6% / +2.1% |

The tree trails vLLM on chat at two clients and is level at four. Replay
chain rounds and batched trees were measured there and stay off by default
on Hopper. By mean request time against the default, replay is +6.6 / +1.6
/ +7.3% at eight clients and −6.2 / −5.2 / −3.3% at two, with 10 GB less
memory; batched trees are +11.2 / +5.7 / −0.9% at two clients and −5.9 /
−8.5 / −14.9% at eight.

[H200 replay and batched trees](results/h200_tree_replay/REPORT.md) ·
[H200 Humming report](results/h200_humming/REPORT.md) ·
[H200 tree sweep](results/h200_tree_sweep/REPORT.md)

#### Qwen3.8-Flash-Next NVFP4

Only stock vLLM served it on one H200, through its FP4 Marlin fallback
with MTP3. SGLang 0.5.23 ran out of memory while repacking the 512
experts for Marlin (138 GB allocated, PLE table already on the host), so
the SGLang and AX lanes did not run.

| Clients | Stock vLLM MTP3 | Tokens per verify |
|---:|---:|---:|
| 1 | 259.9 / 247.1 / 246.1 | 3.84 / 3.42 / 2.68 |
| 8 | 846.4 / 727.1 / 710.0 | 3.83 / 3.42 / 2.61 |

The second sweep ran slower than the first by up to 30%; the cells pool
both.
[H200 Flash Next](results/cross_engine_2026-11-25/REPORT.md#h200-qwen38-flash-next-nvfp4)

### RTX PRO 6000

#### Qwen4-35B-A3B with DFlash2

##### Qwen4-35B-A3B NVFP4 with DFlash2

The RTX PRO 6000 results come from different launches of the same target.
Width four, immediate admission and breakable prefill graphs raised
throughput over the initial width-eight configuration. Matched stock
SGLang also benefits from those settings, and the lead changed after a
restart in the later default-to-default comparison.

| RTX PRO 6000, 8 concurrent clients | AX output tok/s | Stock SGLang DFlash2 | Stock vLLM MTP3 |
|---|---:|---:|---:|
| Initial width 8, eager prefill | 673.6 | 698.0 | 916.8 |
| Earlier tuned width 4, breakable prefill | 1,001.4 / 999.5 | 981.5 (one launch) | 959.1 / 930.6 |
| Matched width 4, AX defaults (`20e8c60`) | 936.0 / 834.4 | 906.5 / 892.3 | — |

Pairs show first launch / recheck. The tuned AX run beat vLLM MTP3 in
both launches. Its first comparison with tuned stock SGLang had
overlapping pass ranges. The later matched SGLang comparison put AX
**3.3% ahead on the first launch and 6.5% behind after restart**. TensorRT-LLM
1.4.0rc5 failed to load the model. [Historical charts, exact settings, and the separate short-QSA experiment](docs/performance.md#rtx-pro-6000--qwen4-35b-a3b-nvfp4) · [Paired cross-engine chart](#qwen4-35b-a3b-nvfp4-across-engines)

In a separate four-slot test, reducing free VRAM on the same PRO 6000
from roughly 95 to 31 GiB did not change any of the non-atomic HC
outputs at a given load. Changing from one to four clients still
changed 21 of 24 sequences at either memory level.
[Memory and repeatability controls](results/qwen4_pro6000_hc_vram/REPORT.md)

##### Qwen4-35B-A3B NVFP4 across engines

These are earlier measurements with different AX revisions and configurations.
See the [current RTX 5090 retest](#qwen4-dflash2-current-main-retest) for the
matched comparison with stock SGLang.

With four concurrent clients on the RTX 5090 and eight on the RTX PRO 6000,
AX DFlash2 led matched stock SGLang on the first launch of each GPU. Stock
SGLang led after both restarts. Earlier AX configurations outperformed stock
vLLM MTP3 in both launches on each GPU. Each cell shows AX's change in
end-to-end output tok/s relative to the named stock engine, first launch / restart.

| AX configuration and stock baseline | RTX 5090 · 4 clients | RTX PRO 6000 · 8 clients |
|---|---:|---:|
| AX defaults (`20e8c60`) vs. stock SGLang DFlash2 | +7.1% / −2.3% | +3.3% / −6.5% |
| Earlier tuned AX DFlash2 vs. stock vLLM MTP3 | +13.7% / +9.4% | +4.4% / +7.4% |
| TensorRT-LLM 1.4.0rc5 | Model load failed | Model load failed |

[![Output tokens per second by GPU and launch, with the stock baseline first and ax-engine-sglang last in each pair. Stock SGLang leads after restart on both GPUs.](docs/figures/qwen4-nvfp4-cross-engine.svg)](docs/figures/qwen4-nvfp4-cross-engine.svg)

Each pass used 24 short prompts and generated 128 tokens per request. Exact greedy
output parity remains unverified. [Throughput by launch, runtime revisions and compatibility results](docs/performance.md#earlier-rtx-5090-and-rtx-pro-6000-comparison)

#### Qwen3.8-27B

##### SGLang 1.0.1

| Route on SGLang 1.0.1 | Drafter | 1 client (tok/s) | 8 clients (tok/s) | Request p50 / p95, grouped |
|---|---|---:|---:|---:|
| Stock SGLang, no speculation | none | 69.4 | 488.1 | 4.19 / 4.23 s |
| Stock SGLang, draft block 8 | DFlash2 | 186.0 | 999.8 | 1.95 / 3.12 s |
| Stock SGLang, draft block 16 | DFlash2 | 191.8 | 999.5 | 1.87 / 3.23 s |
| Stock SGLang, draft block 8, `--min-free-slots-delay 1` | DFlash2 | — | 1,053.1 | 1.79 / 3.02 s |
| **AX Engine 1.1.0** | DFlash2 | **242.4** | **1,257.0** | 1.51 / 2.60 s |
| Stock SGLang, draft block 8 | Tendem BF16 | 192.0 | 1,031.3 | 1.83 / 2.98 s |
| **AX Engine 1.1.0** | Tendem NVFP4 | **271.8** | **1,371.2** | 1.36 / 2.36 s |

AX Engine against the faster stock route with the same drafter family, with 95% intervals:

- DFlash2: +26.4% [+22.1%, +30.3%] at 1 client and +25.8% [+22.1%, +29.8%] at 8 clients
- DFlash2, stock also with `--min-free-slots-delay 1`: +19.5% [+16.0%, +23.2%] at 8 clients
- Tendem: +41.6% [+38.0%, +45.0%] at 1 client and +33.3% [+29.7%, +36.8%] at 8 clients

[![RTX PRO 6000 throughput of stock SGLang v1.0.1 and AX Engine v1.1.0 with the DFlash2 and Tendem drafters.](docs/figures/rtx-pro-6000-sglang-1-0-1-throughput.svg)](docs/figures/rtx-pro-6000-sglang-1-0-1-throughput.svg)

Stock SGLang 1.0.1 cannot load the NVFP4 Tendem drafter, so its Tendem row uses the BF16 one.
[Method and all runs](results/sglang_1_0_1_port/REPORT.md#stock-sglang-101-against-ax-110)

##### Tendem DFlash2 on Qwen3.8-27B NVFP4

The Tendem study ran on one RTX PRO 6000 Blackwell Workstation Edition with a
shared NVFP4 target. Each server processed the same 24 prompts with 128 greedy
output tokens per request. Output tokens per second are pooled across two
launches per row. BF16 and NVFP4 denote the drafter precision.

[![RTX PRO 6000 Tendem DFlash2 throughput at one and four clients, pooled across code, math and chat.](docs/figures/rtx-pro-6000-tendem-throughput.svg)](docs/figures/rtx-pro-6000-tendem-throughput.svg)

| Engine | Drafter | 1 client (tok/s) | 4 clients (tok/s) |
|---|---|---:|---:|
| Stock SGLang | BF16 | 39.90 | 90.27 |
| Stock TensorRT-LLM | BF16 | 26.20 | 90.86 |
| Stock vLLM | BF16 | 46.51 | 106.49 |
| AX Engine | BF16 | **47.84** | **122.53** |
| AX Engine | NVFP4 | **50.45** | **127.68** |

With the BF16 drafter, AX led vLLM by 2.9% at one client and 15.1% at four
on pooled throughput. AX won at four clients on both launches. The
single-client winner changed between launches. The stock engines failed to load
the published NVFP4 drafter in their unmodified configurations. [Per-launch results, loader compatibility and tuning recipe](results/rtx_pro_6000_tendem/REPORT.md)

##### Qwen3.8-27B NVFP4

The 128-token retest on one RTX PRO 6000 (Workstation Edition), with stock
vLLM on the same pod. SGLang used FlashInfer cute-dsl FP4 GEMMs (the
add-on's SM12x default) and admitted one DFlash prefill at a time. The
tree server ran its grouped requests as GDN replay chain rounds, its SM120
default from this run on. It led stock vLLM on every workload at one
client and at eight.

[![RTX PRO 6000 Qwen3.8-27B NVFP4 on one pod: stock SGLang DFlash2, stock vLLM DFlash2, AX tree 32 and AX GDN replay at one and eight clients.](docs/figures/rtx-pro-6000-27b-nvfp4-prefill-graph.svg)](docs/figures/rtx-pro-6000-27b-nvfp4-prefill-graph.svg)

| Clients | Stock SGLang DFlash2 | Stock vLLM DFlash2 | AX tree 32 | AX GDN replay |
|---:|---:|---:|---:|---:|
| 1 | 317.8 / 257.6 / 168.4 | 293.9 / 281.8 / 170.8 | **436.1 / 366.6 / 211.5** | 335.8 / 272.8 / 178.9 |
| 8 | 1,160.4 / 1,105.6 / 666.3 | 1,002.6 / 907.4 / 702.7 | **1,403.7 / 1,340.6 / 826.2** | 1,350.0 / 1,291.3 / 802.3 |

Against stock vLLM on the same pod (code / math / chat):

| Clients | Stock SGLang DFlash2 | AX tree 32 | AX GDN replay |
|---:|---:|---:|---:|
| 1 | +8.1% / −8.6% / −1.4% | +48.4% / +30.1% / +23.8% | +14.3% / −3.2% / +4.7% |
| 8 | +15.7% / +21.8% / −5.2% | +40.0% / +47.7% / +17.6% | +34.6% / +42.3% / +14.2% |

Change from the tree server with state snapshots, the earlier default, on
this pod:

| Clients | AX tree 32 | GPU memory |
|---:|---:|---:|
| 1 | +0.9% / +0.9% / +0.9% | |
| 8 | +18.0% / +11.6% / +16.9% | 31.2 GB, from 41.1 GB |

Three to eight servers per lane, first sweep of each dropped. One-client
greedy outputs of the tree server were identical with and without replay on
24 of 24 prompts. Mean request time at eight clients was 33.2 / 35.3 /
15.3% below vLLM's.

The original SM120 batched-tree benchmark gave two to eight grouped requests
one 32-node tree each in a single target pass (`AX_BTREE`). The current
four-slot and eight-slot profiles can switch to 16 nodes at four requests.
A later pod without vLLM compared the fixed 32-node launch with the tree server
above (four servers against three, mean request time, positive is faster):

| Clients | Batched trees against chain rounds | Output tok/s with batched trees |
|---:|---:|---:|
| 1 | +0.5% / +0.2% / −0.0% | 397.6 / 332.5 / 191.5 |
| 2 | +28.0% / +19.3% / +13.0% | 589.4 / 531.9 / 294.1 |
| 4 | +19.8% / +14.9% / +3.2% | 900.6 / 841.8 / 458.7 |
| 8 | +3.4% / +4.8% / −0.9% | 1,311.0 / 1,335.6 / 713.4 |

That pod ran about 9% slower than the one in the tables above. One-client
outputs were identical on 24 of 24 prompts, and the server used 0.7 GB more.

[SM120 batched trees](results/sm120_batched_trees/REPORT.md) ·
[Tree server with replay](results/rtx_pro_6000_tree_replay/REPORT.md) ·
[Cross-engine rerun](results/cross_engine_2026-11-28/REPORT.md#rtx-pro-6000) ·
[Prefill-graph report](results/rtx_pro_6000_prefill_graph/REPORT.md) ·
[FP4 backend report](results/rtx_pro_6000_fp4_backend/REPORT.md) ·
[Earlier cross-engine table with TensorRT-LLM](docs/performance.md#rtx-pro-6000-qwen38-27b-nvfp4)

#### Qwen3.8-Flash-Next NVFP4

The 128-token retest on one RTX PRO 6000. AX MTP7 led code at both
concurrencies.

[![RTX PRO 6000 Flash Next NVFP4 throughput for stock AR, stock MTP3, AX MTP3, and AX MTP7 at one and eight clients.](docs/figures/rtx-pro-6000-flash-next-nvfp4-throughput.svg)](docs/figures/rtx-pro-6000-flash-next-nvfp4-throughput.svg)

| Clients | Stock MTP3 | AX MTP7 | Chat leader |
|---:|---:|---:|---|
| 1 | 183.5 / 164.1 / 134.0 | 218.9 / 174.0 / 114.7 | AX MTP3, 135.0 |
| 8 | 679.0 / 582.6 / 455.4 | 728.0 / 542.7 / 356.5 | stock MTP3, 455.4 |

[RTX PRO 6000 Flash Next tables](docs/performance.md#rtx-pro-6000-flash-next-serving-retest)

### RTX 5090

#### Qwen4-35B-A3B with DFlash2

##### Qwen4 DFlash2 current-main retest

One 32 GB RTX 5090 served Qwen4-35B-A3B NVFP4 with four request slots.
Stock SGLang and AX (`0a0e722`) used the same DFlash2 draft, width four,
BF16 KV and breakable prefill buckets. AX ran with native QSA. Throughput
cells give the first pair and restart pair. Each rate is the median of
two passes for that client count and server launch.

| Clients | Stock SGLang DFlash2 (tok/s) | ax-engine-sglang (tok/s) | AX vs. stock |
|---:|---:|---:|---:|
| 1 | 258.3 / 257.1 | 257.1 / 261.4 | −0.5% / +1.6% |
| 2 | 424.7 / 422.1 | 420.3 / 424.2 | −1.0% / +0.5% |
| 4 | 662.6 / 673.8 | 674.5 / 689.2 | +1.8% / +2.3% |

[![RTX 5090 Qwen4 matched throughput at one, two and four clients, with stock SGLang first and AX last in each pair.](docs/figures/rtx-5090-qwen4-main-retest.svg)](docs/figures/rtx-5090-qwen4-main-retest.svg)

AX had a small throughput lead at four clients in both launch pairs, with
higher p95 first-token latency. The one- and two-client rankings reversed.
Exact greedy output parity was not established. vLLM and TensorRT-LLM
were not rerun.

An AR diagnostic reproduced batch-shape sensitivity without DFlash2 on
both RTX 5090 and RTX PRO 6000. Layer-zero substitutions recovered one
solo first token on RTX 5090, but not exact logits on either card.
[Two-GPU prefill trace](results/qwen4_pro6000_hc_vram/REPORT.md#layer-zero-interventions-in-the-752-token-prefill)

The separate deterministic reference combines SGLang batch-invariant
execution with AX's stable QSA selector. On RTX 5090 and RTX PRO 6000,
AR and DFlash2 produced identical 128-token sequences for 24 prompts
at one and four clients, with and without CUDA graphs. With graphs, AX
DFlash2 reached 531.2 and 533.8 tok/s at four clients, respectively.
This opt-in route does not change the fast-path ranking above.
[Deterministic serving table, chart and receipts](results/qwen4_sm120_deterministic/REPORT.md#full-rollout-with-the-automatic-selector)

A disjoint 24-prompt holdout also matched all 128-token sequences.
With the same graph setup, DFlash2 reached 570.5 tok/s on RTX 5090
and 574.8 tok/s on RTX PRO 6000 at four clients.
[Holdout results](results/qwen4_sm120_deterministic/REPORT.md#holdout-workload-and-larger-prefill-buckets) ·
[Matched fast-path cost chart](results/qwen4_sm120_deterministic/REPORT.md#cost-of-deterministic-execution)

The Optuna follow-up screened three settings on the 5090. Neither of the
two shortlisted settings passed both independent-workload pairs, so the
launch defaults were unchanged. [Pilot table and chart](results/qwen4_rtx5090_optuna/REPORT.md) ·
[Six-launch restart calibration](results/qwen4_rtx5090_restart_variation/REPORT.md)

The follow-up found no persistent throughput gain from extra warmup and no
useful speed difference between BF16 head BLAS preferences.
[Warm-state and verify measurements](results/qwen4_rtx5090_warm_state/REPORT.md)

In the same-weight MoE backend follow-up, FlashInfer CUTLASS went from
+1.6% to −10.2% at four clients across two launch orders. AX kept AUTO
as the default. [MoE backend table and chart](results/qwen4_rtx5090_moe/REPORT.md#serving-results)

[Retest setup, timings and output checks](results/qwen4_rtx5090_main_retest/REPORT.md) ·
[Previous launch-safeguard retest](results/qwen4_rtx5090_launch_safeguards/REPORT.md) ·
[Offline Optuna tuning pilot](docs/qwen4_optuna.md) ·
[Earlier SM120 defaults study](results/sm120_qwen4_launch_defaults/REPORT.md) ·
[Earlier vLLM and TensorRT-LLM comparison](results/qwen4_rtx_5090/REPORT.md) ·
[AX 0.8.1 short-QSA prefill retest](docs/performance.md#ax-081-prefill-retest)

##### Earlier paired launches

Earlier AX revisions on this GPU, four concurrent clients, 24 short prompts, and 128 greedy output tokens. Each cell is the first launch / restart.

| AX configuration and stock baseline | 4 clients |
|---|---:|
| AX defaults (`20e8c60`) vs. stock SGLang DFlash2 | +7.1% / −2.3% |
| Earlier tuned AX DFlash2 vs. stock vLLM MTP3 | +13.7% / +9.4% |
| TensorRT-LLM 1.4.0rc5 | Model load failed |

AX DFlash2 led matched stock SGLang on the first launch. Stock SGLang led after the restart. The earlier tuned AX configuration led stock vLLM MTP3 on both launches. The [current-main retest](#qwen4-dflash2-current-main-retest) is the matched comparison. The RTX PRO 6000 column of the same launches is in [Qwen4-35B-A3B NVFP4 across engines](#qwen4-35b-a3b-nvfp4-across-engines).
[Throughput by launch, runtime revisions and compatibility results](docs/performance.md#earlier-rtx-5090-and-rtx-pro-6000-comparison)

#### Qwen3.8-27B

##### SGLang 1.0.1

| Route on SGLang 1.0.1 | Drafter | 1 client (tok/s) | Grouped clients (tok/s) | Request p50 / p95, grouped |
|---|---|---:|---:|---:|
| Stock SGLang, no speculation | none | 76.3 | 146.3 (2 clients) | 3.50 / 3.51 s |
| Stock SGLang, draft block 8 | DFlash2 | 195.1 | 357.7 (2 clients) | 1.30 / 2.25 s |
| Stock SGLang, draft block 16 | DFlash2 | 194.3 | 374.6 (2 clients) | 1.17 / 2.29 s |
| **AX Engine 1.1.0** | DFlash2 | **246.2** | **457.8** (2 clients) | 1.04 / 1.80 s |
| Stock SGLang, draft block 8 | Tendem BF16 | 203.6 | 686.9 (4 clients) | 1.32 / 2.35 s |
| **AX Engine 1.1.0** | Tendem NVFP4 | **279.1** | **852.4** (4 clients) | 1.12 / 1.89 s |

AX Engine against the faster stock route with the same drafter family, with 95% intervals:

- DFlash2: +26.2% [+22.5%, +30.0%] at 1 client and +22.2% [+18.8%, +25.7%] at 2 clients
- Tendem: +37.1% [+33.4%, +40.9%] at 1 client and +24.4% [+21.5%, +27.2%] at 4 clients

[![RTX 5090 throughput of stock SGLang v1.0.1 and AX Engine v1.1.0 with the DFlash2 and Tendem drafters.](docs/figures/rtx-5090-sglang-1-0-1-throughput.svg)](docs/figures/rtx-5090-sglang-1-0-1-throughput.svg)

Stock SGLang 1.0.1 cannot load the NVFP4 Tendem drafter, so its Tendem row uses the BF16 one.
Both sides used the [32 GB memory flags](#gpu-memory): two slots with DFlash2 and four with
Tendem. The row without speculation ran at two clients.
[Method and all runs](results/sglang_1_0_1_port/REPORT.md#stock-sglang-101-against-ax-110)

##### Tendem DFlash2 on Qwen3.8-27B NVFP4

One RTX 5090 served the same 24 code, math, and chat prompts with a common
NVFP4 target and 128 greedy output tokens per request. Precision in the table
refers to the drafter.

[![RTX 5090 Tendem DFlash2 throughput at one and two clients.](docs/figures/rtx-5090-tendem-throughput.svg)](docs/figures/rtx-5090-tendem-throughput.svg)

| Engine | Drafter | 1 client (tok/s) | 2 clients (tok/s) |
|---|---|---:|---:|
| Stock SGLang | BF16 | 183.83 | 310.75 |
| Stock vLLM | BF16 | 170.05 | 263.48 |
| AX Engine | BF16 | 242.95 | 352.23 |
| AX Engine | NVFP4 | 246.99 | 382.51 |

Runs that failed before timing include Stock SGLang (NVFP4), Stock TensorRT-LLM (BF16 and NVFP4), Stock vLLM (NVFP4).

[Per-pass timings, launch settings and compatibility](results/b200_h200_rtx5090_tendem/REPORT.md#rtx-5090-results)

##### Qwen3.8-27B NVFP4

The 128-token retest on one 32 GB RTX 5090 with two request slots, with
stock vLLM on the same pod. SGLang used FlashInfer cute-dsl FP4 GEMMs, the
add-on's SM12x default. The tree server now runs with its SM120 launch
defaults: replay chain rounds, and for two requests one 32-node tree each in
one target pass (`AX_BTREE`). It led stock vLLM on every workload at one and
two requests. TensorRT-LLM DFlash2 ran out of memory creating the target
and drafter on the 32 GB card.

[![RTX 5090 Qwen3.8-27B NVFP4 on one pod: stock SGLang DFlash2, stock vLLM DFlash2, AX tree 32 and AX GDN replay at one and two requests.](docs/figures/rtx-5090-27b-nvfp4-prefill-graph.svg)](docs/figures/rtx-5090-27b-nvfp4-prefill-graph.svg)

| Requests | Stock SGLang DFlash2 | Stock vLLM DFlash2 | AX tree 32 | AX GDN replay |
|---:|---:|---:|---:|---:|
| 1 | 352.4 / 287.2 / 172.8 | 328.2 / 281.2 / 183.5 | **458.8 / 372.1 / 221.2** | 373.2 / 305.3 / 184.0 |
| 2 | 473.9 / 475.8 / 284.0 | 511.3 / 483.8 / 301.5 | **646.0 / 655.0 / 356.4** | 498.0 / 499.7 / 298.3 |

Against stock vLLM on the same pod (code / math / chat):

| Requests | Stock SGLang DFlash2 | AX tree 32 | AX GDN replay |
|---:|---:|---:|---:|
| 1 | +7.4% / +2.1% / −5.8% | +39.8% / +32.3% / +20.5% | +13.7% / +8.6% / +0.3% |
| 2 | −7.3% / −1.7% / −5.8% | +26.3% / +35.4% / +18.2% | −2.6% / +3.3% / −1.1% |

Two to five servers per lane, first sweep of each dropped. Mean request time
at two requests was 25.3 / 26.6 / 16.0% below vLLM's; with chain rounds for
two requests, the 0.6.2 default, the same server was level with vLLM there
(514.4 / 518.0 / 301.9 tok/s). The tree server peaked at 28.9 GB. With four
request slots (30.1 GB) batched trees served four clients 8.4 / 18.3 /
11.8% faster than chain rounds by mean request time. vLLM's mean first-token time
was 69 / 68 / 44 ms at one request against 41 / 40 / 31 ms.

[SM120 batched trees](results/sm120_batched_trees/REPORT.md#rtx-5090) ·
[Cross-engine rerun](results/cross_engine_2026-11-28/REPORT.md#rtx-5090) ·
[5090 prefill-graph report](results/rtx_5090_prefill_graph/REPORT.md) ·
[FP4 backend report](results/rtx_pro_6000_fp4_backend/REPORT.md#rtx-5090) ·
[Earlier 5090 studies](docs/performance.md#geforce-rtx-5090-qwen38-27b-nvfp4)

### Jetson Thor

The [Thor NVFP4 hot-path review](results/thor_nvfp4_hotpath/REPORT.md)
includes launch commands for throughput and repeatability, tests with
long prompts, and cancellation during streaming. Each comparison uses
one Thor. With [the same launch settings](results/thor_nvfp4_hotpath/REPORT.md#main-results),
changing only the wheel moved eight-client throughput by +0.37% on
Qwen4 and −0.09% on Tendem. The larger gains below include changes
to the serving configuration.

#### Qwen4-35B-A3B with DFlash2

Use the Qwen4 day-0 build. The tested SGLang 1.0.0 image could not
load the checkpoint. AX selects FlashInfer CUTLASS for automatic
NVFP4 MoE on a single SM110. With draft width six, substituting Triton
for FlashInfer **draft** attention raised throughput from 69.69 to
75.30 tok/s at one client and from 136.28 to 147.07 at four. At four
clients, 32 of 48 responses matched the first FlashInfer run exactly.
In a separate comparison with deterministic inference and eight
clients, width-four Triton DFlash2 reached 199.55 tok/s versus
154.28 with the target alone. All 72 replies at one, four and
eight clients matched the target-only serial output on 24 prompts.
With normal EOS stopping, width eight completed 88 numerical questions
in 45.16 s versus 93.06 s for the target alone (**2.06×**).
Both starts matched all 88 token sequences. In a clean shell,
export the checkpoint paths as `TARGET` and `DRAFT`. Run
`QWEN4_TUNE_WIDTH=8 bash benchmarks/sglang/run_qwen4_5090.sh thor-deterministic triton 8`.
The last argument sets the slot count.

On that pinned deterministic build, try `AX_THOR_BF16_TILES=1`
for [smaller BF16 output tiles](results/thor_nvfp4_hotpath/REPORT.md#qwen4-with-smaller-bf16-tiles).
In four paired starts per setting at `11b0ccb`, enabling the option
at width eight reduced mean time for 88 questions with continuous
refill from 45.19 to 44.53 s on eight slots. At width four,
eight-client 128-token streams rose from 199.57 to 206.05 tok/s.
All 3,968 paired replies and verification counts across widths and
slot counts matched. [Rechecking the final wheel](results/thor_nvfp4_hotpath/REPORT.md#qwen4-after-removing-the-tendem-option)
at `fea2200` in one pair per setting gave 45.18 → 44.50 s and
200.12 → 206.21 tok/s. The option is disabled by default.

For eight short streams, try
`bash benchmarks/sglang/run_qwen4_5090.sh thor-throughput 8`.
Changing the draft backend, vocabulary and admission settings
[raised throughput from 192.67 to 204.74 tok/s](results/thor_nvfp4_hotpath/REPORT.md#eight-slot-streaming-holdout-across-restarts)
and reduced p95 time to first token from 1.69 s to 374 ms.
Only 18/48 complete replies matched the first control pass.
At [half occupancy](results/thor_nvfp4_hotpath/REPORT.md#qwen4-without-the-plugin),
the shortcut was slower than the matched SGLang-only control.

In [four paired restarts on the same wheel](results/thor_nvfp4_hotpath/REPORT.md#choosing-an-eight-slot-qwen4-profile),
the throughput preset and the width-four deterministic command with
smaller BF16 tiles handled eight short streams at 204.64 and 206.08
tok/s respectively. The gap was under 1%. First-token p95 favored
the throughput preset by 77 ms. At eight clients on 192 multilingual
prompts with a fixed 128-token output, the throughput preset was
faster at 208.69 versus 195.45 tok/s. Only 363/576 of its repeated
outputs matched its first start. The deterministic command repeated
all 576.

For complete answers with the throughput preset, run
`bash benchmarks/sglang/run_qwen4_5090.sh thor-throughput 8 --width 8`.
[Changing the draft width](results/thor_nvfp4_hotpath/REPORT.md#running-the-qwen4-width-argument)
reduced the time for the same 88 questions from 46.73 to 37.32 s.
It matched 11/88 target-only sequences. Short streams lost 5.6%
throughput at that width.
[Normal-EOS latency](results/thor_nvfp4_hotpath/REPORT.md#deterministic-draft-width-with-normal-eos) ·
[Target-only comparison](results/thor_nvfp4_hotpath/REPORT.md#qwen4-against-target-only-generation) ·
[Draft attention comparison](results/thor_nvfp4_hotpath/REPORT.md#draft-attention-on-new-prompts) ·
[Historical Qwen4 per-host tables and charts](docs/performance.md#jetson-thor-qwen4-35b-a3b)

#### Qwen3.8-27B

##### SGLang 1.0.1

| Route on SGLang 1.0.1 | Drafter | 1 client (tok/s) | 8 clients (tok/s) | Request p50 / p95, grouped |
|---|---|---:|---:|---:|
| Stock SGLang, no speculation | none | 13.8 | 87.4 | 10.62 / 10.64 s |
| Stock SGLang, draft block 8 | DFlash2 | 39.5 | 180.2 | 5.22 / 8.40 s |
| Stock SGLang, draft block 16 | DFlash2 | 40.6 | 162.0 | 5.30 / 10.26 s |
| **AX Engine 1.1.0** | DFlash2 | **57.8** | **243.5** | 3.74 / 6.55 s |
| Stock SGLang, draft block 8 | Tendem BF16 | 40.2 | 184.9 | 4.97 / 8.44 s |
| **AX Engine 1.1.0** | Tendem NVFP4 | **65.9** | **269.3** | 3.33 / 5.91 s |

AX Engine against the faster stock route with the same drafter family, with 95% intervals:

- DFlash2: +42.2% [+37.2%, +47.1%] at 1 client and +35.5% [+31.0%, +40.3%] at 8 clients
- Tendem: +64.0% [+57.4%, +71.3%] at 1 client and +46.0% [+42.0%, +50.1%] at 8 clients

[![Jetson Thor throughput of stock SGLang v1.0.1 and AX Engine v1.1.0 with the DFlash2 and Tendem drafters.](docs/figures/jetson-thor-sglang-1-0-1-throughput.svg)](docs/figures/jetson-thor-sglang-1-0-1-throughput.svg)

Stock SGLang 1.0.1 cannot load the NVFP4 Tendem drafter, so its Tendem row uses the BF16 one.
This run used 100 prompts of 128 tokens, half the size of the runs on the other GPUs.
[Method and all runs](results/sglang_1_0_1_port/REPORT.md#stock-sglang-101-against-ax-110)

##### Tendem launcher on SGLang 1.0.0

On SGLang 1.0.0, export `TARGET` for Qwen3.8-27B NVFP4 and
`DRAFT` for the **mixed NVFP4 Tendem drafter**. Run
`bash benchmarks/sglang/run_tendem_thor.sh serve 8`.
The [current eight-slot configuration](results/thor_nvfp4_hotpath/REPORT.md#tendem-throughput-with-the-enlarged-kv-pool)
reserves 4,160 KV positions per slot for a 4,096-token context.
It reached 177.29 tok/s at four clients and 274.18 at eight.

The earlier eight-slot comparison used 4,096 positions per slot.
At four clients, the minimal AX launch and the throughput launcher
measured 113.09 and 176.83 tok/s. At eight clients they measured
156.86 and 273.57 tok/s. This comparison changes attention, replay
and tree batching. Most greedy outputs changed. Check application
quality before switching.

For repeatable greedy-only traffic, use
`bash benchmarks/sglang/run_tendem_thor.sh serve 8 deterministic`.
On [88 numerical questions](results/thor_nvfp4_hotpath/REPORT.md#tendem-with-17-prefill-sizes-and-normal-eos)
it took 74.57 s versus 337.70 s for the target alone (**4.53×**).
Both scored 84/88 under strict grading. Only 12/88 complete
sequences were identical to the target's. [Sharing a batch with sampled requests](results/thor_nvfp4_hotpath/REPORT.md#tendem-with-sampled-peers)
can change greedy replies even with this setting.

For mixed traffic, `bash benchmarks/sglang/run_tendem_thor.sh serve 8 mixed`
keeps the same width-eight chain as peers join or leave. Its
[greedy reference differs from the tree's](results/thor_nvfp4_hotpath/REPORT.md#tendem-with-a-fixed-chain).
At eight slots the selector fix raised greedy matches from
327/384 to 384/384 in mixed batches. Throughput went from
175.64 to 173.93 tok/s. Both commands also accept four slots.

[Four-slot results](results/thor_nvfp4_hotpath/REPORT.md#four-slot-launcher-across-restarts) ·
[Eight-slot results](results/thor_nvfp4_hotpath/REPORT.md#eight-slot-launcher-across-restarts) ·
[Launcher](benchmarks/sglang/run_tendem_thor.sh)

<a id="sglang-100-on-jetson-thor"></a>

##### Tendem DFlash2 on two Thor hosts

With the same BF16 Tendem drafter, AX Engine 1.0.0 reached
**52.54 tok/s at C1** and **139.54 tok/s at C4**, up **45.4%** and
**49.3%** over stock SGLang 1.0.0.
Each cell equally weights the two standalone hosts. Both ran the same
Qwen3.8-27B NVFP4 target, 24 fixed prompts, and 128 greedy output tokens
per request. The unit is output tok/s per host, not combined throughput.

| Engine | Drafter | C1 | C4 |
|---|---|---:|---:|
| Stock SGLang 1.0.0 | BF16 | 36.14 | 93.49 |
| Stock SGLang 1.0.0 | NVFP4 | — | — |
| ax-engine-sglang 1.0.0 (source) | BF16 | 52.54 | 139.54 |
| ax-engine-sglang 1.0.0 (source) | NVFP4 | 61.54 | 147.80 |

[![Two-host mean of SGLang v1.0.0 and AX Engine v1.0.0 Tendem DFlash2 throughput, at one and four concurrent clients.](docs/figures/jetson-thor-tendem-v1-throughput.svg)](docs/figures/jetson-thor-tendem-v1-throughput.svg)

Stock could not load the NVFP4 drafter, so the AX NVFP4 lane has no
matched stock comparison. In a separate stock PP2 test, the active
QSFP lane transferred data faster than the management link, but the
short 27B AR workload did not show a repeatable inference speedup.
[Detailed results and QSFP tests](results/thor_v1_refresh/REPORT.md)

##### GDN replay and tree on one Thor

At eight concurrent clients, AX Engine 1.0.0 raised DFlash2 block-8
throughput from **114.76 to 139.96 output tok/s (+22.0%)** with GDN replay.
The AX tree reached **150.51 tok/s**, **31.1%** above the fastest stock lane
at that client count. Both used SGLang 1.0.0 and the same Qwen3.8-27B NVFP4
target and DFlash2 drafter on one Jetson Thor.

| Route | C1 | C2 | C4 | C8 |
|---|---:|---:|---:|---:|
| Stock SGLang AR | 13.68 | 26.53 | 42.63 | 61.43 |
| Stock DFlash2 block 8 | 30.61 | 51.89 | 81.24 | 114.76 |
| Stock DFlash2 block 16 | 31.81 | 51.04 | 68.41 | 86.75 |
| AX GDN replay, block 8 | 32.37 | 56.49 | 91.48 | 139.96 |
| AX 32-node tree, draft block 16 | 41.89 | 67.25 | 108.26 | 150.51 |

[![At eight clients on Jetson Thor, AX Engine v1.0.0 reaches 139.96 output tokens per second with replay and 150.51 with the tree, compared with 114.76 for the fastest SGLang v1.0.0 lane.](docs/figures/jetson-thor-sglang-v1-throughput.svg)](docs/figures/jetson-thor-sglang-v1-throughput.svg)

**Answer quality.** Stock block 8, AX replay and AX tree answered the same
**32 of 33** questions correctly in a targeted solve-first rerun. In blinded
Grok, Muse and AGY CLI reviews of eight open-ended tasks, Replay tied stock
on all eight. Tree tied seven and won one. This small test found no
consistent quality regression. It does not establish token-for-token parity
or general quality improvement.
[Throughput and latency report](results/sglang_v1_stock_vs_ax_thor_2026-12-10/REPORT.md) · [Quality report](results/sglang_v1_quality_thor_2026-12-10/REPORT.md)

**Later AX source comparison.** On two Thor systems running independently,
the [tree verification changes](results/sglang_v1_tree_thor_2026-12-14/REPORT.md)
raised C8 throughput from **162.81 to 175.45 output tok/s (+7.77%)** with
32 nodes. The gain was **4.31%** when AX selected tree size by batch and
**0.75%** at C1 with 32 nodes. These runs compare AX revisions on a
separate workload. Short replies could start later and [answers varied
with scheduling](results/sglang_v1_tree_quality_thor_2026-12-14/REPORT.md).

Earlier Qwen3.8-27B and Tendem measurements, including per-host tables and charts, are in [Serving performance](docs/performance.md#jetson-thor-qwen38-27b).

#### MiniMax M2.7 NVFP4 on two Thor hosts

AX Engine 1.0.0 with opt-in W8A16 attention delivered **25.7% more output
tokens per second at C1**, **17.0% at C2**, and **23.2% at C4** than stock
SGLang 1.0.0. Both used one autoregressive PP2 replica over the same
10 GbE QSFP lane, with the same NVFP4 experts and BF16 KV cache. The
rates are for the whole replica, not averages of two standalone hosts.

| Engine | Attention projections | C1 | C2 | C4 |
|---|---|---:|---:|---:|
| Stock SGLang 1.0.0 | BF16 | 17.45 | 28.43 | 40.26 |
| ax-engine-sglang 1.0.0 (source) | W8A16 for 1–8 rows | 21.92 | 33.26 | 49.60 |

[![Stock SGLang v1.0.0 and AX Engine v1.0.0 output tokens per second on the same dual-Thor MiniMax M2.7 replica, at one, two and four clients.](docs/figures/dual-thor-minimax-m27-w8a16.svg)](docs/figures/dual-thor-minimax-m27-w8a16.svg)

The option changes attention weight precision and is off by default.
With the larger KV pool used for long-answer testing, a second speed
sweep gained 24.0%, 17.7%, and 4.6% at C1, C2, and C4. One of the two
AX C4 passes was slower than stock in that run.

Both engines answered 8/8 objective questions at C1 and C4. In the
larger-pool sampled repeat, AX completed 7/8 long answers and stock
completed 5/8, with no request errors in either arm. Grok, Muse, and AGY
tied all five pairs in which both engines completed an answer. These
are small quality checks, not an exact-output claim.
[Launch profile](docs/minimax-thor.md#w8a16-attention-for-autoregressive-serving) ·
[Throughput, first-token latency and answer checks](results/minimax_thor_speed/REPORT.md#pp2-autoregressive-serving-with-w8a16-attention)

### Exact outputs

`AX_QUALITY_PROFILE=verified` refuses SGLang 1.0.0 because the existing
exact-output measurements cover SGLang 0.5.23 only. In those runs on
RTX PRO 6000, autoregressive decoding and the width-eight DFlash2 chain
matched serialized AR at 128 and 1,024 tokens. The 16-node tree diverged
on two of ten prompts at 1,024 tokens. The speed tables above do not
carry that match.
[Verified profile](docs/reports/2026-11-21-verified-profile-gate.md)

The tree launches in the speed tables make no exact-output claim, on any
GPU and with any tree size. The target still decides every token, but
batched verification and one-token decoding run different kernels, so
greedy text can differ between launches, backends and batch sizes. Stock
SGLang's own NVFP4 outputs differ in the same way. For the NVFP4 tree on
Jetson Thor a plain SGLang server without speculative decoding scored the
committed tokens instead: the 32-node tree chose a token the reference
ranked more than 0.5 nats lower on 1.01–1.43% of tokens, against
1.05–1.46% for stock SGLang's DFlash2 chain and 1.02–1.39% for plain
decoding.
[Teacher-forced check](results/thor_batched_trees/REPORT.md#teacher-forced-check)

The experimental `AX_BTREE_NODES_BY_BATCH` table had the same check at
four and eight clients: 1.04–1.31% with 16 nodes per request, against
1.12–1.43% for the default launch and 1.14–1.46% for the stock chain in
that run. With the table the node count follows the number of requests in
a round, so greedy outputs also depend on which requests share a round: at
four and eight clients 17 and 20 of 72 outputs equalled those of the
32-node launch.
[Tree size by batch](results/thor_batched_trees/REPORT.md#tree-size-by-batch-ax_btree_nodes_by_batch-experimental)

## Repository

| Path | Use |
|---|---|
| [docs/](docs/) | Install, platforms, routes, and design |
| [docs/performance.md](docs/performance.md) | Full comparisons, older studies, and ablations |
| [ax-engine-sglang/](ax-engine-sglang/) | Package, launch defaults, and environment variables |
| [benchmarks/sglang/](benchmarks/sglang/) | Serving benchmarks and correctness checks |
| [contracts/](contracts/) | Benchmark record and acceptance contracts |
| [results/](results/) | Campaign reports |

The project started as Next-Concept Model experiments and moved to
target-verified speculative decoding.
[Research history](docs/results-history.md)

## Related projects

- [AX Quant](https://github.com/defai-digital/ax-quant) — Builds AXQ model packs: MXFP for MLX on Apple Silicon and NVFP4 for NVIDIA GPUs.
- [AX Engine](https://github.com/defai-digital/ax-engine) — Runs models on Apple Silicon with MLX.
- [AX Tendem](https://github.com/defai-digital/ax-tendem) — Develops speculative draft models and integrations for MLX and SGLang.

## Contributing

Issues, wishlist items, reproducible benchmarks, and docs feedback are welcome.
Unsolicited code PRs for verification, kernel, or performance paths are
generally not accepted — open an issue first. See [CONTRIBUTING.md](CONTRIBUTING.md).
Report security issues privately. See [SECURITY.md](SECURITY.md).
Participation follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## Community

- Website: [automatosx.com](https://automatosx.com)
- Discord: [Join us](https://discord.gg/MECsKdA6zF)
- Email: [enquiry@defai.digital](mailto:enquiry@defai.digital)

## License

Apache License, Version 2.0. [License text](LICENSE) · [Third-party notices](ax-engine-sglang/NOTICE)
