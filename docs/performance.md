# Serving performance

## How to read the comparisons

- **Stock SGLang AR** uses standard autoregressive decoding without speculation.
- **Stock SGLang + DFlash2** uses SGLang's built-in DFlash2 chain verifier and
  the indicated draft block size.
- **SGLang + ax-engine-sglang** enables the AX Engine add-on and uses the
  verifier and width shown for that run.
- **Stock vLLM** in the earlier comparisons is `0.34.0rc1.dev1105+g2f170a0fe` with no plugins, run on
  the same checkpoint, drafter, prompts and output budget as the table it
  joins. Its DFlash2 lanes use `num_speculative_tokens: 7`, the drafter's
  eight-position block.

New comparisons follow GPU order: B200, H200, RTX PRO 6000, GeForce RTX 5090, then Jetson Thor. Within a GPU, read Qwen4-35B-A3B with DFlash2 before Qwen3.8-27B. The landing [README](../README.md#measured-throughput) uses that order. The SGLang 1.0.1 section below is the current measurement. The SGLang 1.0.0 sections after it follow the same order. Older campaigns stay grouped by the study that produced them.

Each row compares output tokens per second within one workload and platform.
The reports record runtime versions, checkpoint revisions, request limits and
kernel settings. Results collected on SGLang 0.5.x or 1.0.0 do not
establish throughput, memory use or exact-output parity on SGLang 1.0.1.
Compare bar lengths across panels that share a scale. In panels with separate
scales, use the printed values. Startup failures and missing runs have no
measured rate. The tables and linked reports give the underlying values.
[Model routes and precision support](README.md#model-routes)

## SGLang 1.0.1 on five GPUs

Stock SGLang 1.0.1 and AX Engine 1.1.0 ran Qwen3.8-27B NVFP4 from one Python
environment on the same GPU, one server at a time. Stock kept SGLang's defaults
and AX used `--ax-auto`. The table gives the gain of AX over the faster stock
draft block (8 or 16), with 95% intervals from resampling the prompts. The
number of grouped clients is in brackets.

| GPU | Drafter | 1 client | Grouped clients | Grouped, stock with delay 1 |
|---|---|---:|---:|---:|
| B200 | DFlash2 | +16.7% [+13.1, +20.5] | +6.0% [+2.8, +9.3] (8) | not run |
| B200 | Tendem | +20.2% [+17.3, +23.1] | +8.6% [+5.9, +11.3] (8) | not run |
| H200 | DFlash2 | +6.6% [+3.9, +9.4] | +14.2% [+11.7, +16.8] (8) | +5.4% [+3.4, +7.4] |
| H200 | Tendem | +10.8% [+8.4, +13.0] | +17.0% [+14.9, +19.1] (8) | not run |
| RTX PRO 6000 | DFlash2 | +26.4% [+22.1, +30.3] | +25.8% [+22.1, +29.8] (8) | +19.5% [+16.0, +23.2] |
| RTX PRO 6000 | Tendem | +41.6% [+38.0, +45.0] | +33.3% [+29.7, +36.8] (8) | not run |
| RTX 5090 | DFlash2 | +26.2% [+22.5, +30.0] | +22.2% [+18.8, +25.7] (2) | not run |
| RTX 5090 | Tendem | +37.1% [+33.4, +40.9] | +24.4% [+21.5, +27.2] (4) | not run |
| Jetson Thor | DFlash2 | +42.2% [+37.2, +47.1] | +35.5% [+31.0, +40.3] (8) | not run |
| Jetson Thor | Tendem | +64.0% [+57.4, +71.3] | +46.0% [+42.0, +50.1] (8) | not run |

"Delay 1" gives the stock server `--min-free-slots-delay 1`, which `--ax-auto`
sets at eight slots. Stock cannot load the NVFP4 Tendem drafter, so its Tendem
lanes use the BF16 one. Tok/s for each GPU are in the
[README](../README.md#measured-throughput).

On the Jetson Thor, AX Engine 1.1.0 chose Triton attention and 16-node trees
from five requests. The current source keeps FlashInfer attention and 32-node
trees, which [suit long contexts better](../ax-engine-sglang/README.md#attention-backend-on-jetson-thor),
so its short-prompt results will differ from these rows.
[Method, tables, checks and the comparison with AX 1.0.1](../results/sglang_1_0_1_port/REPORT.md) · [Measurement data](reports/data/2026-12-23-sglang-1-0-1/throughput.json)

## SGLang 1.0.0 on B200

The same single B200 (SM100) ran all five Qwen3.8-27B NVFP4 routes. AX
lanes used the published AX Engine 1.0.0 wheel with `AX_GDN_PREFILL_GRAPH=0`.
Both AX routes failed at startup with the default AX prefill graph. All
measured lanes used the same target, FP8-E4M3 KV cache, FlashInfer dense
attention and FlashInfer CUTLASS FP4 GEMMs. All speculative lanes used the
same BF16 DFlash2 drafter. The table pools two timed passes per concurrency
over ten frozen prompts at 128 greedy output tokens per request. Throughput
includes prefill, decode and loopback HTTP. Startup and warm-up are excluded.

| Route | C1 | C2 | C4 | C8 | C8 p50 / p95 (s) |
|---|---:|---:|---:|---:|---:|
| Stock SGLang AR | 139.65 | 260.50 | 519.48 | 926.10 | 1.117 / 1.236 |
| Stock DFlash2 block 8 | 299.24 | 501.93 | 752.21 | 1,131.65 | 0.788 / 1.369 |
| Stock DFlash2 block 16 | 284.85 | 475.91 | 757.15 | 1,016.70 | 0.934 / 1.484 |
| AX GDN replay, block 8 | 311.16 | 550.56 | 888.31 | 1,367.87 | 0.687 / 1.123 |
| AX 32-node tree, draft block 16 | 350.58 | 534.06 | 924.69 | 1,376.28 | 0.669 / 1.057 |

At C8, replay measured +20.87% against the stock block-8 lane. The tree
measured +35.37% against stock with the same 16 draft positions and
+21.62% against stock block 8. This compares complete routes using each
engine’s launch policy. It does not isolate individual kernels or establish
exact-output parity.
[Run configuration and reproduction](../results/b200_sglang_v1_speed/REPORT.md) · [Measurement data](reports/data/2026-12-10-b200-sglang-v1/throughput.json)

## SGLang 1.0.0 on H200, RTX PRO 6000 and RTX 5090

The H200 and RTX PRO 6000 comparisons used Qwen3.8-27B NVFP4 with the same
DFlash2 drafter across AR, stock speculative and AX lanes. Each lane used one
server with two running slots, `mem_fraction_static=0.8`, 8,192 KV tokens and
radix cache disabled. Ten published prompts generated exactly 128 greedy
tokens per request. C1 reports the median of three recorded passes after
warmup; C2 is one 40-request pass. End-to-end throughput includes prefill,
decode and local HTTP, but excludes startup and warmup. Deltas are against
stock DFlash2 block 8. These development measurements do not establish
statistical significance, exact-output parity or performance at other client
counts.

### H200

The H200 used FA3 attention, Marlin FP4 GEMMs and FP8-E4M3 KV cache.

| Route | C1 output tok/s | C2 output tok/s | C1 vs. stock8 | C2 vs. stock8 |
|---|---:|---:|---:|---:|
| Stock SGLang AR | 106.41 | 199.14 | — | — |
| Stock DFlash2 block 8 | 243.89 | 383.77 | — | — |
| AX accepted-prefix replay 8 | 233.27 | 397.32 | −4.35% | +3.53% |
| AX tree 32 | **255.11** | **399.70** | **+4.60%** | **+4.15%** |

![H200 SGLang v1.0.0 throughput for stock AR, stock DFlash2, AX Engine v1.0.0 replay and tree at one and two clients.](figures/h200-sglang-v1-throughput.svg)

Replay measured 4.35% below stock at C1 and 3.53% above at C2. Tree 32 led
stock by 4.60% and 4.15%. These are mixed results, not a blanket replay
speedup. [Per-pass values, launch configuration and limitations](../results/h200_sglang_v1_speed/REPORT.md)

### RTX PRO 6000

The PRO 6000 Blackwell Server Edition used FlashInfer attention, FlashInfer
CuteDSL FP4 GEMMs and FP8-E4M3 KV cache.

| Route | C1 output tok/s | C2 output tok/s | C1 vs. stock8 | C2 vs. stock8 |
|---|---:|---:|---:|---:|
| Stock SGLang AR | 71.21 | 131.79 | — | — |
| Stock DFlash2 block 8 | 141.78 | 267.78 | — | — |
| AX accepted-prefix replay 8 | 152.15 | 288.48 | +7.31% | +7.73% |
| AX tree 32 | **169.50** | **299.60** | **+19.55%** | **+11.88%** |

![RTX PRO 6000 SGLang v1.0.0 throughput for stock AR, stock DFlash2, AX Engine v1.0.0 replay and tree at one and two clients.](figures/rtx-pro-6000-sglang-v1-throughput.svg)

Both AX routes led stock DFlash2 at both measured client counts on this pod.
The tree launch enabled replay for its chain rounds through the launch
defaults. [Per-pass values, launch configuration and limitations](../results/rtx_pro_6000_sglang_v1_speed/REPORT.md)

### RTX 5090

Only stock AR produced throughput measurements on the 32 GB RTX 5090. C1 is
the median of three passes (76.20, 76.44 and 76.36 tok/s); C2 has one pass.

| Route | C1 output tok/s | C2 output tok/s | Status |
|---|---:|---:|---|
| Stock SGLang AR | 76.36 | 133.35 | Measured |
| Stock DFlash2 block 4 | — | — | Unmeasured: server could not allocate KV cache |
| AX speculative routes | — | — | Not measured without a stock speculative baseline |

Stock block-4 launches failed at static memory fractions 0.8 and 0.9, with
eager prefill, and with one request slot. The final error was `Loaded weights
leave no GPU memory for the KV cache`. This is a failed measurement, not a
passed compatibility test or a zero-throughput result. [AR results and launch-attempt record](../results/rtx_5090_sglang_v1_speed/REPORT.md)


## SGLang 1.0.0 on Jetson Thor

For a separate comparison using the mixed NVFP4 Tendem drafter,
see the [Thor hot-path measurements](../results/thor_nvfp4_hotpath/REPORT.md#tendem-nvfp4).
They separate tree construction time from client throughput and compare
fixed groups with independently refilled streams. Choose the
[deterministic tree](../results/thor_nvfp4_hotpath/REPORT.md#tendem-with-17-prefill-sizes-and-normal-eos)
for greedy-only workloads and test the
[fixed chain](../results/thor_nvfp4_hotpath/REPORT.md#tendem-with-a-fixed-chain)
when sampled requests can share the same batch. Each has a different
greedy reference. The companion
[Qwen4 measurements](../results/thor_nvfp4_hotpath/REPORT.md#qwen4-dflash2)
use the Qwen4 day-0 build on the other host.

[Smaller BF16 tiles](../results/thor_nvfp4_hotpath/REPORT.md#why-tendem-kernel-gains-did-not-reach-clients)
shortened the Tendem projection kernels in isolation. At eight
clients, most of their time already overlapped a longer CUTLASS
operation. All four paired starts lost throughput, from 264.47 to
263.52 tok/s overall. The plugin keeps the original tiles on Tendem.

### Tendem DFlash2 on two Thor hosts

With the same BF16 Tendem drafter, AX Engine 1.0.0 reached
**52.54 tok/s at C1** and **139.54 tok/s at C4**, up **45.4%** and
**49.3%** over stock SGLang 1.0.0.
Both hosts ran the same target, drafter revision within each lane, and
24 interleaved code, math and chat prompts with 128 greedy output tokens.
Two passes are pooled at each client count on a host, followed by the
equal-weight mean across the hosts. This is throughput per host.

| Engine | Drafter | C1 | C4 |
|---|---|---:|---:|
| Stock SGLang 1.0.0 | BF16 | 36.14 | 93.49 |
| Stock SGLang 1.0.0 | NVFP4 | — | — |
| ax-engine-sglang 1.0.0 (source) | BF16 | 52.54 | 139.54 |
| ax-engine-sglang 1.0.0 (source) | NVFP4 | 61.54 | 147.80 |

![SGLang v1.0.0 and AX Engine v1.0.0 Tendem DFlash2 results at C1 and C4, averaged across two independent Thor hosts.](figures/jetson-thor-tendem-v1-throughput.svg)

AX 1.0.0 was built from a pinned source commit. Stock rejected the mixed
NVFP4 drafter and the v1 image could not recognize the old `qwen4_moe`
architecture on either host. Neither refusal has a throughput value.
[Per-host data, frozen workload and QSFP results](../results/thor_v1_refresh/REPORT.md)

[Dedicated QSFP and stock PP2](../results/thor_v1_refresh/REPORT.md#stock-sglang-100-pp2-results)
measured one 10GbE lane separately from inference. TCP goodput was
6.01–6.05 Gb/s compared with 2.35 Gb/s on management Ethernet. Stock
two-node 27B AR measured −4.0% at C1 and +8.3% at C4 after switching to
QSFP, but one management C4 pass beat both QSFP passes. A repeatable
inference speedup was not established. No AX speculative PP2 was tested.

### GDN replay and tree on one Thor

The comparison used one Jetson Thor (SM110), Qwen3.8-27B NVFP4, the same
DFlash2 drafter for all speculative routes, BF16 KV cache, Triton attention,
and FlashInfer CUTLASS FP4 GEMMs. The stock lanes disabled plugins and the
AX lanes used AX Engine 1.0.0. The table pools two timed passes per client
count over ten fixed prompts at 128 greedy output tokens per request.
End-to-end throughput includes prefill, decode and local HTTP. Model load,
startup graph capture and warm-up are excluded.

| Route | C1 tok/s | C2 tok/s | C4 tok/s | C8 tok/s | C8 request p50 / p95 (s) |
|---|---:|---:|---:|---:|---:|
| Stock SGLang AR | 13.68 | 26.53 | 42.63 | 61.43 | 11.34 / 11.34 |
| Stock DFlash2 block 8 | 30.61 | 51.89 | 81.24 | 114.76 | 7.07 / 10.99 |
| Stock DFlash2 block 16 | 31.81 | 51.04 | 68.41 | 86.75 | 9.02 / 12.31 |
| AX GDN replay, block 8 | 32.37 | 56.49 | 91.48 | 139.96 | 5.44 / 8.86 |
| AX 32-node tree, draft block 16 | 41.89 | 67.25 | 108.26 | 150.51 | 5.49 / 8.48 |

![Jetson Thor throughput at one, two, four and eight clients for SGLang v1.0.0 and AX Engine v1.0.0. At eight clients, AX GDN replay reaches 139.96 tokens per second and AX Tree reaches 150.51.](figures/jetson-thor-sglang-v1-throughput.svg)

At C8, Replay was **22.0% faster** than stock with the same draft block 8.
Tree was **31.1% faster** than the fastest stock lane at C8, which used
block 8. Compared with stock at the same block 16, Tree was 73.5% faster.
Stock block 8 logged 10.12 GB of intermediate SSM snapshots and AX Replay
logged none, allocating about 0.055 GB of replay buffers instead. These are
allocator-reported startup buffers, not peak server memory. [Throughput report](../results/sglang_v1_stock_vs_ax_thor_2026-12-10/REPORT.md) · [Measurement data](reports/data/2026-12-10-sglang-v1-thor/throughput.json)

### Answer quality on SGLang 1.0.0

The targeted rerun covered 25 earlier disagreements and eight controls.
Each route answered the same 32 of 33 questions correctly when asked to
solve the problem before stating its answer. Grok, Muse and AGY CLIs also
graded fresh open-ended responses with the routes blinded. They judged
correctness and task completion without requiring identical wording.

| Route | Math correct | Python traces correct | Combined | Open-ended vs. stock block 8 |
|---|---:|---:|---:|---|
| Stock DFlash2 block 8 | 23/24 | 9/9 | 32/33 | Reference |
| AX GDN replay, block 8 | 23/24 | 9/9 | 32/33 | 8 ties |
| AX 32-node tree, draft block 16 | 23/24 | 9/9 | 32/33 | 7 ties, 1 AX win |

This test found no consistent quality regression on the sampled tasks. The
targeted sample does not establish general accuracy, and the open-ended set
is small. Replay has the strongest quality evidence here. These results do
not qualify `AX_QUALITY_PROFILE=verified` on SGLang 1.0.0.
[Quality report and judge reviews](../results/sglang_v1_quality_thor_2026-12-10/REPORT.md) · [Quality data](reports/data/2026-12-10-sglang-v1-thor/quality.json)

### Tree verification changes on Thor

We compared AX `194721900035` and `7b4cc9d625d6` on two independent
Thor servers running SGLang 1.0.0, Qwen3.8-27B NVFP4 and DFlash2. Each
client sent a new request as soon as its previous request finished.
The 32-node test used Triton attention and twelve pairs of fresh server
launches. With automatic attention selection, AX also selected Triton
and reduced the tree to 16 nodes from five active requests. We measured
that configuration in a separate series of eight launch pairs.

| Clients | 32 nodes, output tok/s | Change | Automatic sizing, output tok/s | Change |
|---|---:|---:|---:|---:|
| 1 | 41.56 → 41.87 | +0.75% | 41.54 → 41.94 | +0.98% |
| 2 | 68.22 → 71.33 | +4.56% | 67.90 → 71.20 | +4.86% |
| 4 | 115.94 → 122.39 | +5.56% | 111.67 → 117.89 | +5.57% |
| 8 | 162.81 → 175.45 | +7.77% | 165.47 → 172.62 | +4.31% |

Rates pool output and elapsed time. Percentages use the geometric mean
of paired ratios. Automatic sizing used 20 requests per concurrent pass
and the 32-node test used 40. Compare revisions within a series. At C8
with 32 nodes, p95 completion fell from 10.43 to 9.88 seconds and
686 of 960 nonstreaming outputs matched. In a separate fixed-group
comparison C8 throughput rose **6.17%**, with all 1,120 sequences and
verification counts matching across concurrency levels.

In 4,800 short C8 streams per build after those fixed groups, median time
to first token rose from 366 to 383 ms while p95 fell from 1,095 to
1,073 ms. The direction of the change depended on when requests arrived.
The [complete-answer study](../results/sglang_v1_tree_quality_thor_2026-12-14/REPORT.md)
found no consistent loss of numerical accuracy across restarts.

[GPU traces](../results/sglang_v1_tree_gpu_thor_2026-12-14/REPORT.md)
showed fewer synchronization points and shorter GDN operations.
The [Rust prefix index](../results/sglang_v1_radix_core_thor_2026-12-14/REPORT.md)
reduced CPU lookup time but changed throughput by less than 0.10%
in each fixed eight-request comparison. See the
[serving report and replication commands](../results/sglang_v1_tree_thor_2026-12-14/REPORT.md)
for workloads, latency distributions and limitations.

## Earlier serving studies

The per-family NVFP4 comparisons use 128 greedy tokens and report code / math /
chat separately. The Tendem comparison pools an interleaved stream of all three families. For 27B they are the later same-pod reruns with the
launch defaults used at the time: Humming on H200 with the tested package, FlashInfer GDN
prefill and the verify kernels on SM100, and GDN replay for the tree server's
chain rounds on SM120. The landing [README](../README.md#measured-throughput)
shows those tables. The "Serving retest" subsections below are the earlier
matched corpus (package 0.5.1 on B200, 0.4.0 on RTX PRO 6000). The 1,024-token
studies and the pooled ten-prompt sweeps use different budgets, so their
tok/s do not substitute for either set. Batched lattice trees (`AX_BTREE`)
are a separate 256-token study. The verified-profile parity tables are
historical SGLang 0.5.23 evidence, not qualification for 1.0.0.

## B200 · Qwen3.8-27B

### Tendem DFlash2

With the BF16 Tendem drafter, AX led the fastest stock engine by 37% at one client and 24% at four clients. [Full results and launch settings](../results/b200_h200_rtx5090_tendem/REPORT.md#b200-results)

### B200 tree server with replay chain rounds

Since 0.6.3 the tree server takes the SM100 launch defaults of the replay route: GDN prefill in place and
in the prefill graph (`AX_GDN_PREFILL_POOL`, `AX_GDN_PREFILL_GRAPH`), replay chain rounds
(`AX_GDN_CHAIN_REPLAY`, now accepted with `AX_CHAIN_ATTN`), and the ring verify kernels
(`AX_GDN_VERIFY_VIEWS`, `AX_GDN_VERIFY_CONV`). One B200 pod ran one to eight clients with stock vLLM
DFlash2 on the same pod (first sweep of every server dropped). Mean request time against vLLM, positive
is faster, code / math / chat:

| Lane | Servers | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock SGLang DFlash2 | 1 | −5.4 / −4.8 / −8.3% | −1.5 / −1.6 / −3.9% | +12.5 / +6.2 / +2.2% | +17.1 / +3.2 / −4.7% |
| AX GDN replay 8 | 5 | +14.8 / +22.0 / +14.2% | +33.4 / +37.9 / +27.2% | +61.1 / +59.6 / +49.1% | +54.8 / +62.9 / +51.3% |
| AX tree 32, 0.6.2 launch (snapshots, eager GDN prefill) | 1 | +12.8 / +12.0 / +5.7% | +12.4 / +12.9 / −2.1% | +23.7 / +19.8 / +15.0% | +32.4 / +21.0 / +11.5% |
| + GDN prefill pool and graph | 2 | +40.6 / +34.0 / +17.9% | +23.2 / +29.0 / +10.6% | +43.7 / +41.1 / +28.6% | +30.6 / +39.1 / +24.0% |
| + replay chain rounds | 2 | +40.9 / +34.2 / +17.8% | +30.5 / +36.5 / +21.8% | +57.9 / +56.3 / +44.6% | +49.8 / +56.2 / +44.5% |
| **AX tree 32, SM100 defaults (+ ring verify views and conv)** | 4 | **+45.6 / +39.5 / +21.7%** | **+36.4 / +41.7 / +26.9%** | **+61.2 / +60.4 / +45.9%** | **+54.4 / +59.7 / +46.8%** |
| SM100 defaults + `--prefill-attention-backend trtllm_mha` | 6 | +46.5 / +43.3 / +26.0% | +39.1 / +41.4 / +28.3% | +68.0 / +60.9 / +49.0% | +59.0 / +64.0 / +45.5% |

Output tok/s: vLLM 748.2 / 624.6 / 412.3 at one client and 2,080.3 / 2,190.7 / 1,449.6 at eight (four
servers); the tree server with the SM100 defaults 1,087.7 / 870.3 / 501.6 and 3,295.9 / 3,494.4 /
2,088.3; replay 8 858.7 / 761.3 / 470.7 and 3,087.0 / 3,434.8 / 2,128.8. Against replay 8 the tree
server is +26.7 / +14.4 / +6.6% at one client and within 3% from two to eight (it was 15-26% behind),
with one-client outputs unchanged on 24/24 prompts and a 35.4 GB peak against 45.5 GB.

vLLM's speed depends on the pod: this pod and the one of the next section measured about 750 tok/s on
code at one client, the pods of `results/b200_gdn_prefill_break` and of the 2026-11-28 rerun 832-838
with the same build and launch, while AX replay 8 measured the same here as there. Against the faster
pod's request times the tree server with the SM100 defaults is +30.8 / +26.0 / +12.0% at one client and
+14.3 / +23.5 / +18.4% at eight.
[B200 tree server report](../results/b200_tree_replay/REPORT.md)

### B200 prefill CUDA graphs

A later B200 pod ran the routes with prefill CUDA graphs and cute-dsl FP4 GEMMs, then stock vLLM
DFlash2 on the same pod. Output tok/s, code / math / chat:

| Route | Clients | Prefill graphs | Stock vLLM DFlash2 |
|---|---:|---:|---:|
| Stock DFlash2 width 8 | 1 | 490.3 / 428.3 / 286.6 | **750.8 / 627.5 / 417.3** |
| Stock DFlash2 width 8 | 8 | 1,534.7 / 1,510.2 / 1,012.7 | **2,034.3 / 2,179.9 / 1,531.6** |
| AX tree 32 | 1 | 654.7 / 565.2 / 360.7 | |
| AX tree 32 | 8 | 1,617.4 / 1,507.3 / 1,033.7 | |
| AX GDN replay 8 | 1 | 500.5 / 440.2 / 295.7 | |
| AX GDN replay 8 | 8 | 1,591.8 / 1,522.0 / 1,016.5 | |

The eager-prefill lanes of that run spread up to 48% between passes with cute-dsl and are not used as a
baseline. The tables below ran with eager prefills and CUTLASS.
[B200 prefill-graph report](../results/b200_prefill_graph/REPORT.md)

**2026-11-28 rerun with the current launch defaults** (one DFlash prefill admitted at a time at eight
slots, FlashInfer GDN prefill on SM100): tree 32 at one client 945.6 / 766.5 / 459.1 (+12.8 / +10.2 /
+1.7% against same-pod vLLM), GDN replay at eight clients 2,613.2 / 2,656.8 / 1,707.0 (−1.8 / −6.8 /
−6.2%). Change from the previous run on that pod (before the admission and FlashInfer GDN prefill
defaults), code / math / chat:

| Clients | AX tree 32 | AX GDN replay |
|---:|---:|---:|
| 1 | +10.1% / +4.8% / +1.6% | −0.8% / +6.0% / +4.0% |
| 8 | +8.5% / +23.0% / +14.7% | +8.1% / +17.2% / +16.5% |

FlashInfer prefill alone added 9–11% to replay at eight clients.
[Cross-engine rerun](../results/cross_engine_2026-11-28/REPORT.md#b200) ·
[GDN prefill report](../results/b200_gdn_prefill/REPORT.md)

### B200 GDN verify and prefill graph

Three later same-pod reruns of AX GDN replay 8 against stock vLLM DFlash2 (`trtllm_mha`, cute-dsl FP4,
8,192-token chunks, first sweep of every server dropped). Output tok/s, code / math / chat, with the
change against vLLM.

GDN verify tiles and projection views (now SM100 defaults), three vLLM servers:

| Clients | Previous defaults (n = 3) | + verify tiles + views (n = 4) | Stock vLLM DFlash2 (n = 3) |
|---:|---:|---:|---:|
| 1 | 706.3 / 636.8 / 397.3 (−14.5 / −5.6 / −8.8%) | 755.0 / 667.1 / 428.6 (−8.6 / −1.1 / −1.6%) | **826.2 / 674.3 / 435.5** |
| 8 | 2,540.0 / 2,705.6 / 1,570.3 (−5.5 / −6.7 / −7.2%) | **2,757.7** / 2,796.6 / **1,724.9** (+2.6 / −3.6 / +2.0%) | 2,688.8 / **2,901.2** / 1,691.4 |

Gated-DeltaNet prefill in the breakable prefill graph (now SM100 defaults), a fresh pod, five vLLM
servers, FlashInfer autotune off:

| Eight clients | n | tok/s | Against vLLM | First token p50 / p90 |
|---|---:|---:|---:|---:|
| Verify defaults | 7 | 2,832.1 / 2,884.3 / 1,788.8 | +8.6 / +2.7 / −1.9% | 0.063 / 0.074 s |
| + `AX_GDN_PREFILL_POOL` | 2 | 2,986.7 / 2,938.6 / 1,824.2 | +14.6 / +4.6 / +0.1% | 0.062 / 0.077 s |
| + POOL + `AX_GDN_PREFILL_GRAPH` | 3 | 2,909.1 / 3,096.5 / 1,920.6 | +11.6 / +10.3 / +5.4% | 0.043 / 0.068 s |
| + one-launch Q/K/V prepare (defaults) | 4 | **3,046.9 / 3,137.7 / 1,921.6** | +16.9 / +11.7 / +5.4% | **0.041 / 0.067 s** |
| Stock vLLM DFlash2 | 5 | 2,606.8 / 2,808.5 / 1,822.7 | | 0.079 / 0.102 s |

| One client | n | tok/s | Against vLLM |
|---|---:|---:|---:|
| Verify defaults | 7 | 771.6 / 689.1 / 439.7 | −8.9 / −0.4 / −2.0% |
| + POOL + GRAPH + prepare (defaults) | 4 | 827.4 / **736.4 / 459.7** | −2.3 / +6.4 / +2.4% |
| Stock vLLM DFlash2 | 5 | **846.6** / 691.9 / 448.8 | |

Host time per prefill step went from 23.2 ms (65 graph segments, 64 eager attention and Gated-DeltaNet
breaks) to 2.8 ms (17 segments, 16 attention breaks). All 24 one-client greedy outputs matched the
baseline at every step.

FlashInfer prefill between graph segments and the one-store verify conv (now SM100 defaults), another
fresh pod, five vLLM servers. Request time is the mean from send to last token:

| Eight clients | n | tok/s | Against vLLM | First token p50 / p90 | Request time |
|---|---:|---:|---:|---:|---:|
| Previous defaults (FlashInfer captured) | 3 | **3,088.7** / 3,192.8 / 1,961.9 | +16.8 / +15.5 / +10.0% | 0.042 / 0.065 s | 0.283 / 0.295 / 0.473 s |
| + FlashInfer between segments | 6 | 3,042.2 / 3,284.4 / 1,987.2 | +15.0 / +18.8 / +11.4% | 0.036 / 0.054 s | 0.266 / 0.278 / 0.448 s |
| + `AX_GDN_VERIFY_CONV`, every batch | 6 | 2,988.9 / 3,332.1 / 2,143.6 | +13.0 / +20.5 / +20.2% | 0.035 / 0.056 s | 0.264 / 0.277 / 0.436 s |
| + `AX_GDN_VERIFY_CONV`, four requests or more (defaults) | 6 | 2,899.5 / **3,304.1 / 2,170.8** | +9.6 / +19.5 / +21.7% | **0.035 / 0.056 s** | **0.265 / 0.280 / 0.429 s** |
| Stock vLLM DFlash2 | 5 | 2,644.6 / 2,764.4 / 1,783.5 | | 0.080 / 0.105 s | 0.299 / 0.340 / 0.519 s |

| One client | n | tok/s | Against vLLM |
|---|---:|---:|---:|
| Previous defaults | 3 | 813.8 / 722.8 / 451.2 | −2.2 / +4.6 / +0.7% |
| + FlashInfer between segments | 6 | **836.3 / 741.7 / 458.0** | +0.5 / +7.3 / +2.2% |
| + `AX_GDN_VERIFY_CONV`, every batch | 6 | 832.1 / 737.2 / 456.0 | −0.0 / +6.7 / +1.8% |
| + `AX_GDN_VERIFY_CONV`, four requests or more (defaults) | 6 | 835.3 / 740.7 / 457.6 | +0.3 / +7.2 / +2.1% |
| Stock vLLM DFlash2 | 5 | 832.5 / 691.2 / 448.1 | |

Eight-client code tok/s follows the last request of the sweep, which has two greedy continuations
(28 to 35 or 55 to 60 verify rounds) and finishes alone: sweeps read about 2,700 or 3,100 to 3,400
tok/s, and vLLM's about 2,400 or 2,900. The request time does not depend on it. All 24 one-client greedy
outputs matched the previous defaults on every server.
[GDN verify report](../results/b200_gdn_verify/REPORT.md) ·
[GDN prefill graph report](../results/b200_gdn_prefill_graph/REPORT.md) ·
[FlashInfer between segments and verify conv report](../results/b200_gdn_prefill_break/REPORT.md)

### Serving retest

Earlier matched corpus (package 0.5.1, eager prefills). The GDN verify and
prefill-graph section above is the current SM100 launch.

Each route ran two streamed passes with the same inputs and exactly 128
greedy output tokens per request. Each pass used eight prompts per
workload at one client and 24 at eight clients. Values are code / math /
chat output tok/s pooled over both passes. AX tree/chain used a 32-node
tree for one eligible request and a width-eight chain for grouped requests.

![B200 Qwen3.8-27B NVFP4 throughput at one and eight clients for stock AR, stock DFlash2, AX tree/chain, and AX GDN replay.](figures/b200-27b-nvfp4-serving-retest.svg)

| Clients | Stock AR | Stock DFlash2 | AX tree/chain | AX GDN replay |
|---:|---:|---:|---:|---:|
| 1 | 136.0 / 136.0 / 136.4 | 448.5 / 408.1 / 281.3 | **632.5** / **516.5** / **333.8** | 456.6 / 415.3 / 286.6 |
| 8 | 870.4 / 851.6 / 833.6 | 1,438.4 / 1,172.9 / 903.2 | 1,503.0 / 1,206.6 / 790.1 | **1,599.5** / **1,428.3** / **949.6** |

AX tree/chain led all three single-client workloads. Width-eight GDN
replay led all three at eight clients and lowered chat p95 request latency
from 1.41 to 1.34 s compared with stock DFlash2. An AR confirmation after
checkpoint staging reached 953.0 tok/s on eight-client chat, close to the
replay result.
[Per-pass throughput and output agreement](../results/blackwell_nvfp4_serving_retest/REPORT.md#b200-qwen38-27b-nvfp4)

### Earlier 1,024-token study

The 64-slot NVFP4 run used 64 prompts per family, greedy decoding and a
1,024-token output limit. Each result is the mean of two passes. Cells
show code / math / chat output tok/s.

![B200 NVFP4 throughput for stock DFlash2 block 8 and the add-on at concurrency 1 and 16.](figures/b200-27b-nvfp4-throughput.svg)

| Concurrency | Stock SGLang + DFlash2 block 8 | SGLang + ax-engine-sglang |
|---|---:|---:|
| 1 | 816 / 733 / 401 | 1,160 / 971 / 458 (tree 16) |
| 16 | 3,628 / 4,670 / 2,980 | 4,379.5 / 4,989 / 3,110 (chain 8) |

The add-on measured **1.14×–1.42×** stock DFlash2 at concurrency one
and **1.04×–1.21×** at concurrency 16. The 64-slot NVFP4 campaign
paired the stock and add-on speculative routes. The study also records
other concurrency levels, BF16 and TensorRT-LLM results.
[B200 dense-model study](decisions/2026-11-16-dual-attention-backend.md)

### Experimental recurrent GDN replay

On one B200, the benchmark overlay kept SGLang's recurrent DFlash2
verification and replayed each accepted prefix into the FP32 state. The
reverse-order run measured width-8 DFlash2 at concurrency 16 with 32
request slots, 64 greedy NVFP4 chat prompts and a 1,024-token output limit.

![B200 NVFP4 chat at concurrency 16. Stock DFlash2 reached 2,685.6 output tok/s and the recurrent GDN replay overlay reached 2,957.3 output tok/s.](figures/b200-dflash2-recurrent-replay-throughput.svg)

| DFlash2 configuration | Output tok/s | Median decode tok/s per request | Median time to first token |
|---|---:|---:|---:|
| Stock GDN snapshots | 2,685.6 | 190.2 | 130 ms |
| Recurrent GDN replay overlay | 2,957.3 | 210.5 | 129 ms |

Replay raised aggregate throughput by **10.1%**. A separate 256-token
check matched all **64 of 64** stock greedy sequences.
[Benchmark data and reproduction](decisions/2026-11-16-dual-attention-backend.md#recurrent-verification-with-accepted-prefix-replay-2026-11-20)

### Four B200s, one server per GPU

2026-11-29, one instance with four B200s. Each GPU ran one engine. This is
not a tensor-parallel server. Every batch used the same 64 prompts
(`Write one factual sentence about the integer {i} and whether it is prime.`),
exactly 128 greedy tokens, and seed 42. Throughput is 8,192 output tokens
divided by batch wall time. These rates are not code / math / chat cells
and do not substitute for the tables above.

The principal comparison is Qwen3.8-Flash-Next NVFP4, MTP3 (three steps,
four draft tokens), 64 slots, the QSA pending-ring fix on AX, and the
native `flashinfer_trtllm` MoE backend. Stock and AX are the mean of three
already-warm batches. vLLM is the mean of two. The AX source was 5d19115
plus f9bdd81.

![Four B200s, one server each: Qwen3.8-Flash-Next NVFP4 MTP3 at 32 and 64 clients for stock SGLang, stock vLLM, and AX.](figures/b200x4-flash-next-nvfp4-throughput.svg)

| Clients | Stock SGLang | AX Engine | vLLM | AX vs stock | AX vs vLLM |
|---:|---:|---:|---:|---:|---:|
| 32 | 2,474.30 | **2,682.64** | 1,971.94 | +8.42% | +36.04% |
| 64 | 4,381.39 | **4,527.86** | 3,292.33 | +3.34% | +37.53% |

A separate four-run confirmation averaged 2,661.26 for AX against 2,768.39
for stock at 32 clients (−3.87%) and 4,612.09 against 4,606.06 at 64
(+0.13%). Individual runs crossed in both directions. MTP4, MTP2, and
`flashinfer_cutedsl` were tried and left out of this table.

The earlier 27B NVFP4 pass on the same instance:

| Clients | Stock SGLang | AX Engine | vLLM |
|---:|---:|---:|---:|
| 32 | 2,971.18 | **4,051.84** | 3,691.07 |
| 64 | 4,204.16 | **5,055.47** | 4,880.84 |

The 64-client stock and AX cells are the mean of the three warmed runs
listed in the report (stock 4,225.38 / 4,032.97 / 4,354.14, AX 4,980.17 /
5,260.27 / 4,925.96). The vLLM cell is that report's fastest single run,
not a mean of the same shape.
[Run lists, variance, and rejected trials](../results/b200_nvfp4_high_concurrency/REPORT.md)

### AX Draft and compact MTP readout

Independent AX Draft serving on one B200 stayed below DFlash2 on the
recorded workloads. The widest later check, two-row drafts after expanded
training, reached 838.81 tok/s at eight clients against 1,336.81 for
DFlash2 and 884.85 for direct greedy. The fitted 49,152-row head was timed
only as a readout: 0.110 ms against 0.374–0.375 ms for the full projection
on the same hidden states, over 2,660 teacher positions. End-to-end
throughput for that fitted checkpoint was not measured.
[AX Draft report](../results/ax_draft_b200/REPORT.md)

## RTX PRO 6000 · Qwen3.8-27B NVFP4

### Tendem DFlash2

The Tendem study compares stock SGLang 0.5.23, vLLM 0.34.0, TensorRT-LLM 1.4.0rc3 and AX with a common NVFP4 target. Each server receives 128-token greedy requests from the same code, math and chat prompt set. Throughput includes prefill and HTTP overhead. With the BF16 drafter, AX and vLLM measured 47.84 vs 46.51 output tok/s at one client and 122.53 vs 106.49 at four, pooled across two launches per engine. The one-client ranking changed on the repeat. With the mixed NVFP4 drafter, AX measured 50.45 and 127.68. [Measurements, compatibility and launch settings](../results/rtx_pro_6000_tendem/REPORT.md)

For an AX tree search, record lattices with `AX_LATTICE_TRACE`, run `benchmarks/sglang/tune_tree_optuna.py` with the deployed reference temperature, then benchmark promising configurations on disjoint prompts. The trace estimates accepted tokens per round. Serving measurements capture the cost of each round and how it changes with concurrency. [Optuna study](../results/rtx_pro_6000_tendem/REPORT.md#optuna-and-validation)

### Serving retest

Earlier matched corpus. Package version at measurement was 0.4.0; the later
B200 retest used 0.5.1 on the same prompt corpus. The tree-server section
below is the current SM120 launch.

Two passes per route used 128 greedy output tokens. Cells are code / math /
chat output tok/s. The add-on used a 32-node tree for one eligible request
and a width-eight chain for grouped requests.

![RTX PRO 6000 Qwen3.8-27B BF16 and NVFP4 throughput at concurrency eight by workload and serving route.](figures/rtx-pro-6000-27b-retest-throughput.svg)

#### BF16

![RTX PRO 6000 Qwen3.8-27B BF16 throughput at one and eight clients for stock AR, stock DFlash2, TensorRT-LLM DFlash2, stock vLLM DFlash2, and the AX tree or chain.](figures/rtx-pro-6000-27b-bf16-retest.svg)

| Clients | Stock AR | Stock DFlash2 | TensorRT-LLM DFlash2 | Stock vLLM DFlash2 | AX tree / chain |
|---:|---:|---:|---:|---:|---:|
| 1 | 27.1 / 27.2 / 27.2 | 132.0 / 120.9 / 70.5 | 133.1 / 119.3 / 73.8 | 135.3 / 120.6 / 73.7 | **184.3** / **163.2** / **94.1** |
| 8 | 199.4 / 200.5 / 202.4 | 487.5 / 567.6 / 333.7 | **529.5** / **720.6** / **402.4** | 520.8 / 664.0 / 382.0 | 510.8 / 572.0 / 335.1 |

#### NVFP4

These SGLang lanes ran with eager prefills (`--disable-prefill-cuda-graph`) and CUTLASS FP4 GEMMs; the
[same-pod rerun with prefill graphs](#rtx-pro-6000-prefill-cuda-graphs) supersedes them.

![RTX PRO 6000 Qwen3.8-27B NVFP4 throughput at one and eight clients for stock AR, stock DFlash2, TensorRT-LLM DFlash2, stock vLLM DFlash2, the AX tree or chain, and AX GDN replay.](figures/rtx-pro-6000-27b-nvfp4-retest.svg)

| Clients | Stock AR | Stock DFlash2 | TensorRT-LLM DFlash2 | Stock vLLM DFlash2 | AX tree / chain | AX GDN replay |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 54.2 / 54.1 / 54.4 | 229.3 / 188.5 / 125.2 | 246.0 / 210.3 / 128.9 | 279.8 / 266.4 / **154.5** | **324.7** / **270.9** / 152.2 | 235.8 / 195.2 / 128.9 |
| 8 | 376.0 / 377.3 / 367.0 | 819.2 / 760.5 / 505.3 | 878.7 / **1,178.0** / 605.3 | **1,002.3** / 980.1 / **704.0** | 907.7 / 823.3 / 487.0 | 996.8 / 898.1 / 580.8 |

At eight clients, NVFP4 GDN replay raised chat from 505.3 to 580.8 tok/s
over stock SGLang DFlash2 and matched it on 48 of 48 greedy chat outputs.
A reverse-order run measured 560.5 against 503.9 tok/s and matched 38 of
48.

Stock vLLM ran later on the same GPU with the same token IDs, 128 output
tokens and pass order. The AX tree still led code and math at one client.
vLLM's DFlash2 led every workload at eight clients on both checkpoints,
and chat at one client on NVFP4. Its proposer accepted 5.8–6.5 tokens per
verify on code and math, and about 3.1–3.3 on chat. Stock vLLM refuses
Flash Next with DFlash2: "Qwen4Exp speculative decoding supports only its
native MTP checkpoint and linear n-gram proposers". TensorRT-LLM 1.4.0rc3
AR ran within 1.5% of stock AR at one client; at eight clients it was
14% slower on NVFP4 and 2% faster on BF16. Its DFlash2 drafter needs
FlashAttention 2 on SM120; with an SM120 build installed, TensorRT-LLM
DFlash2 led every BF16 workload at eight clients (529.5 / 720.6 / 402.4)
and NVFP4 math (1,178.0). The AX tree still led BF16 and NVFP4 code and
math at one client.
[Latency, checkpoints, and output agreement](../results/rtx_pro_6000_retest/REPORT.md) · [Stock vLLM setup](../results/cross_engine_2026-11-25/REPORT.md#rtx-pro-6000-qwen38-27b-and-flash-next-dflash2)

### Earlier pooled speed sweep

All lanes used SGLang 0.5.23, a fixed 128-token greedy output, FlashInfer
attention and FlashInfer CUTLASS NVFP4 GEMM. The tests used the same frozen
prompts and include prefill and local HTTP overhead. The table pools two
passes by dividing total output tokens by total wall time. Rates are pooled
across families, so they are lower than the per-workload retest above.
NVFP4 describes the target checkpoint. The DFlash2 drafter was BF16.

![RTX PRO 6000 throughput by serving route and concurrency. Both panels use the same output token rate scale.](figures/rtx-27b-nvfp4-throughput.svg)

| Concurrency and requests per pass | Stock SGLang AR | Stock SGLang + DFlash2 | SGLang + ax-engine-sglang |
|---|---:|---:|---:|
| 1, 10 requests | 54.41 | 124.50 (block 8) | 156.87 (tree 64) |
| 8, 40 requests | 388.29 | 489.86 (block 8) | 484.78 (tree 32, chain width 8) |

Tree 64 delivered **2.88×** AR and **1.26×** stock DFlash2 at concurrency
one. Median request latency was 2.379 s for AR, 1.003 s for stock DFlash2
and 0.818 s for tree 64. At concurrency eight, stock DFlash2 and the add-on
exchanged the lead across the two passes. Their pooled rates were within
about 1%. [Full RTX sweep, per-pass rates and launch commands](../results/rtx_27b_nvfp4_speed/REPORT.md)

### RTX speed and parity profiles

The tables in this subsection record the steps that produced the
SGLang 0.5.23 verified profile. The profile itself is under
[Verified profile gate](#verified-profile-gate). The speed sweep ran with
verification parity disabled. Tree 64 matched
packed AR on one of ten complete 128-token sequences in each pass. A
separate verification run used a 32-token output budget and AR configured
with the same parity numerics as the speculative lanes. Tree and chain
each matched that reference on all ten prompts. The independent AR and
DFlash2 cohorts passed all 28 checks in the recorded sampling comparison.
Parity AR reached 47.93 tok/s, parity chain 21.68 tok/s and parity tree
14.65 tok/s on that shorter workload. [Parity protocol and results](reports/2026-11-19-rtx-nvfp4-parity.md)

That first profile ran each target projection once per candidate. The current
profile pads AR decode and verification to groups of 16 projection rows. On
the same ten inputs, tree and chain again matched the AR reference on all ten
prompts and the sampling comparison passed all 28 checks.

| RTX PRO 6000 parity profile, 32-token budget, concurrency one | Output tok/s | Relative to AR |
|---|---:|---:|
| Parity AR | 46.34 | 1.00× |
| Parity DFlash2 tree, 16 nodes | 86.77 | 1.87× |
| Parity DFlash2 chain, width 8 | 88.24 | 1.90× |

With a 128-token budget, tree and chain matched AR on all ten complete
sequences. Tree reached 123.64 tok/s and chain 122.88 tok/s against 49.09
tok/s for parity AR.
[Row group measurements and limits](reports/2026-11-20-rtx-nvfp4-parity-row-groups.md)

Row groups matched only with one request in flight: at concurrency eight, 20
or 21 of 30 outputs equalled the same request alone. The profile now runs FP8
projections on a path that gave a row the same bits at every row count.

| RTX PRO 6000 parity profile, eight slots, 128-token budget | Equal to alone at C8 | Alone tok/s | C8 tok/s |
|---|---:|---:|---:|
| Parity AR | 30/30 | 48.84 | 237.80 |
| Parity DFlash2 tree, 16 nodes | 30/30 | 112.33 | 384.84 |
| Parity DFlash2 chain, width 8 | 30/30 | 118.02 | 401.66 |
| Parity DFlash2 tree, 16 nodes, former 16-row groups | 21/30 | 111.44 | 240.68 |

Tree 64 also matched AR on all ten inputs, at 71.16 tok/s alone with two slots.
[Invariant GEMM measurements and limits](reports/2026-11-20-rtx-nvfp4-parity-invariant-gemm.md)

GDN verification then moved from one decode call per candidate to one launch
per layer, with the same bits. On a second pod, with prefill graphs and
FlashInfer autotune enabled, every lane below equalled the reference AR on all
ten inputs and its own alone outputs on 30/30 requests at concurrency eight.

| RTX PRO 6000 parity profile, 128-token budget | Alone tok/s | C8 tok/s |
|---|---:|---:|
| Parity AR | 51.19 | 268.70 |
| Parity DFlash2 tree, 16 nodes | 160.70 | 570.58 |
| Parity DFlash2 tree, 32 nodes | 160.21 | 559.08 |
| Parity DFlash2 chain, width 8 | 140.74 | 575.09 |
| Parity DFlash2 tree, 64 nodes, two slots | 140.44 | 248.27 |

[One-launch GDN measurements and limits](reports/2026-11-20-rtx-nvfp4-parity-gdn-one-launch.md)

Those runs stopped at end-of-sequence. With exactly 128 tokens per request,
FlashInfer autotune changed one or two of ten outputs at concurrency eight, so
the parity defaults now disable it and keep prefill graphs on. Every lane below
equalled parity AR on all ten inputs and its own alone outputs at concurrency
eight. Tree 64 runs with eight slots through the capped snapshot buffer.

| RTX PRO 6000, parity defaults, exactly 128 tokens | C1 tok/s | C8 tok/s |
|---|---:|---:|
| Parity AR | 51.79 | 226.78 |
| Parity DFlash2 tree, 16 nodes | 118.09 | 493.03 |
| Parity DFlash2 tree, 32 nodes | 120.05 | 520.60 |
| Parity DFlash2 chain, width 8 | 109.76 | 507.35 |
| Parity DFlash2 tree, 64 nodes, `AX_SSM_POSITIONS=8` | 102.34 | 508.50 |

On the same pod with the speed sweep's flags, speed-profile tree 16 reached
126.59 and 449.86 tok/s and parity tree 16 112.70 and 387.57 tok/s.
[Fixed-length comparison and profile](reports/2026-11-20-rtx-nvfp4-parity-forced-128.md)

A narrower GDN value tile then gave GDN verification four times the programs
with the same bits. Parity tree 16 reached 128.53 tok/s at C1, tree 32 131.58,
chain 8 115.43 and tree 64 114.10; AR stayed at 51.82 with the same outputs.
[Value tile measurements](reports/2026-11-20-rtx-nvfp4-parity-forced-128.md#narrower-gdn-value-tile)

### Verified profile gate

On SGLang 0.5.23, `AX_QUALITY_PROFILE=verified` was launched by itself on an
RTX PRO 6000 with eight slots, so the launcher derived the parity settings
(prefill chunk 4,096, no prefill graphs, radix cache and autotune off). Each lane sent the ten
frozen prompts repeatedly; every sequence was compared with AR alone.

| RTX PRO 6000, verified profile, eight slots | Equal to AR, 128 tokens | Equal to AR, 1,024 tokens | C1 tok/s | C8 tok/s, 128 / 1,024 tokens |
|---|---:|---:|---:|---:|
| AR | 1,000 of 1,000 | 120 of 120 | 52–54 | 362 / 356 |
| DFlash2 chain, width 8 | 1,000 of 1,000 | 120 of 120 | 109–113 | 489 / 561 |
| DFlash2 tree, 16 nodes | 1,000 of 1,000 | 116 of 120 | 126–132 | 499 / 592 |

The tree lane's four unequal sequences came from two prompts in two serialized
passes. The first differences were at output tokens 330 and 493, counted from
one. Chain rounds with two or more requests matched. The sequences are ten
distinct prompts repeated at concurrency 1, 2 and 8.

### DFlash2 hot-path follow-up

The verified width-eight chain matched all 40 1,024-token sequences in
the follow-up and delivered 2.05× AR throughput at C1 and 1.81× at C2 and
C8. The serialized tree probe reproduced both divergences and measured
reversed token rankings on the shared decoded prefixes.

Native accepted-prefix replay improved warmed chat throughput by 16–18%
at C8 and 26–27% at C16 in both launch orders, on 64 held-out prompts and
512 output tokens per request. P95 latency fell from 9.91–9.98 s to
7.74–8.43 s at C16. The stress test recorded 12 confirmed cancellations
and zero errors. The median C16 target-verify GPU span fell from 33.5 ms
to 23.4 ms, with draft KV append near 0.36 ms in both lanes.
[Throughput, token scores, and Nsight attribution](../results/rtx_pro_6000_hotpath_validation/REPORT.md)

### FP8 tactic serving comparison

The RTX PRO 6000 ran both launch orders at concurrency eight. Each timed
pass used 64 held-out UltraChat prompts and 512 greedy output tokens per
request. Both lanes used width-eight DFlash2 and GDN replay.

![RTX PRO 6000 Qwen3.8-27B NVFP4 throughput with both FP8 tactic policies at concurrency eight.](figures/rtx-pro-6000-27b-fp8-verify-throughput.svg)

| First lane | Default (output tok/s) | Candidate (output tok/s) | Change | Default → candidate p95 (s) | Exact outputs |
|---|---:|---:|---:|---:|---:|
| Default | 699.74 | 718.01 | +2.61% | 7.16 → 7.13 | 57/64 |
| Candidate | 710.20 | 724.04 | +1.95% | 6.96 → 7.09 | 57/64 |

The 64-row GDN QKVZ tactic reduced its projection time by 4.55% on
captured operands. The attention QKV tactic was within 0.1% of the native
tactic. In serving, both modes repeated their own 64 outputs across
launch orders. Seven outputs differed between modes in each order.
[RTX PRO 6000 projection audit and graph coverage](../results/fp8_verify_tactics/REPORT.md#rtx-pro-6000-live-qwen38-27b-nvfp4) · [RTX 5090 serving measurements](#fp8-verification-tactics-at-c8)

### Chain width by batch size

On the speed profile (no exact-output claim) the better fixed chain width
depends on how many requests run. The first comparison used the ten frozen
prompts; because the generated text differs between lanes without the verified
profile, it was repeated on 200 distinct prompts (256 output tokens, radix cache
off, two sweeps; concurrency two uses the second sweep, after a slow first pass).
Output tok/s against fixed width 16, RTX PRO 6000:

| Lane | C2 | C3 | C4 | C8 |
|---|---:|---:|---:|---:|
| width 8 | −3.9% | −0.8% | +3.1% | +9.0% |
| `AX_CHAIN_WIDTH_BY_BATCH="1:16,4:8"` | +0.1% | +0.7% | +3.0% | +9.3% |
| `AX_CHAIN_WIDTH_BY_BATCH="1:16,3:8"` | +0.1% | −1.8% | +3.9% | +8.9% |

Width 16 reached 347.9, 470.7, 570.9 and 792.6 tok/s. `1:16,4:8` was within 1%
of the better fixed width at every concurrency in this fixed-concurrency
sweep. Switching widths twice every 32 rounds cost nothing measurable.
The adaptive policy
(`AX_POLICY_MODE=adaptive`) was 2.3% below width 16 at concurrency two and 0.6%
below width 8 at eight on another pod, so it stays experimental and off by
default.
[Gate, width comparisons and limits](reports/2026-11-21-verified-profile-gate.md)

On 200 held-out prompts submitted in waves of 1, 2, 4, and 8 clients,
fixed width 8 led at 445.6 tok/s, followed by `1:16,4:8` at 434.0 and fixed
width 16 at 411.9. The table switched widths at four live requests.
[Mixed-wave throughput and latency](../results/rtx_pro_6000_hotpath_validation/REPORT.md#mixed-request-waves)

### Batched lattice trees

Experimental and off by default. The study below gave each of two to four
greedy requests its own 16-node DFlash2 lattice tree in one target pass.
The fused kernels now also run 32- and 64-node trees, including inside a
tree server whose chain rounds use GDN replay, so one launch can keep the
32-node tree for a single request and for a batch of 2–8. The run used 200
prompts and 256 output tokens.
`AX_TREE_TEMP=1.55` is the tree shape found by offline Optuna tuning.
Output tok/s:

![RTX PRO 6000 batched lattice trees at one, two and four requests. Batched trees gain 17% at C2 and 26% at C4 over chain rounds, and the tree temperature adds about 3%.](figures/rtx-pro-6000-27b-batched-trees.svg)

| Route | C1 | C2 | C4 |
|---|---:|---:|---:|
| Tree 16, chain rounds above one request | 235.1 | 336.6 | 536.8 |
| Batched trees (`AX_BTREE=4`) | 235.3 | 395.1 | 678.8 |
| Batched trees + `AX_TREE_TEMP=1.55` | **244.1** | **407.7** | **689.0** |

With SGLang's native GDN kernels the batched trees gained 0–2%.
[Benchmark report](../results/rtx_pro_6000_tree_width/REPORT.md)

### RTX PRO 6000 NVFP4 GEMM backend

SGLang 0.5.23 resolves `--fp4-gemm-backend auto` to FlashInfer CUTLASS on SM120. FlashInfer cute-dsl
ran the 27B MLP GEMMs 23-37% faster at 8-64 rows and 1% slower at 128. Served on another RTX PRO 6000
pod with the backends alternating route by route (128 tokens, code / math / chat):

| Route | Clients | CUTLASS | cute-dsl |
|---|---:|---:|---:|
| AX tree 32 | 1 | 292.0 / 250.8 / 154.0 | **310.1 / 267.3 / 164.6** |
| AX tree 32 | 8 | 789.1 / 665.5 / 443.3 | **822.1 / 745.1 / 455.5** |
| AX GDN replay 8 | 1 | 216.4 / 180.0 / 121.8 | **249.8 / 208.9 / 143.6** |
| AX GDN replay 8 | 8 | 862.7 / **772.6** / 520.2 | **896.8** / 748.3 / **546.0** |
| Stock DFlash2 width 8 | 1 | 203.0 / 167.6 / 114.2 | **238.0 / 199.3 / 135.7** |
| Stock DFlash2 width 8 | 8 | 738.0 / 659.2 / 441.0 | **819.3 / 722.5 / 482.0** |

Eight-client cells are the second sweep: cute-dsl compiles kernels the first time it meets a shape,
and the first server's first eight-client pass ran with a 3.85 s worst first-token time. Greedy
outputs matched across the backends on 24/24 one-client requests per route. The plugin now selects
cute-dsl for dense NVFP4 targets on SM12x unless the backend is set or parity is requested.
[FP4 backend report](../results/rtx_pro_6000_fp4_backend/REPORT.md)

### RTX PRO 6000 prefill CUDA graphs

The SGLang lanes above (and the 27B lanes on other GPUs) ran with `--disable-prefill-cuda-graph`. A
later RTX PRO 6000 Workstation Edition pod alternated eager and prefill-graph servers route by route,
two servers per lane, with cute-dsl GEMMs, then ran stock vLLM DFlash2 (7 speculative tokens) on the
same workload. Cells pool every sweep except the first sweep of each lane's first server, where kernels
compile:

| Route | Clients | Eager prefill | Prefill graphs | Stock vLLM DFlash2 |
|---|---:|---:|---:|---:|
| Stock DFlash2 width 8 | 1 | 299.8 / 248.5 / 165.6 | 337.5 / 273.6 / 177.9 | 317.2 / 292.0 / 182.9 |
| Stock DFlash2 width 8 | 8 | 1,080.9 / 977.7 / 624.4 | 1,310.4 / 1,226.2 / 725.7 | 1,144.9 / 1,157.5 / 775.5 |
| AX tree 32 | 1 | 401.2 / 340.1 / 204.8 | **464.8 / 389.5 / 222.0** | |
| AX tree 32 | 8 | 1,097.4 / 980.7 / 602.7 | 1,349.4 / 1,281.5 / 714.5 | |
| AX GDN replay 8 | 1 | 311.8 / 257.3 / 172.3 | 349.9 / 284.6 / 184.8 | |
| AX GDN replay 8 | 8 | 1,130.4 / 1,038.0 / 699.7 | **1,464.4 / 1,389.7 / 835.2** | |

Tokens per verify were unchanged and first-token time halved (0.084-0.088 → 0.038-0.041 s at one
client, 0.165-0.170 → 0.071-0.079 s at eight). With eager prefill every SGLang route trailed vLLM on
math and chat at eight clients; with prefill graphs replay led all three workloads there. Greedy outputs
matched across the modes on 72/72 one-client requests of stock and replay and 69/72 of the tree. The
27B harnesses now keep prefill graphs for speed lanes.
[Prefill-graph report](../results/rtx_pro_6000_prefill_graph/REPORT.md)

### RTX PRO 6000 tree server with replay chain rounds

A tree server kept one Gated-DeltaNet state snapshot per chain position and slot for its chain rounds
(10.1 GB at eight slots). With `AX_GDN_CHAIN_REPLAY=1` its chain rounds write SGLang's ReplaySSM ring
and fold the accepted prefix instead; tree rounds are unchanged. Another RTX PRO 6000 Workstation
Edition pod pooled three to eight servers per lane (first sweep of each dropped) with stock vLLM
DFlash2 on the same pod. Output tok/s, code / math / chat:

| Lane | Servers | 1 client | 8 clients | 8 clients against vLLM |
|---|---:|---:|---:|---:|
| Stock vLLM DFlash2 | 6 | 293.9 / 281.8 / 170.8 | 1,002.6 / 907.4 / 702.7 | |
| Stock SGLang DFlash2 | 3 | 317.8 / 257.6 / 168.4 | 1,160.4 / 1,105.6 / 666.3 | +15.7 / +21.8 / −5.2% |
| AX tree 32, state snapshots | 6 | 432.1 / 363.5 / 209.6 | 1,189.5 / 1,201.2 / 706.7 | +18.6 / +32.4 / +0.6% |
| AX tree 32, replay chain rounds (SM120 defaults) | 8 | **436.1 / 366.6 / 211.5** | **1,403.7 / 1,340.6 / 826.2** | +40.0 / +47.7 / +17.6% |
| AX GDN replay 8, SGLang verify kernels | 4 | 328.7 / 267.0 / 174.5 | 1,382.9 / 1,285.1 / 783.2 | +37.9 / +41.6 / +11.5% |
| AX GDN replay 8 (SM120 defaults) | 8 | 335.8 / 272.8 / 178.9 | 1,350.0 / 1,291.3 / 802.3 | +34.6 / +42.3 / +14.2% |

Mean request time of the tree server at eight clients was 607.0 / 692.9 / 1,129.6 ms, 33.2 / 35.3 /
15.3% below vLLM (908.7 / 1,071.3 / 1,333.0 ms). Against the snapshot tree (699.4 / 782.5 / 1,325.8 ms)
it fell 13.2 / 11.5 / 14.8%. Eight-client tok/s of a sweep depends on
when its last request ends, so compare lanes on request time: the replay route's code cell ranged
1,184–1,446 tok/s between its eight servers. One-client greedy outputs matched
the snapshot tree on 24/24 prompts on all eight servers, and peak GPU memory fell from 42,110 to
31,954 MiB. The SM120 defaults also turn on `AX_GDN_VERIFY_TILES`, `AX_GDN_VERIFY_VIEWS` and
`AX_GDN_VERIFY_CONV` for replay launches. FlashInfer GDN prefill with the pool and graph settings
changed one-client outputs (6/24 equal) and cost the tree 4.0% on math and 4.9% on chat at one client,
so those stay SM100-only.
[Tree replay report](../results/rtx_pro_6000_tree_replay/REPORT.md)

### RTX PRO 6000 batched trees with replay

Since 0.6.3 a tree server whose chain rounds use replay also gives two to eight grouped greedy requests
one 32-node tree each in one target pass (`AX_BTREE = min(8, --max-running-requests)`, an SM120 launch
default). Another RTX PRO 6000 pod, without vLLM and about 9% slower than the pod above, alternated the
launches (eight slots, first sweep of each server dropped). Mean request time against the tree server
with chain rounds, positive is faster, code / math / chat:

| Lane | Servers | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| **Batched trees for 2..8 (SM120 defaults)** | 4 | +0.5 / +0.2 / −0.0% | **+28.0 / +19.3 / +13.0%** | **+19.8 / +14.9 / +3.2%** | +3.4 / +4.8 / −0.9% |
| Batched trees for 2..4 | 3 | +0.5 / +0.7 / +0.2% | +28.1 / +18.2 / +13.3% | +19.9 / +13.3 / +2.9% | −2.1 / −1.3 / +1.3% |
| 16-node trees, batched for 2..8 | 2 | −0.9 / −6.4 / −1.8% | +25.2 / +8.6 / +7.8% | +37.1 / +16.4 / +9.8% | +9.0 / +4.3 / +0.3% |
| Batched trees for 2..4, state snapshots | 1 | −0.6 / −0.7 / −0.8% | +25.9 / +15.9 / +11.5% | +19.5 / +15.1 / +1.5% | −16.6 / −16.3 / −16.8% |
| AX GDN replay 8 | 1 | −21.5 / −24.1 / −13.8% | +1.9 / −1.1 / +2.5% | +3.7 / −1.1 / −0.8% | −2.1 / +0.9 / −0.8% |
| Stock SGLang DFlash2 | 1 | −27.6 / −30.1 / −21.1% | −7.7 / −10.1 / −7.4% | −7.5 / −13.5 / −12.7% | −19.7 / −19.5 / −16.3% |

The default launch served 397.6 / 332.5 / 191.5 tok/s at one client, 589.4 / 531.9 / 294.1 at two,
900.6 / 841.8 / 458.7 at four and 1,311.0 / 1,335.6 / 713.4 at eight. One-client outputs equalled the
chain-round server's on 24/24 prompts, and peak memory rose from 31,953 to 32,701 MiB. With state
snapshots the batched launch used 42,455 MiB. 16-node trees were the better batch tree from four
clients and the worse one below, so the SM120 tree server with replay chain rounds now defaults to
`AX_BTREE_NODES_BY_BATCH=2:32,4:16` on launches with 32-node trees and four or more slots: batches of
two and three keep 32-node trees, batches of four or more take 16-node trees, and greedy outputs from
four requests differ from the fixed 32-node launch's (`AX_BTREE_NODES_BY_BATCH=0` keeps 32 nodes
everywhere). A [four-slot RTX 5090 retest](../results/sm120_qwen4_launch_defaults/REPORT.md#qwen38-27b-batched-trees-on-the-rtx-5090)
directly measured the table against fixed 32 nodes. At four clients, mean code request time fell
3.6% and 5.4%, math 0.1% and 2.6%, and chat 2.7% and 2.6% across the two launches. A 2,000-request
stress with cancellations completed with 0 errors.
[SM120 batched trees](../results/sm120_batched_trees/REPORT.md)

## Qwen4-35B-A3B NVFP4 across engines

### B200 · matched native MTP3

Stock SGLang, the AX native MTP3 profile and stock vLLM used the same
checkpoint and native MTP head, 24 fixed prompts and 128 greedy output
tokens per request. Rates are medians of the two streamed passes per
client count. TTFT is measured at the first output-token event.

| Native MTP3 route | C1 tok/s | C4 tok/s | C1 p95 TTFT (ms) | C4 p95 TTFT (ms) |
|---|---:|---:|---:|---:|
| Stock SGLang MTP3 | 454.76 | 1,110.43 | 61.9 | 109.1 |
| AX native MTP3 profile (dev) | 461.22 | 1,118.33 | 55.3 | 105.2 |
| Stock vLLM MTP3 | 567.53 | 1,248.06 | 39.0 | 92.6 |

![B200 Qwen4-35B-A3B NVFP4 throughput with native MTP3.](figures/b200-qwen4-mtp3-throughput.svg)

![B200 Qwen4-35B-A3B NVFP4 p95 first-token latency with native MTP3.](figures/b200-qwen4-mtp3-ttft.svg)

vLLM had the highest throughput and lowest p95 TTFT at both client counts.
AX uses SGLang's native MTP worker, so the small AX versus stock difference
is not evidence of a new acceleration. No matched H200 result is available.
[Runtime revisions and reproduction](../results/qwen4_b200_mtp3/REPORT.md)

### B200 and H200 · v0.8.3

#### DFlash2

The release retest uses 24 matched prompts, 128 greedy output tokens
per request, and two passes each at C1 and C4. Each AX/stock SGLang pair
uses the same width-four DFlash2 drafter and resolved server arguments.
vLLM has no result on either GPU because the tested Qwen4 build does
not support the external DFlash2 drafter.

![Qwen4-35B-A3B NVFP4 DFlash2 throughput on B200 and H200 for stock SGLang and AX Engine, with no result for vLLM.](figures/b200-h200-qwen4-v083-cross-engine.svg)

At C4, AX and stock SGLang reached 871.4 and 882.6 output tok/s on B200,
and 862.9 and 849.8 on H200. On H200, their throughput pass ranges
overlapped, and AX's C4 p95 time to first token was 159.9 ms compared with
119.9 ms for stock. The benchmark does not establish exact-output parity
or a general speed advantage for AX.
[Tables, token checks, and pinned runtimes](../results/qwen4_b200_h200_v083/REPORT.md)

#### Historical MTP3 reference

Only vLLM MTP3 was measured in the v0.8.3 study. Stock SGLang and AX Engine
have no MTP3 result for those runs. [Historical MTP3 results](../results/qwen4_b200_h200_v083/REPORT.md#mtp3-results)

### Earlier RTX 5090 and RTX PRO 6000 comparison

These workstation runs used earlier AX revisions and configurations. The
[RTX 5090 current-main retest](#qwen4-dflash2-current-main-retest)
compares the newer launch defaults with the matched stock SGLang route.

Each throughput cell lists the first launch and the restart in that order.
AX change is `100 × (AX tok/s ÷ stock tok/s − 1)`, calculated separately
for each launch. Each timed pass served 24 short prompts with 128 greedy
output tokens per request. Throughput includes prefill and HTTP streaming.

| GPU | Clients | Stock route | AX DFlash2 configuration | Stock output tok/s | AX output tok/s | AX change |
|---|---:|---|---|---:|---:|---:|
| RTX 5090 | 4 | SGLang DFlash2 | `20e8c60` defaults | 633.4 / 671.1 | 678.3 / 655.4 | +7.1% / −2.3% |
| RTX PRO 6000 | 8 | SGLang DFlash2 | `20e8c60` defaults | 906.5 / 892.3 | 936.0 / 834.4 | +3.3% / −6.5% |
| RTX 5090 | 4 | vLLM MTP3 | 0.8.0, width 4, short QSA enabled | 595.0 / 604.7 | 676.7 / 661.5 | +13.7% / +9.4% |
| RTX PRO 6000 | 8 | vLLM MTP3 | Marlin, width 4, immediate admission, breakable prefill | 959.1 / 930.6 | 1,001.4 / 999.5 | +4.4% / +7.4% |

![End-to-end output tok/s at first launch and restart. Each pair shows the stock engine followed by ax-engine-sglang on the same GPU.](figures/qwen4-nvfp4-cross-engine.svg)

**Stock SGLang.** Both engines used SGLang `cd1dc284`, the same NVFP4 target,
RadixArk DFlash2 drafter, width four, BF16 KV cache, admission settings and
prefill graph buckets on each GPU. AX used its defaults with short QSA off.
Restarting reversed the throughput ranking on both GPUs at the client counts
shown. Even stock autoregressive decoding reproduced zero complete 128-token
streams across restarts in the measured concurrency sweep (0/72 on the 5090,
0/96 on the PRO 6000). [Matched runs, latency and greedy output checks](../results/sm120_qwen4_launch_defaults/REPORT.md)

**Stock vLLM.** The earlier comparisons used Qwen4 build `f247de72` with
native MTP3. That build rejected the external DFlash2 draft. Each 5090 value
is the median of two passes per launch. On the PRO 6000, the follow-up
reversed engine order for the recheck. Both studies measured different AX
configurations from the defaults in the SGLang rows. [RTX 5090 passes](../results/qwen4_rtx_5090/REPORT.md#measurements) · [RTX PRO 6000 width-four recheck](../results/qwen4_dflash2_followup/REPORT.md#width-four-with-marlin)

**Stock TensorRT-LLM.** Version 1.4.0rc5 failed to load the target on both GPUs
with `KeyError: 'qwen4_moe'`. Neither endpoint served a timed request, so a
throughput difference is unavailable. [RTX 5090 load result](../results/qwen4_rtx_5090/REPORT.md#memory-and-model-loading) · [RTX PRO 6000 load result](../results/qwen4_35b_dflash2_rtx_pro_6000/REPORT.md)

### RTX PRO 6000 · Qwen4-35B-A3B NVFP4

#### HC repeatability and memory-budget control

The native HC mixer showed fixed-input drift on this 96 GB GPU, and the
opt-in non-atomic route matched 48/48 output sequences between SGLang
static budgets of 0.31 and 0.75 at each client count. With fixed KV
capacity, neither static budget made the result load invariant. From one
to four clients only 3/24 outputs matched under either budget. A separate
pair held the software settings fixed and reduced free VRAM from 97,252
to 31,438 MiB with an idle CUDA allocation. It again matched 48/48
between conditions at each client count, with less than 0.7% throughput
difference, and still only 3/24 between one and four clients. This tests
available capacity, not the physical RTX 5090 memory subsystem.
[PRO 6000 settings and receipts](../results/qwen4_pro6000_hc_vram/REPORT.md)

Two targeted prompts changed their first token between actual
one-sequence and four-sequence AR prefills, with HC non-atomic, the
drafter disabled, and prefill graphs explicitly off. Keeping the
four-request length vector and the measured prompt's slot fixed while
replacing the companions preserved the returned top five log
probabilities. This first test points to the target prefill path.
[AR first-token comparison](../results/qwen4_pro6000_hc_vram/REPORT.md#the-first-token-difference-also-occurs-without-dflash2)

The follow-up on RTX PRO 6000 and RTX 5090 localized three layer-zero
boundaries on the 128-token prompt versus the 752-token prefill.
Substituting the solo attention HC read made the GDN convolution,
recurrence, and gated normalization match. The BF16 output projection
still differed. Substituting that projection too left a difference
at the FFN HC read before MoE. It recovered the solo first token only
on RTX 5090 and did not recover the logits on either GPU. This is a
diagnostic, not an exact-output or throughput result.
[Two-GPU activation trace and audited receipts](../results/qwen4_pro6000_hc_vram/REPORT.md#layer-zero-interventions-in-the-752-token-prefill)

The independent follow-up reproduced the native GDN projection difference
on both cards even with zero or copied companion rows. SGLang's
batch-invariant GEMM removed it in isolation. An opt-in eager SGLang
deterministic run with AX's stable QSA selector also matched the
singleton and grouped canary logits bit for bit on both cards, without
activation substitutions. The 24-prompt rollout also matched all
128-token sequences across AR and DFlash2 and across C1/C4, in both
eager and graph execution. With graphs, DFlash2 reached 531.2 and
533.8 tok/s at C4 on RTX 5090 and RTX PRO 6000. This is a
deterministic reference lane, separate from the fast configurations below.
[Deterministic serving and token-level results](../results/qwen4_sm120_deterministic/REPORT.md)

Both cards also matched all 128-token outputs on the disjoint synthetic
holdout. In a four-launch PRO 6000 follow-up on that set, adding prefill
graph buckets through 1,024 rows reduced C4 p95 TTFT from 95.4–96.0 to
75.0–75.2 ms without changing tokens. The larger buckets cost another
0.41–0.47 GB at capture, so the default stays unchanged.
[Holdout and bucket study](../results/qwen4_sm120_deterministic/REPORT.md#holdout-workload-and-larger-prefill-buckets)

#### Initial width-eight baseline with eager prefill

One RTX PRO 6000 Blackwell Server Edition served 24 shared prompts with
128 greedy output tokens per request. Values are median end-to-end
output tokens per second across three warmed passes per concurrency.
Both SGLang DFlash2 rows use the RadixArk drafter, BF16 KV, and width eight.

![Qwen4-35B-A3B NVFP4 throughput at one and eight concurrent clients on one RTX PRO 6000.](figures/rtx-pro-6000-qwen4-35b-throughput.svg)

| Runtime and route | 1 client (tok/s) | 8 clients (tok/s) |
|---|---:|---:|
| Stock SGLang DFlash2 | 229.4 | 698.0 |
| Stock SGLang AR | 158.5 | 839.5 |
| Stock vLLM AR | 146.9 | 759.9 |
| Stock vLLM MTP3 | 216.8 | 916.8 |
| AX Engine DFlash2 | 227.2 | 673.6 |
| Stock vLLM with the RadixArk DFlash2 draft | Rejected at startup | Rejected at startup |
| Stock TensorRT-LLM 1.4.0rc5 | Model load failed | Model load failed |

Stock SGLang DFlash2 led at one client and stock vLLM MTP3 led at eight.
The vLLM Qwen4 build rejected the external DFlash2 draft. TensorRT-LLM
exited during model load with `KeyError: 'qwen4_moe'`.
[Launch instructions](../ax-engine-sglang/README.md#qwen4-35b-a3b-with-dflash2) ·
[Builds, timed passes, and output checks](../results/qwen4_35b_dflash2_rtx_pro_6000/REPORT.md)

#### Width-four streaming follow-up

The streaming follow-up used the same target and 24 prompts at each
concurrency. Admitting at one free slot reduced the median C8 p95
first-token latency from 510.3 to 181.0 ms in the explicit comparison.
AX derives that threshold for the measured eight-slot launches at widths four and eight. Breakable prefill graphs and a shorter verification
block were tested as separate launch options.

![Qwen4-35B-A3B streaming throughput by serving route and concurrency.](figures/rtx-pro-6000-qwen4-35b-streaming.svg)

| Follow-up route | C1 output tok/s | C8 output tok/s |
|---|---:|---:|
| Stock SGLang DFlash2, immediate admission and prefill graphs, width four | 242.7 | 981.5 |
| Stock vLLM MTP3 | 215.8 | 959.1 |
| AX DFlash2, upstream admission | 220.7 | 699.3 |
| AX DFlash2, admit on one free slot | 227.3 | 744.5 |
| AX DFlash2, immediate admission and prefill graphs | 241.5 | 825.3 |
| AX DFlash2, same graphs with width four | 242.4 | 1,001.4 |

The width-four graph lane led vLLM MTP3 in throughput in both launch
orders. In the recheck, its C1/C8 rates were 244.9 / 999.5 tok/s versus
212.5 / 930.6 tok/s for vLLM. Tuned stock SGLang reached 981.5 tok/s at
C8 with the same DFlash2 settings. Its observed 965.8–1,008.0 tok/s range
overlapped AX's 980.2–1,022.3 tok/s in the first comparison. The C8 first-token latency ranking between AX and vLLM changed
between launches.
Stock SGLang AR repeated all 16 generated token IDs on 3 of 24 prompts at
C1 with decode graphs and 5 of 24 with both graphs disabled. Comparing
two fresh starts of the same decode-graph configuration, 5 of 24 prompts
matched in the first paired pass and 8 of 24 in the second. Both passes
first diverged at token two. On CUTLASS prompt 10, six incremental decodes
chose IDs 1206 or 1919 at that position. Six fresh one-token prefills after
the same prefix all chose 95222. Exact-output parity remains unverified.
[Follow-up timings and token checks](../results/qwen4_dflash2_followup/REPORT.md)

#### Short QSA at a 1,792-token context cap

On a fresh RTX PRO 6000, `AX_QSA_SHORT_CONTEXT=1` skipped index scoring
when all possible QSA blocks fit the selection budget. The table gives
median end-to-end output tok/s over two single-client and three eight-client passes per launch.
Both SGLang routes used width four, identical graph settings and a
1,792-token context cap. Stock and AX ran in both launch orders.

![Qwen4 throughput at one and eight clients across two launches. TensorRT-LLM failed during model loading.](figures/rtx-pro-6000-qwen4-short-context.svg)

| Runtime | Startup on RTX PRO 6000 | 1 client, first / restart (tok/s) | 8 clients, first / restart (tok/s) |
|---|---|---:|---:|
| Stock SGLang DFlash2 | Served | 230.5 / 222.4 | 873.1 / 905.9 |
| Stock vLLM MTP3 | Served | 214.8 / 214.8 | 931.5 / 920.1 |
| AX DFlash2, short QSA | Served | 238.2 / 227.9 | 911.3 / 954.1 |
| Stock TensorRT-LLM 1.4.0rc5 | Model load failed with `KeyError: 'qwen4_moe'` | — | — |

AX led matched stock SGLang in both launches at this shorter context cap. At eight clients its median
was 4.4% higher in the first pair and 5.3% higher in the second. The C8
leader between AX and vLLM changed across launches.
A separate deterministic AR profile reproduced all 16 tokens on 24/24
prompts within each launch and across two fresh launches. Width-four DFlash2 with
that selector repeated 7/24 within one launch.
[Per-pass timings, GPU index checks and token comparisons](../results/qwen4_short_context/REPORT.md)

## GeForce RTX 5090 · Qwen4-35B-A3B NVFP4

### Qwen4 DFlash2 current-main retest

On one RTX 5090, stock SGLang and AX `0a0e722` used the same width-four
DFlash2 target and drafter settings with no diagnostic hooks. The same
24-prompt workload was run twice at each concurrency on each server.
Cells list the first pair and restart pair of launch medians.

| Clients | Stock SGLang DFlash2 (tok/s) | ax-engine-sglang (tok/s) | AX vs. stock |
|---:|---:|---:|---:|
| 1 | 258.3 / 257.1 | 257.1 / 261.4 | −0.5% / +1.6% |
| 2 | 424.7 / 422.1 | 420.3 / 424.2 | −1.0% / +0.5% |
| 4 | 662.6 / 673.8 | 674.5 / 689.2 | +1.8% / +2.3% |

![RTX 5090 Qwen4 matched throughput at one, two and four clients, with stock SGLang first and AX last.](figures/rtx-5090-qwen4-main-retest.svg)

At four clients, stock/AX p95 first-token latency was 87.9/90.6 ms in
the first pair and 79.5/85.2 ms after restart. The throughput lead was
less than 3% in both pairs, the earlier screening threshold. All 576
timed requests met their token budget. None of the 288 cross-route
output pairs were identical, and no vLLM or TensorRT-LLM measurement was
rerun. [Raw pass summaries and reproduction](../results/qwen4_rtx5090_main_retest/REPORT.md)

### Qwen4 DFlash2 launch-safeguard retest

On one 32 GB RTX 5090, stock SGLang and AX `5419293` ran two fresh launches
each in ABBA order. Both resolved DFlash2 width four, BF16 target and draft
KV, and breakable prefill token buckets `32, 64, 128, 256`. The benchmark used
four server slots, a 1,792-token context cap, no radix cache and native QSA.
Each launch and concurrency has two 24-prompt passes with 128 output tokens
per request. Table cells list the first and restart pairs of launch medians.

| Clients | Stock SGLang DFlash2 (tok/s) | ax-engine-sglang (tok/s) | AX vs. stock |
|---:|---:|---:|---:|
| 1 | 244.2 / 256.5 | 259.8 / 238.6 | +6.4% / −7.0% |
| 2 | 402.4 / 428.5 | 421.1 / 390.0 | +4.6% / −9.0% |
| 4 | 675.3 / 672.1 | 675.4 / 647.3 | ≈0% / −3.7% |

![RTX 5090 Qwen4 throughput at one, two and four clients, with stock SGLang first and AX last in each pair.](figures/rtx-5090-qwen4-launch-safeguards.svg)

At four clients, AX tied stock in the first pair (675.4 vs. 675.3 tok/s)
and trailed by 3.7% after restart (647.3 vs. 672.1 tok/s). The one- and
two-client rankings reversed. This retest found no repeatable throughput
gain and did not verify exact greedy output parity. vLLM and TensorRT-LLM
were not rerun.

[Per-pass timings, output checks, and reproduction](../results/qwen4_rtx5090_launch_safeguards/REPORT.md) ·
[Offline Optuna tuning guide](qwen4_optuna.md) ·
[RTX 5090 Optuna pilot results](../results/qwen4_rtx5090_optuna/REPORT.md)

### Qwen4 MoE backend on the RTX 5090

Both routes used AX with the same NVFP4 target, DFlash2 drafter and
width-four verification. CUTLASS was 3.7% and 7.1% slower than AUTO
at one client, and the four-client ranking reversed across the two launch
orders. This result does not justify changing the default runner.
[Backend table, chart and protocol](../results/qwen4_rtx5090_moe/REPORT.md)

### Qwen4 fixed-input repeatability on the RTX 5090

Separate diagnostics traced eager logits with frozen target inputs and
restored state. One source of variation was the fused hyper-connection
mix at the input to attention. With the same frozen inputs and state at
four requests, native repeats changed 4 of 16 top tokens. The server's
existing fallback repeated exactly on those inputs. The serving numbers
above do not enable these hooks or imply exact greedy output parity.
[Fixed-state target trace](../results/qwen4_rtx5090_state_reference/REPORT.md) ·
[Isolated HC repeatability](../results/qwen4_rtx5090_hc_repeat/REPORT.md)

### Qwen4 DFlash2 launch defaults on two SM120 GPUs

This earlier comparison used AX `20e8c60`. Each cell shows two fresh-server passes in launch order. Stock and AX used the same target, external draft, width four, BF16 KV and four prefill graph buckets. AX defaults leave the short-context QSA optimization off. Each pass measured 24 short prompts with 128 output tokens each. The RTX 5090 used four server slots and the RTX PRO 6000 used eight.

| GPU | Clients | Stock DFlash2 (tok/s) | AX defaults (tok/s) | AX with short QSA requested (tok/s) |
|---|---:|---:|---:|---:|
| RTX 5090 | 1 | 253.5 / 260.0 | 257.2 / 253.8 | 268.8 / 240.2 |
| RTX 5090 | 2 | 425.6 / 423.3 | 431.7 / 427.2 | 437.6 / 388.9 |
| RTX 5090 | 4 | 633.4 / 671.1 | 678.3 / 655.4 | 716.4 / 634.4 |
| RTX PRO 6000 | 1 | 211.3 / 232.2 | 216.4 / 233.7 | 224.0 / 230.5 |
| RTX PRO 6000 | 2 | 386.0 / 344.2 | 375.4 / 382.0 | 373.3 / 379.1 |
| RTX PRO 6000 | 4 | 594.4 / 585.0 | 621.8 / 543.7 | 523.8 / 554.6 |
| RTX PRO 6000 | 8 | 906.5 / 892.3 | 936.0 / 834.4 | 936.8 / 847.3 |

![Qwen4 DFlash2 throughput on the RTX 5090 and RTX PRO 6000. Markers show mean throughput and whiskers span the first launch and restart.](figures/sm120-qwen4-dflash2-defaults.svg)

At four clients on the 5090, the short-QSA path put AX 13.1% above stock on
the first launch and 5.5% below on restart. The PRO 6000's 2,048-token
context plus speculative lookahead and padding exceeded the shortcut's
physical table limit. Both AX rows on that GPU used native QSA. Their
differences reflect variation between launches. [Per-pass latency, configuration and output comparisons](../results/sm120_qwen4_launch_defaults/REPORT.md)

### AX 0.8.1 prefill retest

The AX 0.8.1 prefill retest used DFlash2 at width four, BF16 target and
draft KV, PLE embeddings in host memory, and a 1,792-token context limit.
Both versions used SGLang `cd1dc284` and the opt-in short-context path.
The 0.8.1 column measures the final source modules loaded in the 0.8.0
wheel. One worker per version served 24 measured requests per pass after
eight warmups. Throughput is the median of two pass rates. Each latency
cell is the median of those passes’ p95 times to first token.

| Inputs (tokens) | Clients | 0.8.0 output tok/s | 0.8.1 output tok/s | 0.8.0 p95 TTFT (ms) | 0.8.1 p95 TTFT (ms) |
|---|---:|---:|---:|---:|---:|
| 19–21 | 1 | 251.5 | 264.1 | 48.0 | 42.9 |
| 19–21 | 2 | 428.1 | 428.9 | 77.3 | 67.9 |
| 19–21 | 4 | 680.0 | 702.9 | 82.1 | 72.3 |
| 256–1,536 | 4 | 214.6 | 218.8 | 223.1 | 200.3 |

![RTX 5090 output throughput and p95 time to first token for AX 0.8.0 and the 0.8.1 prefill implementation.](figures/rtx-5090-qwen4-prefill-retest.svg)

Short prompts generated 128 tokens. Longer prompts repeated input IDs to
256, 512, 1,024 or 1,536 tokens and generated 16 tokens. Compare versions
within a row. The final candidate ran once, and the reference came from
the earlier restart. Across versions, 0/144 short streams and 35/48 longer
streams matched every generated ID. The separate CUDA index comparison
matched the upstream expansion under graph replay.
[Full prefill retest](../results/qwen4_rtx_5090_prefill/REPORT.md) ·
[Four-runtime comparison with AX 0.8.0](../results/qwen4_rtx_5090/REPORT.md)

## GeForce RTX 5090 · Qwen3.8-27B NVFP4

The Tendem comparison used one and two clients on the 32 GB GPU. AX with the NVFP4 drafter reached 246.99 and 382.51 output tok/s. [Full results and launch settings](../results/b200_h200_rtx5090_tendem/REPORT.md#rtx-5090-results)

Stock AR, stock DFlash2 and AX Engine ran on one 32 GB RTX 5090 with
SGLang 0.5.23 and two GPU request slots. The text workload used the RTX
PRO 6000 suite's frozen inputs and fixed 128-token greedy outputs. Rates
pool two passes and include prefill and loopback HTTP.

![GeForce RTX 5090 throughput by serving route at concurrency one and two. Both panels use the same output token rate scale.](figures/rtx-5090-27b-nvfp4-throughput.svg)

| Concurrency and requests per pass | Stock SGLang AR | Stock SGLang + DFlash2, block 8 | SGLang + ax-engine-sglang |
|---|---:|---:|---:|
| 1, 10 requests | 57.64 | 125.01 | **135.18** (tree 32) |
| 2, 40 requests | 101.77 | **182.38** | 181.36 (tree 32, chain width 8) |

Stock vLLM ran later on the same pod with the same inputs and pass order.
Its DFlash2 reached **168.5** tok/s at one request and **279.6** at two,
1.25 times the AX tree and 1.53 times stock SGLang DFlash2. Stock vLLM AR
reached 73.7 / 129.2 and TensorRT-LLM AR 70.2 / 120.4.
[Stock vLLM and TensorRT-LLM lanes](../results/cross_engine_2026-11-25/REPORT.md#geforce-rtx-5090-qwen38-27b-nvfp4-dflash2)

Tree 32 delivered **2.35×** stock AR and **1.08×** stock DFlash2 at
concurrency one. AX Engine delivered **1.78×** stock AR at concurrency
two and finished within **0.6%** of stock DFlash2. Verification parity
was disabled for the timed comparison. Both speculative routes matched
packed AR on 0 of 10 complete outputs per pass at concurrency one.
[Per-pass timings, token matches and reproduction](../results/rtx_5090_27b_nvfp4/REPORT.md)

### Batched lattice trees

The batched-tree workload above, on 32 GB: 200 prompts, 256 greedy tokens,
two slots, `AX_SSM_POSITIONS=8`, and `AX_TREE_TEMP=1.55` on the tree lanes.
Output tok/s. Experimental and off by default.

![RTX 5090 trees at one and two requests. The 32-node tree leads at one request; batched trees lead at two, 9.5% above GDN replay and 20.4% above chain rounds.](figures/rtx-5090-27b-batched-trees.svg)

| Route | C1 | C2 |
|---|---:|---:|
| AX GDN replay, DFlash2 chain 16 | 187.6 | 338.5 |
| AX tree 16, chain 8 above one request | 220.4 | 307.7 |
| AX tree 32 | **237.8** | 310.6 |
| AX batched trees (`AX_BTREE=2`) | 220.2 | **370.6** |

That study kept 16-node batched trees. The fused kernels now also accept
`FC1_TREE_N` 32 and 64, so one server can use tree 32 for a single request
and for two live requests.
[RTX 5090 results](../results/rtx_pro_6000_tree_width/REPORT.md#5-rtx-5090-low-concurrency)

### Experimental recurrent GDN replay

The width-eight DFlash2 follow-up reused the frozen prompts and 128-token
greedy outputs. The two-slot rates pool four passes and the eight-slot
rate pools two. Rates include prefill and loopback HTTP.

![Stock DFlash2 and AX GDN replay throughput on the RTX 5090. Only replay completed the eight-slot run.](figures/rtx-5090-27b-gdn-replay-throughput.svg)

| Concurrency | Stock DFlash2 output tok/s | AX GDN replay output tok/s |
|---:|---:|---:|
| 1 | 123.21 | 124.39 |
| 2 | 178.67 | 181.19 |
| 8 | GPU memory limit | 389.63 |

Replay matched all 200 fixed-length stock DFlash2 sequences at one and
two concurrent requests. It replaced 3.38 GiB of speculative SSM
snapshots with about 0.017 GiB of replay buffers in the two-slot runs.
[Replay evidence and test settings](../results/rtx_5090_27b_nvfp4/REPORT.md#accepted-prefix-gdn-replay-follow-up)

### FP8 verification tactics at C8

Both lanes used width-eight DFlash2 with accepted-prefix GDN replay.
Each timed pass ran 64 held-out UltraChat prompts to 512 greedy output
tokens per request. The candidate used cuDNN for GDN QKVZ and attention
QKV at 64 verification rows.

![RTX 5090 end-to-end throughput for default and candidate FP8 tactics in both launch orders at C8.](figures/rtx-5090-27b-fp8-verify-throughput.svg)

| First lane | Default (output tok/s) | Candidate (output tok/s) | Change | Default → candidate p95 (s) | Exact outputs |
|---|---:|---:|---:|---:|---:|
| Default | 802.33 | 824.01 | +2.70% | 6.31 → 6.10 | 10/64 |
| Candidate | 807.25 | 824.02 | +2.08% | 6.30 → 6.10 | 10/64 |

Each lane reproduced all 64 of its own outputs across launch orders.
The candidate replayed 83 full eight-request tactic graphs per pass,
with zero fallbacks at that size. The isolated projections differed
by about 0.1% in paired timings. During serving, the candidate generated
3.17 tokens per verification versus 3.09 for the default lane.
[Full projection audit and serving results](../results/fp8_verify_tactics/REPORT.md#rtx-5090-live-qwen38-27b-nvfp4)

### RTX 5090 NVFP4 GEMM backend

The RTX PRO 6000 backend A/B on a later 5090 pod: two slots, 4,096 KV tokens, the 128-token retest
workload (8 prompts per workload at one request, 24 at two), two rounds of servers alternating
CUTLASS / cute-dsl per route. Output tok/s, code / math / chat. Cells pool every sweep except the
first one, where the first cute-dsl server compiled its kernels. These rates use shorter outputs than
the ten-prompt mix above and are not comparable with it.

| Route | Requests | CUTLASS | cute-dsl | Change |
|---|---:|---:|---:|---:|
| AX tree 32 | 1 | 321.2 / 269.9 / 169.7 | **333.3 / 281.0 / 177.9** | +3.8 / +4.1 / +4.9% |
| AX tree 32 | 2 | 349.1 / 334.6 / 208.5 | **377.1 / 361.9 / 230.2** | +8.0 / +8.2 / +10.4% |
| Stock DFlash2 width 8 | 1 | 242.4 / 202.9 / 130.9 | **271.7 / 229.5 / 149.3** | +12.1 / +13.1 / +14.0% |
| Stock DFlash2 width 8 | 2 | 323.3 / 325.0 / 202.4 | **351.7 / 354.3 / 224.4** | +8.8 / +9.0 / +10.9% |

Greedy outputs matched across the backends on 96/96 one-request requests of both routes, 288/288
two-request tree requests and 272/288 two-request stock requests. Both backends fit the 32 GB budget;
pass-to-pass spread was at most 3.6% per cell.
[FP4 backend report](../results/rtx_pro_6000_fp4_backend/REPORT.md#rtx-5090)

### RTX 5090 prefill CUDA graphs

The same pod shape (two slots, cute-dsl GEMMs) alternated eager and prefill-graph servers route by
route, then ran stock vLLM DFlash2 (2 sequences, FP8 KV cache). Output tok/s, code / math / chat:

| Route | Requests | Eager prefill | Prefill graphs | Stock vLLM DFlash2 |
|---|---:|---:|---:|---:|
| Stock DFlash2 width 8 | 1 | 271.5 / 229.4 / 149.0 | 328.6 / 268.9 / 162.6 | 291.5 / 253.1 / 179.6 |
| Stock DFlash2 width 8 | 2 | 352.5 / 354.1 / 223.8 | 442.9 / 439.1 / 264.4 | 421.0 / 402.9 / 268.6 |
| AX tree 32 | 1 | 333.7 / 280.4 / 177.1 | **422.5 / 343.6 / 205.7** | |
| AX tree 32 | 2 | 376.3 / 361.5 / 229.7 | **464.0 / 461.1 / 271.0** | |
| AX GDN replay 8 | 1 | 278.7 / 235.1 / 153.4 | 339.5 / 277.4 / 168.2 | |
| AX GDN replay 8 | 2 | 358.0 / 357.7 / 229.6 | 457.2 / 451.0 / 271.0 | |

Tokens per verify were unchanged; the prefill graphs took 0.73 GB. Greedy outputs matched across the
modes on 51-54 of 72 one-request requests per route.
[5090 prefill-graph report](../results/rtx_5090_prefill_graph/REPORT.md)

### RTX 5090 batched trees with replay

A later pod ran the SM120 launch defaults of 0.6.3 (replay chain rounds, and with two slots one 32-node
tree per request for a batch of two) against stock vLLM DFlash2 on the same pod, first sweep of every
server dropped. Output tok/s and mean request time against vLLM (positive is faster), code / math / chat:

| Lane | Servers | 1 request | 2 requests | Request time against vLLM, 1 request | 2 requests |
|---|---:|---:|---:|---:|---:|
| Stock vLLM DFlash2 | 3 | 328.2 / 281.2 / 183.5 | 511.3 / 483.8 / 301.5 | | |
| Stock SGLang DFlash2 | 2 | 352.4 / 287.2 / 172.8 | 473.9 / 475.8 / 284.0 | +7.4 / +2.2 / −5.8% | −3.1 / +0.6 / −6.2% |
| AX GDN replay 8 | 2 | 373.2 / 305.3 / 184.0 | 498.0 / 499.7 / 298.3 | +13.7 / +8.6 / +0.3% | +1.8 / +5.6 / −1.5% |
| AX tree 32, state snapshots | 3 | 455.1 / 369.2 / 219.4 | 495.6 / 497.2 / 288.2 | +38.7 / +31.3 / +19.6% | +0.2 / +2.8 / −4.9% |
| AX tree 32, replay chain rounds (0.6.2 defaults) | 5 | 459.0 / 372.5 / 221.5 | 514.4 / 518.0 / 301.9 | +39.9 / +32.5 / +20.7% | +4.2 / +7.1 / −0.4% |
| **AX tree 32, batched trees (SM120 defaults)** | 5 | **458.8 / 372.1 / 221.2** | **646.0 / 655.0 / 356.4** | **+39.8 / +32.3 / +20.6%** | **+33.8 / +36.1 / +19.0%** |
| 16-node trees, batched | 2 | 449.3 / 349.4 / 201.7 | 612.8 / 595.2 / 331.2 | +36.9 / +24.3 / +9.9% | +25.1 / +24.9 / +11.3% |

Peak memory was 28,854 MiB for the default launch against 32,072 MiB with state snapshots. With four
slots and 8,192 KV tokens (30,106 MiB) batched trees served four clients 8.4 / 18.3 / 11.8% faster
than chain rounds by mean request time, at 955.3 / 1,055.8 / 577.0 tok/s; a four-slot tree server with
state snapshots did not start in 32 GB. One-request outputs were identical on 24/24 prompts across the
chain-round, batched and no-flag servers.
[SM120 batched trees](../results/sm120_batched_trees/REPORT.md#rtx-5090)

## H200 · Qwen3.8-27B

### Tendem DFlash2

With the BF16 Tendem drafter, AX led stock vLLM by 19% at one and four clients. TensorRT-LLM failed to start with both Tendem drafters. [Full results and launch settings](../results/b200_h200_rtx5090_tendem/REPORT.md#h200-results)

A follow-up repaired the FA3 tree path and validated both drafters. On the same H200, switching grouped requests from chains to 16-node batched trees with Triton raised four-client throughput by 6.2% with the BF16 drafter and 9.1% with the NVFP4 drafter. [H200 diagnosis, rerun and tuning flags](../results/b200_h200_rtx5090_tendem/REPORT.md#h200-follow-up)

### H200 prefill CUDA graphs

A later H200 pod reran the NVFP4 (Marlin W4A16) routes with eager and prefill-graph servers
alternating, then stock vLLM DFlash2 on the same pod. Output tok/s, code / math / chat:

| Route | Clients | Eager prefill | Prefill graphs | Stock vLLM DFlash2 |
|---|---:|---:|---:|---:|
| Stock DFlash2 width 8 | 1 | 346.5 / 307.9 / 206.3 | 438.0 / 370.0 / 232.5 | 470.3 / 426.6 / **286.5** |
| Stock DFlash2 width 8 | 8 | 1,081.8 / 884.4 / 628.3 | 1,382.1 / 1,283.0 / 805.2 | 1,382.8 / **1,338.0 / 989.4** |
| AX tree 32 | 1 | 409.8 / 354.2 / 236.3 | **548.2 / 443.1** / 271.7 | |
| AX tree 32 | 8 | 1,091.2 / 886.9 / 615.5 | 1,413.1 / 1,322.5 / 825.8 | |
| AX GDN replay 8 | 1 | 325.0 / 289.5 / 193.5 | 412.3 / 349.5 / 218.7 | |
| AX GDN replay 8 | 8 | 1,077.8 / 908.3 / 629.1 | **1,421.1** / 1,281.8 / 833.6 | |

The tables below ran with eager prefills.
[H200 prefill-graph report](../results/h200_prefill_graph/REPORT.md)

**2026-11-28 rerun with Humming and one-at-a-time admission** (both launch defaults on H200 with
`humming-kernels==0.1.20` installed): tree 32 at eight clients 1,714.0 / 1,720.7 / 1,074.9 (+9.2 / +9.3 / +1.1%
against same-pod vLLM), GDN replay 1,658.4 / 1,687.0 / 1,075.7 (+5.6 / +7.2 / +1.1%); tree 32 at one
client 587.0 / 483.6 / 294.2 (+20.7 / +12.1 / +4.0%). The README shows this run.
[H200 Humming report](../results/h200_humming/REPORT.md) ·
[Cross-engine rerun](../results/cross_engine_2026-11-28/REPORT.md#h200)

### Cross-engine retest

One H200 (SM90, 141 GB, driver 595.112.07) ran the 128-token serving
retest: the first 8 (C1) and 24 (C8) prompts per workload, exactly 128
greedy tokens, two sweeps. SGLang 0.5.23 with package 0.5.1 served BF16,
the official `Qwen/Qwen3.8-27B-FP8` checkpoint (`c3a462cc`, 128×128 block
scales) and NVFP4 through `--fp4-gemm-backend marlin`. Stock vLLM
`0.34.0rc1.dev1105` and TensorRT-LLM 1.4.0rc3 served the same token IDs
with `incoai/Qwen3.8-27B-DFlash2`. The AX lane is tree 32 at one client
and a width-eight chain at eight. Cells are code / math / chat output
tok/s.

![H200 Qwen3.8-27B at one client for BF16, FP8 and NVFP4.](figures/h200-27b-c1-throughput.svg)

![H200 Qwen3.8-27B at eight clients for BF16, FP8 and NVFP4.](figures/h200-27b-c8-throughput.svg)

| Precision | Clients | Stock SGLang AR | Stock SGLang DFlash2 | TensorRT-LLM DFlash2 | Stock vLLM DFlash2 | AX tree/chain |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 1 | 67.4 / 67.3 / 67.3 | 268.9 / 244.4 / 153.0 | 286.2 / 259.8 / 164.7 | 309.1 / 285.5 / 175.9 | **366.2 / 325.4 / 193.3** |
| BF16 | 8 | 457.4 / 463.7 / 451.0 | 1,029.1 / 946.3 / 619.4 | 931.7 / 1,011.1 / 702.6 | **1,084.5 / 1,313.6 / 830.1** | 1,061.0 / 955.4 / 626.7 |
| FP8 | 1 | 93.8 / 93.9 / 94.0 | 311.3 / 289.6 / 189.1 | 350.1 / 316.4 / 198.9 | 402.2 / **373.7 / 236.9** | **410.5** / 352.4 / 226.1 |
| FP8 | 8 | 611.8 / 612.2 / 637.4 | 1,122.1 / 895.0 / 690.7 | 1,083.0 / 1,115.2 / 721.7 | **1,160.3 / 1,359.2 / 1,018.3** | 1,132.4 / 938.0 / 705.0 |
| NVFP4 | 1 | 102.4 / 102.4 / 102.4 | 342.7 / 304.5 / 204.2 | needs Blackwell | **465.7 / 429.9 / 282.2** | 409.5 / 336.3 / 221.3 |
| NVFP4 | 8 | 642.5 / 643.9 / 672.3 | 1,063.8 / 873.5 / 609.4 | needs Blackwell | **1,357.3 / 1,382.4 / 971.8** | 1,071.7 / 913.2 / 619.9 |

At one client the tree led BF16 on every workload and FP8 on code; stock
vLLM led FP8 math and chat and every NVFP4 workload. At eight clients
stock vLLM led every cell. Tokens per verify at one client were
10.3–11.4 / 8.3–8.8 / 4.4–4.6 for the tree, 6.4–6.8 / 5.7 / 3.3 for
stock SGLang DFlash2 and 6.5–7.1 / 5.7–5.8 / 3.3–3.5 for vLLM. The tree
accepted the most tokens, so the FP8 and NVFP4 gap to vLLM is per-step
cost. At eight clients all three DFlash2 implementations accepted about
5.8–6.2 / 5.8–6.0 / 3.0–3.2.

NVFP4 on SGLang needed `SGLANG_DISABLE_SILU_FP4_QUANT_FUSION=1`: SGLang
0.5.23 kept its fused SiLU+FP4-quant path with the Marlin backend and
failed with `'tuple' object has no attribute 'dtype'`. TensorRT-LLM's NVFP4
kernels need Blackwell (SM100 or SM120).
[H200 setup, failed lanes and pass spread](../results/cross_engine_2026-11-25/REPORT.md#h200-qwen38-27b-bf16-fp8-and-nvfp4)

### H200 tree size, GDN replay and Marlin

A second H200 pod (package 0.5.1 with the `AX_TREE_TEMP=1.55` default) swept the AX routes. Stock
DFlash2 ran 5-10% faster on this pod, so compare within it.

| Precision | Clients | Stock DFlash2 width 8 | AX tree 16 | AX tree 32 | AX GDN replay 8 |
|---|---:|---:|---:|---:|---:|
| FP8 | 1 | 332.1 / 307.2 / 197.9 | **458.0** / 366.7 / 238.5 | 443.3 / **388.1 / 246.6** | 317.5 / 293.9 / 188.7 |
| FP8 | 8 | 1,182.2 / 995.8 / 709.4 | 1,247.0 / **1,045.7** / 742.2 | **1,261.1** / 1,025.5 / 739.7 | 1,248.3 / 959.8 / **753.7** |
| NVFP4 | 1 | 368.5 / 324.9 / 214.7 | **473.6** / 375.8 / 245.8 | 448.5 / **379.9 / 248.8** | 335.3 / 309.6 / 197.3 |
| NVFP4 | 8 | 1,166.4 / **988.6** / 609.2 | 1,208.1 / 924.8 / **667.7** | **1,212.6** / 971.0 / 666.6 | 1,193.6 / 955.7 / 658.4 |

Tree 16 and tree 32 finish within 2% of each other over the three workloads, so the 32-node default
stays on SM90. A tree-32 round costs 1.3 ms more than a stock round on FP8 and 2.7 ms more on NVFP4.
GEMMs are about 80% of a verify round; on NVFP4, Marlin W4A16 (the MLP) is 44-50%. Forcing other Marlin
tiles found no faster bit-identical configuration: the kernel reaches about 40% of the H200's memory
bandwidth at eight rows. On this Marlin sweep, GDN replay showed no reliable gain at eight clients.
With Humming and one-at-a-time admission, both AX routes led vLLM at eight clients; see the rerun
above. Skipping the
lattice on chain-only servers (`AX_TREE=0`) gained 1.2-1.3% at one client with identical outputs.
The Gated-DeltaNet update, convolution and state commit take 1.4-1.6 ms (8.4%) of a round on both
stock and tree routes.
[H200 tree sweep](../results/h200_tree_sweep/REPORT.md)

### H200 replay chain rounds and batched trees

A later pod (package 0.6.2 plus the 0.6.3 changes, Humming, prefill graphs) measured one to eight
clients with stock vLLM DFlash2 on the same pod. Mean request time against vLLM, positive is faster,
code / math / chat:

| Lane | Servers | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock SGLang DFlash2 | 1 | +2.3 / −5.7 / −9.6% | +16.0 / −3.7 / −5.5% | +28.3 / +7.5 / +0.4% | +14.0 / +10.0 / −12.9% |
| AX GDN replay 8 | 2 | −1.4 / −8.7 / −11.9% | +11.5 / −3.3 / −5.6% | +33.8 / +10.9 / +1.2% | +41.3 / +30.8 / +11.0% |
| **AX tree 32, state snapshots (default)** | 3 | **+22.5 / +10.7 / +4.4%** | **+19.5 / +2.6 / −2.5%** | **+29.0 / +5.6 / −0.2%** | **+34.1 / +25.6 / +2.1%** |
| AX tree 32, replay chain rounds | 2 | +23.6 / +12.1 / +4.3% | +12.1 / −2.8 / −5.7% | +28.9 / +6.3 / +0.5% | +42.9 / +27.7 / +9.5% |
| AX tree 32, replay, batched trees for 2..8 | 2 | +25.2 / +10.3 / +4.6% | +32.9 / +8.5 / −3.3% | +45.4 / +16.8 / −2.3% | +26.2 / +14.9 / −13.1% |
| AX tree 16, replay, batched trees for 2..8 | 2 | +38.1 / +13.9 / +5.5% | +25.6 / +5.2 / −4.1% | +46.6 / +19.7 / +4.2% | +49.8 / +31.8 / +3.1% |

The default tree served 569.9 / 469.7 / 296.5 tok/s at one client and 1,695.5 / 1,683.5 / 1,020.3 at
eight, against 465.1 / 424.4 / 284.1 and 1,248.6 / 1,361.4 / 999.1 for vLLM (three servers). Replay
chain rounds (with `AX_CHAIN_ATTN=fa3`, accepted together since 0.6.3) are faster at eight clients,
slower at two and use 35.0 instead of 45.1 GB; batched trees are faster on code and math up to four
clients and slower on chat and at eight. Neither is a launch default on SM90. One-client outputs are
not repeatable between servers on this card, so the 16-node rows are another tree, not a faster one.
[H200 replay and batched trees](../results/h200_tree_replay/REPORT.md)

## Jetson Thor · Qwen4-35B-A3B

On the day-0 SGLang build, [smaller BF16 output tiles](../results/thor_nvfp4_hotpath/REPORT.md#qwen4-with-smaller-bf16-tiles)
improved the deterministic server's streaming throughput in every
paired run. The table shows pooled HTTP tok/s for an eight-slot
server across four restarts per arm with the wheel at `11b0ccb`.
Each pass used the same 24 requests with 128 output tokens. The flag leaves the NVFP4 weights
and kernels unchanged.

| Draft width | `AX_THOR_BF16_TILES` | 1 client | 4 clients | 8 clients |
|---:|---:|---:|---:|---:|
| 4 | 0 | 56.39 | 138.60 | 199.57 |
| 4 | 1 | 61.11 | 145.01 | 206.05 |
| 8 | 0 | 62.66 | 140.43 | 190.46 |
| 8 | 1 | 66.95 | 145.46 | 193.77 |

Use the [deterministic launch and version checks](../results/thor_nvfp4_hotpath/REPORT.md#comparing-tile-settings-in-the-server)
for this comparison and the [final wheel recheck](../results/thor_nvfp4_hotpath/REPORT.md#qwen4-after-removing-the-tendem-option)
for the results at `fea2200`. With the earlier wheel and the flag
enabled, width eight finished 88 numerical questions with normal
EOS and continuous refill in 44.53 s at eight clients.
The width-four run took 51.42 s. In [longer width-four runs](../results/thor_nvfp4_hotpath/REPORT.md#first-token-latency-at-eight-clients)
the throughput increase repeated in both pairs. The p95 time
to first token moved in opposite directions by 1–3 ms.

### Stock engine comparison

Run a stock-versus-AX comparison within each host, not across host
measurements. Thor-01 served stock vLLM MTP3 and SGLang AR. Thor-02
served stock SGLang DFlash2 width four and TensorRT Edge-LLM DFlash2
width eight. Both hosts have the AX width-four native and non-atomic
HC results with the same 24 measured tokenized prompts.

![Qwen4 Thor end-to-end throughput with stock engines and AX paths, separated by host.](figures/jetson-thor-qwen4-cross-engine.svg)

Rates are median end-to-end output tok/s across two passes per client
count, with 128 greedy output tokens per request.

| Host | Engine and decoding route | 1 client | 2 clients | 4 clients |
|---|---|---:|---:|---:|
| Thor-01 | Stock SGLang AR | 37.8 | 66.2 | 112.4 |
| Thor-01 | Stock vLLM MTP3 | 52.8 | 85.8 | 139.3 |
| Thor-01 | AX DFlash2 w4 · native HC | 57.6 | 92.7 | 131.1 |
| Thor-01 | AX DFlash2 w4 · non-atomic HC | 59.9 | 96.0 | 145.3 |
| Thor-02 | Stock SGLang DFlash2 w4 | 57.8 | 93.6 | 137.2 |
| Thor-02 | TensorRT Edge-LLM DFlash2 w8 | 56.2 | 90.5 | 137.0 |
| Thor-02 | AX DFlash2 w4 · native HC | 60.5 | 93.4 | 138.6 |
| Thor-02 | AX DFlash2 w4 · non-atomic HC | 59.5 | 95.7 | 143.5 |

At four clients the non-atomic AX configuration produced 145.3 tok/s
on Thor-01 versus 139.3 for vLLM, and 143.5 on Thor-02 versus 137.2
for stock SGLang and 137.0 for Edge-LLM. Native AX reached 131.1 and
138.6. Edge-LLM width four was rejected before any timing. The width-eight
lane used FP16 rather than BF16 KV and returned generated token counts
but not token IDs. The native AX and stock SGLang configuration was
matched, while vLLM and Edge-LLM are end-to-end alternatives with
different decode or kernel paths.
[Per-pass throughput, precise settings and receipts](../results/qwen4_thor_cross_engine/REPORT.md)

### HC repeatability comparison

With the 35B-A3B NVFP4 target and DFlash2 width four, AX's opt-in
non-atomic target mixer reproduced all 24 sequences within each server
at one, two, and four clients, up from 0–1 with native HC. At each
client count, all 48 non-atomic sequences matched across hosts
(two passes paired by order), up from 0, 3, and 1 in native HC.
This test did not compare with autoregressive outputs or qualify
general or restart repeatability.

Recomparing the same non-atomic streams at different client counts
gave 24/24 matches between one and two clients, but just 1/24 between
either of those loads and four clients on both hosts. Two prompts
already disagreed at the first generated token. Same-load repeatability
is therefore not evidence that changing load preserves the output.
[Cross-concurrency method and counts](../results/qwen4_thor_stable_hc/REPORT.md#cross-concurrency-comparison)

![AX native and non-atomic HC throughput on Thor-01 and Thor-02.](figures/jetson-thor-qwen4-hc-throughput.svg)

![Exact 128-token within-server repeat counts with both HC routes.](figures/jetson-thor-qwen4-hc-repeatability.svg)

Throughput is the median of two passes. Exact repeats compare those passes
within each server.

| Host | Clients | AX native (tok/s) | AX non-atomic (tok/s) | Change | Exact repeats, native → non-atomic |
|---|---:|---:|---:|---:|---:|
| Thor-01 | 1 | 57.6 | 59.9 | +3.9% | 1/24 → 24/24 |
| Thor-01 | 2 | 92.7 | 96.0 | +3.6% | 1/24 → 24/24 |
| Thor-01 | 4 | 131.1 | 145.3 | +10.9% | 0/24 → 24/24 |
| Thor-02 | 1 | 60.5 | 59.5 | −1.5% | 0/24 → 24/24 |
| Thor-02 | 2 | 93.4 | 95.7 | +2.4% | 1/24 → 24/24 |
| Thor-02 | 4 | 138.6 | 143.5 | +3.5% | 0/24 → 24/24 |

This is a historical 0.5.24 development-runtime study. The equal-weight
mean is shown for each matching AX configuration and client count. The
stock engine routes differ between the hosts and are not averaged.

![Historical two-host mean of the matched Qwen4 AX HC routes.](figures/jetson-thor-qwen4-hc-mean-throughput.svg)

At four clients, throughput rose from 131.1 to 145.3 tok/s on Thor-01
and from 138.6 to 143.5 on Thor-02. p95 time to first token went from
319 to 288 ms and from 292 to 299 ms, respectively. Single-client
throughput moved in opposite directions (+3.9% and −1.5%). The two
hosts used the same width, graph buckets, BF16 KV and FlashInfer CUTLASS
MoE backend, with launch order reversed across the hosts.
[Per-pass rates, test settings and receipts](../results/qwen4_thor_stable_hc/REPORT.md#serving-comparison)

Do not extrapolate this to the RTX 5090. With CUTLASS pinned, the
non-atomic route there reached 24/24 same-server repeats at one and
four clients, but only 9/24 at two. Four-client throughput was 13.0%
below native HC. With AUTO MoE it did not improve repeatability at any
tested client count. [RTX 5090 controls](../results/qwen4_thor_stable_hc/REPORT.md#rtx-5090-control-with-the-serving-option)

### Fixed-input replay

The fixed-input experiment found the same native mixer instability on
Thor-01 and Thor-02. On the CUTLASS-trace 16-row case, the fused mix
alone matched its within-route reference on 113/128 and 114/128 eager
invocations, then 1/128 and 2/128 CUDA graph replays, respectively.
The largest observed difference was 0.000244140625 in one BF16 element.
Native RMSNorm alone and the separate PyTorch mix both repeated exactly
in all six input cases on both hosts, in both modes. The counts are
relative to the first reference per route. A low count does not imply
that every replay produced a different value.

![Fixed-input Qwen4 HC replay results from the two Thor hosts.](figures/jetson-thor-qwen4-hc-fixed-replay.svg)

| Input tokens from RTX 5090 trace (CUDA graph replay) | Thor-01 native | Thor-01 separate | Thor-02 native | Thor-02 separate |
|---|---:|---:|---:|---:|
| AUTO · 4 rows | 128/128 | 128/128 | 128/128 | 128/128 |
| AUTO · 16 rows | 127/128 | 128/128 | 1/128 | 128/128 |
| CUTLASS · 4 rows | 125/128 | 128/128 | 125/128 | 128/128 |
| CUTLASS · 16 rows | 1/128 | 128/128 | 2/128 | 128/128 |

The result isolates the persistent native mix on SM110 with constant
inputs. It does not require MoE, GDN, QSA, request batching or serving
state drift to produce the observed difference. It does not rule out
those sources in an end-to-end test. The preceding
[RTX 5090 result](../results/qwen4_rtx5090_hc_repeat/REPORT.md) connects
this kernel difference with next-logit drift in one frozen verifier
case. [Thor environment, reproduction and exact replay counts](../results/qwen4_thor_stable_hc/REPORT.md)

## Jetson Thor · Qwen3.8-27B

### Tendem DFlash2

Thor-01 and Thor-02 each ran the same 24 interleaved Tendem prompts at
one and four clients, with 128 greedy output tokens and a common
Qwen3.8-27B NVFP4 target. The table reports output tok/s over two timed
passes per client count and host. AX used 32 nodes for one request and 16
per grouped request, with width-eight replay.

![Tendem DFlash2 throughput at one and four clients on Thor-01 and Thor-02.](figures/jetson-thor-tendem-throughput.svg)

| Engine | Drafter | Thor-01 · 1 client | Thor-01 · 4 clients | Thor-02 · 1 client | Thor-02 · 4 clients |
|---|---|---:|---:|---:|---:|
| Stock SGLang | BF16 | 38.12 | 94.63 | 38.68 | 95.47 |
| TensorRT Edge-LLM | BF16 | 38.36 | 111.47 | 38.25 | 112.25 |
| TensorRT Edge-LLM | NVFP4 | 41.15 | 120.84 | 40.22 | 114.56 |
| Stock vLLM | BF16 | 36.65 | 96.66 | 36.30 | 98.71 |
| AX Engine | BF16 | 52.06 | 140.20 | 52.45 | 139.65 |
| AX Engine | NVFP4 | 61.50 | 148.30 | 62.06 | 149.43 |

These historical measurements used SGLang 0.5.23 and AX Engine 0.7.0.
The figure below averages the two hosts in each matching row and client
count. It shows output tok/s per host, not distributed throughput.

![Historical two-host mean of the matched Tendem routes.](figures/jetson-thor-tendem-mean-throughput.svg)

With the BF16 drafter, AX led the fastest stock engine using BF16 on each
host by 35.6–35.7% at one client and 24.4–25.8% at four. With the NVFP4
drafter, AX led TensorRT Edge-LLM by 49.5–54.3% at one client and 22.7–30.4%
at four. [Results, compatibility checks and launch command](../results/jetson_thor_tendem/REPORT.md)

### Per-family baselines

All rows are single-request runs on a Linux arm64 Jetson Thor. SGLang
0.5.23 used FlashInfer attention, except the NVFP4 tree 32 row (Triton
attention, the SM110 default since 0.6.5). TensorRT Edge-LLM 0.12.0 served the same
checkpoints, DFlash2 drafter and prompts through `trtedge serve`. The 27B
NVFP4 run used 12 prompts per family with a 512-token output limit. The
BF16 run used eight prompts per family with a 384-token limit. Each cell
gives code / math / chat output tok/s for that checkpoint's workload.

![On Jetson Thor, the AX Engine tree has the highest measured code and math throughput in each BF16 and NVFP4 panel, and is level with Edge-LLM DDTree 32 on chat.](figures/jetson-thor-27b-throughput.svg)

| Route | NVFP4 | BF16 |
|---|---:|---:|
| Stock SGLang AR | 13.4 / 13.5 / 13.5 | 4.6 / 4.6 / 4.6 |
| Edge-LLM AR | 13.3 / 13.3 / 13.3 | 4.7 / 4.7 / 4.7 |
| Stock SGLang MTP3 | 36.2 / 35.2 / 27.0 | 13.5 / 12.9 / 9.9 |
| Edge-LLM MTP3 | 39.1 / 37.3 / 28.4 | 13.8 / 12.9 / 10.2 |
| Edge-LLM DFlash2 chain 8 | 71.3 / 62.8 / 35.1 | 30.1 / 25.1 / 14.0 |
| Edge-LLM DDTree 32 (`draft_top_k` 4) | 70.6 / 68.7 / 43.7 | 30.1 / 28.8 / 18.2 |
| Stock vLLM DFlash2 chain 8 | 65.9 / 57.6 / 33.1 | 28.7 / 24.4 / 13.6 |
| Stock SGLang + DFlash2 chain 16 | 93.7 / 73.5 / 30.8 | 43.1 / 29.6 / 12.5 |
| SGLang + ax-engine-sglang tree 32 | **113.2 / 94.7 / 47.5** | **47.5 / 37.6 / 18.3** |
| SGLang + ax-engine-sglang tree 32, `--attention-backend flashinfer` | 108.8 / 93.8 / 44.3 | the row above |

Edge-LLM's AR matched stock SGLang AR and its MTP3 ran 0–8% faster. Its
DFlash2 chain verifies the drafter's `block_size` of 8 tokens per round,
against SGLang's 16. The NVFP4 rows for stock chain 16, both Edge-LLM
DFlash2 routes and tree 32 are the November 29 rerun on Thor-02, one host
and one day. From 0.6.5 to 1.1.0 the NVFP4 tree server on SM110 started with
Triton attention: its row is the mean of three servers (112.2 / 93.8 / 47.0 with
the flag given by hand, 113.9 / 95.4 / 47.8 and 113.4 / 95.0 / 47.6 from
the default about four hours later). The FlashInfer row, the 0.6.4 launch
and the BF16 launch, is the mean of two servers (109.4 / 94.0 / 44.4 and
108.1 / 93.6 / 44.2); the two backends write different greedy outputs. The
add-on's tree 32 ran 1.60 / 1.38 / 1.09 times as fast as Edge-LLM's DDTree
32 on NVFP4 (1.54 / 1.37 / 1.01 times with FlashInfer attention) and 1.58 /
1.31 / 1.01 times on BF16. The chat differences of 1% are within the spread
between two servers of one launch.
Edge-LLM returned the first token in 120–132 ms against 190–206 ms. The
earlier runs (November 19 for SGLang, November 25 for Edge-LLM) gave 106.1 /
92.1 / 43.1 for tree 32, 93.0 / 73.5 / 30.6 for stock chain 16, 71.4 / 68.8
/ 44.2 for DDTree 32 and 73.0 / 65.7 / 34.5 for Edge-LLM chain 8.
Stock vLLM `0.34.0rc1.dev1105+g2f170a0fe` ran the same drafter with
`num_speculative_tokens: 7` on November 25. It accepted 7.6 / 6.2 / 3.5
tokens per verify on NVFP4, but this build runs speculative verification on
Thor without CUDA graphs. Tree 32 ran 1.72 / 1.64 / 1.44 times as fast on
NVFP4 and 1.66 / 1.54 / 1.35 times on BF16. Stock vLLM refuses Flash Next
with DFlash2.
[Edge-LLM setup and failed lanes](../results/edgellm_thor/REPORT.md) · [Stock vLLM lanes](../results/cross_engine_2026-11-25/REPORT.md#jetson-thor-qwen38-27b-dflash2)

### One to eight clients

Since 0.6.4 the launch defaults on SM110 give the tree server replay chain
rounds, one 32-node tree per request for two to eight grouped greedy
requests (`AX_BTREE=min(8, --max-running-requests)`) and the ring verify
kernels. The kernels act on chain rounds only and were measured separately
(+1.1% to +2.4% on AX GDN replay 8); the servers below ran without them.
Thor-02, NVFP4, eight slots, 128 output tokens per request, eight
prompts per family at one client and 24 otherwise, two sweeps per server
with the first dropped. Each cell is code / math / chat output tok/s.

![On one Jetson Thor the AX tree server with batched trees leads stock vLLM DFlash2 and stock SGLang DFlash2 on every workload from one to eight clients.](figures/jetson-thor-27b-nvfp4-serving-retest.svg)

| Lane | Servers | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock vLLM DFlash2 | 2 | 58.2 / 48.2 / 30.1 | 85.4 / 86.6 / 49.6 | 138.4 / 156.1 / 88.0 | 191.5 / 238.5 / 146.3 |
| Stock SGLang DFlash2 | 2 | 58.9 / 50.6 / 31.5 | 87.1 / 86.7 / 53.9 | 131.6 / 145.6 / 87.7 | 185.8 / 200.9 / 124.1 |
| AX tree 32, 0.6.3 default | 1 | 89.4 / 75.8 / 41.8 | 98.5 / 89.9 / 51.5 | 141.2 / 145.8 / 86.6 | 203.7 / 215.5 / 128.8 |
| AX tree 32, SM110 defaults of 0.6.4 (FlashInfer attention) | 3 | 90.6 / 76.6 / 42.4 | 124.3 / 122.0 / 65.5 | 214.3 / 200.8 / 104.1 | 313.5 / 313.6 / 161.8 |
| AX tree 32, SM110 defaults of 0.6.5 (Triton attention) | 2 | 94.3 / 75.7 / 45.9 | 120.6 / 126.5 / 70.4 | 186.1 / 208.3 / 112.3 | 323.4 / 311.5 / 167.6 |

Mean request time (positive is faster):

| Comparison | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| 0.6.5 defaults (Triton attention) against stock vLLM DFlash2 | +62.2 / +57.1 / +52.5% | +41.4 / +45.4 / +41.3% | +36.3 / +32.1 / +30.6% | +36.1 / +30.4 / +21.8% |
| 0.6.5 defaults against stock SGLang DFlash2 | +60.0 / +49.5 / +45.7% | +37.4 / +42.6 / +30.9% | +42.6 / +41.6 / +29.8% | +47.6 / +46.3 / +32.9% |
| 0.6.5 defaults against FlashInfer attention, two servers each | +3.6 / −1.7 / +7.9% | −2.8 / +1.8 / +7.0% | −3.0 / +2.8 / +6.6% | +1.8 / +2.0 / +3.8% |
| 0.6.4 defaults against stock vLLM DFlash2 | +55.8 / +59.0 / +41.1% | +44.8 / +41.7 / +31.6% | +39.7 / +27.7 / +21.7% | +36.8 / +27.0 / +16.3% |
| 0.6.4 defaults against stock SGLang DFlash2 | +53.8 / +51.3 / +34.8% | +40.7 / +39.0 / +21.9% | +46.2 / +36.9 / +20.9% | +48.3 / +42.5 / +27.0% |
| 0.6.4 defaults against the 0.6.3 default | +1.3 / +1.1 / +1.5% | +30.1 / +36.8 / +27.7% | +44.2 / +37.6 / +22.3% | +45.6 / +41.5 / +27.0% |
| 0.6.3 default against stock vLLM DFlash2 | +53.8 / +57.4 / +39.0% | +11.2 / +3.6 / +3.1% | −3.1 / −7.2 / −0.5% | −6.1 / −10.3 / −8.4% |

With the 0.6.4 defaults one-client outputs are identical to the 0.6.3
default on 24 of 24 prompts, and the lowest available memory during a lane
was 82.8–84.1 GB against 74.1 GB.

From 0.6.5 to 1.1.0 the Qwen3.8-27B NVFP4 tree server on SM110 also started
with `--attention-backend triton` when the launch named no attention backend.
Later versions do so only with deterministic inference, because Triton was
[much slower with long contexts](../ax-engine-sglang/README.md#attention-backend-on-jetson-thor).
The short prompts below did not show that. The comparison
with FlashInfer attention ran two servers of each in turn in one evening;
the vLLM and stock SGLang references are the servers above. A tree round
took 101.5 ms against 104.6 ms. One-client outputs equal the FlashInfer
server's on 7 of 24 prompts, so the two launches decode different text and
need different numbers of rounds: the 24 code prompts took 8–12% more
rounds at two and four clients and chat 4–5% fewer. Over the three
workloads together Triton attention was +4.1% [+0.4, +8.1] at one client,
+3.1% [−0.0, +6.1] at two, +3.1% [−0.5, +6.5] at four and +2.8% [−0.4,
+6.1] at eight (95% paired bootstrap over prompts). Per workload only chat
at one, two and four clients excludes zero, so the split by workload
belongs to these 8 and 24 prompts. With 120 prompts per family at every
client count (one server of each launch on each of two Thors) the three
workloads together were +3.2% [+1.8, +4.6], +4.9% [+3.3, +6.4], +1.6%
[+0.0, +3.2] and +1.3% [−0.3, +2.9]; code was −0.9 / +6.4 / −0.5 / +0.6%,
math +2.7 / +3.5 / +2.0 / +0.9% and chat +5.3 / +4.9 / +2.4 / +1.8%. A plain SGLang server scored the tokens of both trees: more than
0.5 nats from its choice were 1.07–1.43% of the Triton tree's tokens and
1.19–1.46% of stock SGLang's with Triton attention (its DFlash2 chain and
plain decoding), against 1.01–1.24% and 1.02–1.39% with FlashInfer
attention (ranges over a FlashInfer and a Triton reference). That default
applied with one slot, or with the replay chain rounds and batched trees
above; a launch of two or more slots without them kept FlashInfer
attention.
Thor-01 reproduced the eight-slot rows within 2%, apart from code at eight
clients with the defaults (304.1 tok/s), and with four slots the
defaults (`AX_BTREE=4`) were +27.5 / +34.4 / +25.0% at two clients and
+41.5 / +35.0 / +20.2% at four against the 0.6.3 default. The mixed and
stress check (600 requests, 0 errors) and the radix cache check (48 of 48
checkpoints) passed at four and eight slots, and again at eight slots on a
server that took Triton attention from the default.
[Thor batched trees](../results/thor_batched_trees/REPORT.md)

The Thor report also records Qwen3.5-9B BF16 with the original DFlash
drafter. Its FlashInfer follow-up changed host load, and the chain lane
overlapped a download. See the report for the conditions and the separate
Triton lanes. [Jetson Thor results](reports/2026-11-19-jetson-thor.md)

### DFlash2 draft vocabulary

Thor-01 measured an experimental 148,736-row draft head with the
Qwen3.8-27B NVFP4 checkpoint. The CUDA graph probe timed the projection
and top-k on synthetic activations. The serving benchmark compares it
with the full 248,320-row draft head using width-eight DFlash2 and
GDN replay. The flag is off by default, and the retest found no
throughput gain.

#### Graph timing retest

The 2026-11-25 retest timed every draft and verify graph call with
CUDA events. It used fixed request groups, warmed every concurrency,
and ran an incremental eligibility check. The subset draft graph was
faster than the native graph in the same server at every live batch
size. All outputs matched the full head: 80/80 per pass on B200 and
48/48 on Thor-01.

| GPU | Live requests | Draft graph saving | Share of round | Throughput change, warm servers | Tokens per verify full → subset |
|---|---:|---:|---:|---:|---|
| Thor-01 | 1 | 812–860 µs | 0.8–0.9% | −0.29% | 2.9811 → 2.9724 |
| Thor-01 | 2 | 583–595 µs | 0.6% | +0.05% | 2.9638 → 2.9553 |
| B200 | 1 | 56–59 µs | 0.4% | −2.47% to −0.46% | 3.1077 → 3.0890 |
| B200 | 8 | 46–90 µs | 0.3–0.7% | −1.47% to +0.26% | 2.9299 → 2.9299 |

The saving is below 1% of each decode round. The subset head cannot
propose an excluded token, so acceptance fell at one and two requests.
At eight requests one excluded token in any request sends the batch
to the full head; B200 used the subset in 70 of 315 such rounds. The
excluded range holds 35,568 ASCII tokens, including Markdown tokens
such as `**.` and `):**`. Throughput varied by up to 2.6% between
server launches. The first server on each host ran slower, and the
earlier +6.52% B200 C1 result came from a first full-head server.

[Graph timing, launch orders and analysis](../results/dflash_draft_vocab/REPORT.md#fixed-code-retest-with-graph-timing)

#### Earlier slot-refill runs

Thor-01 first measured +0.14–0.86% at C1 and stayed within 0.11%
of the full-head throughput at C2. All 16 greedy outputs matched
at both concurrencies in both launch orders.

![DFlash2 draft vocabulary throughput change in both launch orders for the slot-refill runs and the fixed-group B200 retest.](figures/dflash-draft-vocab-serving.svg)

#### B200 C8 retest

The first test refilled client slots as requests finished. In the retest,
SGLang admitted eight pretokenized requests together and finished
each group before starting the next. The retest repeated the same
16 prompts five times per lane.

| Request arrival | First lane | Full tok/s | Subset tok/s | Change | Exact outputs |
|---|---|---:|---:|---:|---:|
| Slot refill | Full head | 933.75 | 956.69 | +2.46% | 14/16 |
| Slot refill | Subset | 1,112.55 | 956.45 | −14.03% | 1/16 |
| Fixed groups | Full head | 1,269.97 | 1,265.19 | −0.38% | 80/80 |
| Fixed groups | Subset | 1,284.16 | 1,283.03 | −0.09% | 80/80 |

The refill control reached full batches in 26 rounds in the first order
and 56 in the reverse order. All four fixed-group runs recorded 315
full batches and 2.930 output tokens per verification. The subset ran
in 70 of those 315 full batches in each order.

[B200 batch counts and reproduction flags](../results/dflash_draft_vocab/REPORT.md#b200-retest-with-fixed-request-groups)
[All three GPUs, both launch orders, and reproduction commands](../results/dflash_draft_vocab/REPORT.md)

### FP8 verification projections

The Thor-01 (SM110) probe timed the default cuBLAS tactic and the fastest
bit-exact candidate on synthetic E4M3 inputs. Each pair below shows
default → candidate median CUDA graph time per projection. Percentages
are medians of three paired time reductions.

![Thor-01 time reductions for bit-exact GDN QKVZ and attention QKV candidates against default cuBLAS, measured on synthetic CUDA inputs.](figures/thor-01-fp8-projection-time.svg)

| Verification rows | GDN QKVZ (µs) | Time reduction | Attention QKV (µs) | Time reduction |
|---:|---:|---:|---:|---:|
| 48 | 340.45 → 324.62 | 4.65% | 298.29 → 284.72 | 4.55% |
| 64 | 350.07 → 334.34 | **4.49%** | 312.32 → 294.06 | **5.88%** |
| 96 | 334.06 → 331.89 | 0.62% | 302.93 → 298.91 | 1.70% |
| 128 | 339.12 → 336.51 | 0.84% | 309.77 → 306.19 | 1.07% |

The probe excluded 32 of 182 candidate and shape combinations after
they changed BF16 output bits. The timing comparison covers individual
projections on Thor-01.
[Tactics, software versions, and workload](../results/fp8_verify_tactics/REPORT.md#thor-01-synthetic-cuda-measurements) · [Benchmark commands](../benchmarks/sglang/README.md#dflash2-fp8-verification-tactics)

## Qwen3.8-Flash-Next BF16 · MTP

BF16 weights are about 360 GB. Two B200s served `Qwen/Qwen3.8-Flash-Next`
with tensor parallelism of 2. The PLE table stayed in pinned host memory.
Package 0.5.1, SGLang 0.5.23, 24 greedy prompts per workload, a 256-token
limit, and two passes. Cells are code / math / chat output tok/s. This is
not the 128-token single-GPU retest.

![Two B200s, Qwen3.8-Flash-Next BF16. Stock vLLM MTP3 leads at four and sixteen clients. AX MTP7 leads code and math at one client.](figures/b200x2-flash-next-bf16-throughput.svg)

| Clients | Stock SGLang MTP3 | Stock vLLM MTP3 | AX MTP7 |
|---:|---:|---:|---:|
| 1 | 406.7 / 430.3 / 336.9 | 508.9 / 483.5 / **369.5** | **535.9 / 506.6** / 303.8 |
| 4 | 877.1 / 979.5 / 754.3 | **1,260.3 / 1,270.7 / 945.0** | 943.2 / 1,029.8 / 654.3 |
| 16 | 1,042.3 / 2,117.8 / 1,599.7 | **2,589.4 / 2,671.9 / 1,943.0** | 2,078.6 / 2,230.6 / 1,443.4 |

Mean acceptance length was 3.93 / 3.50 / 2.64 for stock SGLang MTP3,
3.92 / 3.52 / 2.62 for stock vLLM MTP3, and 7.40 / 5.56 / 3.12 for AX
MTP7. The two MTP3 lanes accepted the same number of tokens per verify.
Stock autoregressive rows are in the report. TensorRT-LLM 1.4.0rc3 loaded
the checkpoint but failed in the first decode step: its Flash Next
attention kernel JIT could not find `cuda.h`.
[Two-B200 report](../results/cross_engine_2026-11-25/REPORT.md#two-b200-gpus-qwen38-flash-next-bf16)

### Prefill CUDA graphs on two B200s

The SGLang lanes above ran with `--disable-prefill-cuda-graph`. A second two-B200 pod reran them with
SGLang's default prefill CUDA graphs, alongside stock vLLM MTP3. Cells pool every pass (four for the
graphed MTP lanes and vLLM, two otherwise):

![Two B200s on one pod: stock SGLang MTP3 with eager and graphed prefill, stock vLLM MTP3 and AX MTP7.](figures/b200x2-flash-next-bf16-prefill-graph.svg)

| Clients | Stock SGLang MTP3, eager prefill | Stock SGLang MTP3 | Stock vLLM MTP3 | AX MTP7 |
|---:|---:|---:|---:|---:|
| 1 | 309.0 / 353.0 / 285.5 | 418.2 / 409.3 / **319.2** | 364.7 / 440.1 / 314.6 | **549.4 / 505.7** / 311.1 |
| 4 | 544.3 / 705.5 / 572.6 | 969.9 / 948.2 / **781.1** | 884.3 / **1,126.1** / 777.3 | **1,073.5** / 1,090.0 / 679.0 |
| 16 | 752.0 / 1,567.3 / 1,125.0 | 1,932.9 / 2,127.4 / 1,565.9 | **2,096.2** / 2,432.1 / **1,679.6** | 1,978.8 / **2,490.2** / 1,442.4 |

First-token time at one and four clients fell from 0.20-0.33 s to 0.08-0.11 s. Every prefill stalls
the running decode batch, so eager prefills cost most at four and sixteen clients. AX MTP7's pooled
C16 code cell includes a first pass that compiled kernels (1,362.5 tok/s); its other passes ran at
2,040.7-2,507.5. This pod was slower than the first for both engines, and pass-to-pass spread reached
25-45% in some cells. The launcher now notes the cost when a speculative launch outside the parity
path passes `--disable-prefill-cuda-graph`; the 27B routes on an RTX PRO 6000 lost 16-34% at eight
clients to it ([27B prefill graphs](#rtx-pro-6000-prefill-cuda-graphs)).
[Prefill-graph report](../results/b200x2_flash_next_prefill_graph/REPORT.md)

An earlier two-B300 TP2 run used package 0.2.0, the same prompt file, and
the second pass only. B300 is not a recorded board on the platform list.
[Two-B300 report](../results/b300-flash-next-bf16/REPORT.md)

## Qwen3.8-Flash-Next NVFP4 · MTP

Flash Next uses SGLang MTP with the add-on's QSA fix. Its comparison uses
stock MTP3 as the speculative baseline.

### H200 Flash Next

On one H200 only stock vLLM loaded the NVFP4 checkpoint, through its FP4
Marlin fallback. MTP3 reached 259.9 / 247.1 / 246.1 tok/s at one client
and 846.4 / 727.1 / 710.0 at eight, with 3.8 / 3.4 / 2.6–2.7 tokens per
verify. SGLang 0.5.23 ran out of memory while repacking the 512 experts
for Marlin (138 GB allocated with the PLE table on the host), so the
SGLang and AX lanes did not run.
[H200 Flash Next](../results/cross_engine_2026-11-25/REPORT.md#h200-qwen38-flash-next-nvfp4)

### RTX PRO 6000 Flash Next serving retest

Both passes used the same prompts, 128 greedy output tokens per request,
and pinned-host FP8 PLE. Each pass used eight prompts per workload at C1
and 24 at C8. Values are code / math / chat output tok/s pooled over both
passes.

![RTX PRO 6000 Flash Next NVFP4 throughput by serving route and workload at one and eight clients.](figures/rtx-pro-6000-flash-next-nvfp4-throughput.svg)

| Clients | Stock AR | Stock MTP3 | AX MTP3 | AX MTP7 |
|---:|---:|---:|---:|---:|
| 1 | 83.1 / 83.8 / 83.7 | 183.5 / 164.1 / 134.0 | 182.1 / 164.8 / **135.0** | **218.9** / **174.0** / 114.7 |
| 8 | 414.1 / 421.5 / 399.3 | 679.0 / **582.6** / **455.4** | 594.2 / 572.4 / 405.5 | **728.0** / 542.7 / 356.5 |

At C8, AX MTP7 was 7.2% faster than stock MTP3 on code. Stock MTP3 led
math and chat. Both MTP3 routes reached 458.22 tok/s in their second
chat pass.
[RTX PRO 6000 setup and complete pass results](../results/blackwell_nvfp4_serving_retest/REPORT.md#rtx-pro-6000-qwen38-flash-next-nvfp4)

### B200 Flash Next serving retest

The B200 used the same prompts and 128-token output budget as the RTX
PRO 6000 retest. Values are code / math / chat output tok/s pooled over two
streamed passes.

![B200 Flash Next NVFP4 throughput for AR, MTP3, AX MTP3, and AX MTP7 at one and eight clients.](figures/b200-flash-next-nvfp4-serving-retest.svg)

| Clients | Stock AR | Stock MTP3 | AX MTP3 | AX MTP7 |
|---:|---:|---:|---:|---:|
| 1 | 136.9 / 136.4 / 130.6 | 304.9 / 273.3 / **223.4** | 302.8 / 270.9 / 213.3 | **389.7** / **297.1** / 208.9 |
| 8 | 614.7 / 717.4 / 594.2 | 720.7 / 947.0 / 684.5 | 745.1 / 976.8 / **715.4** | **1,126.9** / **978.8** / 607.5 |

AX MTP7 led code at both concurrencies. AX MTP3 led C8 chat with
715.4 tok/s and 1.94 s p95 request latency.
[B200 setup, pass rates, and exact-output counts](../results/blackwell_nvfp4_serving_retest/REPORT.md#b200-qwen38-flash-next-nvfp4)

### One B200

In the second B200 pass at
concurrency one, each lane used greedy decoding with a 256-token output
limit. Rates are in output tok/s.

![B200 Flash Next NVFP4 throughput for stock SGLang AR, stock MTP3 and add-on MTP7, with code, math and chat shown separately.](figures/b200-flash-next-mtp-throughput.svg)

| Workload | Stock SGLang AR | Stock SGLang MTP3 | SGLang MTP7 + ax-engine-sglang QSA fix |
|---|---:|---:|---:|
| Code | 204.9 | 435.2 | 547.9 |
| Math | 212.5 | 432.3 | 487.7 |
| Chat | 211.7 | 334.4 | 296.8 |

The wider MTP window improved code and math in this pass, while stock MTP3
had higher chat throughput. The report includes both passes, time to first
token and multi-client results. [B200 Flash Next release benchmark](reports/2026-11-18-b200-v0.1.1.md)

### Two Jetson Thor hosts

SGLang 0.5.23 served the RadixArk NVFP4 checkpoint with two pipeline stages,
one on each Linux arm64 host. The single-request runs used FlashInfer CUTLASS
for NVFP4 MoE and a 2.5 GbE link between hosts. Rates are in output tok/s.

![Flash Next throughput across two Jetson Thor hosts, including stock AR, stock MTP3, and the QSA fix with MTP3 and MTP7.](figures/jetson-thor-flash-next-mtp-throughput.svg)

| Workload | Stock SGLang AR | Stock SGLang MTP3 | MTP3 + ax-engine-sglang QSA fix | MTP7 + ax-engine-sglang QSA fix |
|---|---:|---:|---:|---:|
| Code | 18.3 | 32.0 | 33.3 | **43.1** |
| Math | 19.0 | 32.4 | 32.5 | **37.5** |
| Chat | 19.2 | 24.8 | **25.7** | 22.8 |

The two add-on routes used a 16-slot QSA pending ring. MTP7 gave the highest
code and math throughput. The MTP3 add-on route led the four measured chat
lanes. [Thor Flash Next configuration and accepted tokens](reports/2026-11-19-jetson-thor.md#5-qwen38-flash-next-nvfp4-over-two-thors)

### One Jetson Thor with adaptive MTP

One Thor served the NVFP4 checkpoint with its FP8 PLE table on local NVMe.
Each cell gives output tok/s at one and four concurrent requests.
All configurations used the same 48 greedy prompts per workload and a
256-token output limit.

![Single-Thor Flash Next NVFP4 throughput for stock MTP on SGLang, vLLM and TensorRT Edge-LLM, and adaptive MTP with the add-ons.](figures/jetson-thor-single-flash-next-adaptive-mtp.svg)

| Configuration | Code | Math | Chat |
|---|---:|---:|---:|
| TensorRT Edge-LLM 0.12.0 AR | 17.3 / 49.1 | 17.2 / 51.5 | 17.5 / 50.1 |
| TensorRT Edge-LLM 0.12.0 MTP3 | 37.2 / 89.8 | 34.7 / 90.3 | 26.4 / 67.0 |
| Stock SGLang MTP3 | 42.3 / 96.2 | 38.8 / 92.2 | 28.9 / 65.4 |
| Stock vLLM MTP3 | 42.4 / 101.0 | 41.2 / 101.5 | 31.3 / 75.8 |
| SGLang adaptive MTP + ax-engine-sglang + 64k draft vocabulary map | 59.8 / 123.3 | 49.1 / 103.1 | 33.6 / 70.5 |
| vLLM adaptive K + ax-engine-vllm + NVFP4 draft lm_head | **62.4 / 131.4** | **53.3 / 117.2** | **36.9 / 82.7** |

The AX vLLM lane used QSA block alignment and selected three, five,
or seven draft tokens from observed acceptance. The default adaptive
policies scored slightly higher than the Optuna-selected policies on
the held-out workloads. On full HumanEval and GSM8K, the AX vLLM lane
matched vLLM AR's accuracy (0.963 / 0.961) and finished in 4,625 seconds
versus 8,773 seconds for AR.

Edge-LLM served `nvidia/Qwen3.8-Flash-Next-NVFP4` with in-flight batching
(batch 4) and the cached PLE table. The RadixArk checkpoint used by the
SGLang and vLLM rows failed to load in Edge-LLM with a CUDA
`misaligned address` error. Edge-LLM MTP3's geomean was 51.4 tok/s, 6%
below stock SGLang MTP3's 54.9. Flash Next BF16 (about 360 GB) does not
fit one Thor and was not run.
[Edge-LLM lanes](../results/edgellm_thor/REPORT.md#qwen38-flash-next-nvfp4-concurrency-1-and-4)
[Single-Thor setup, all lanes, Optuna and the QSA fix](reports/2026-11-21-flash-next-single-thor.md)

## Jetson Thor MiniMax M2.7 NVFP4

On one two-host PP2 replica, AX Engine 1.0.0 with W8A16 attention reached
21.92 / 33.26 / 49.60 output tok/s at one, two and four clients. The matched
stock SGLang 1.0.0 rates were 17.45 / 28.43 / 40.26. Both used the same
10 GbE QSFP lane, FP4 target, BF16 KV cache and greedy autoregressive workload.
This speed comparison is for an opt-in attention precision change.
[Table, chart, first-token latency and quality](../results/minimax_thor_speed/REPORT.md#pp2-autoregressive-serving-with-w8a16-attention) ·
[Run the MiniMax profile](minimax-thor.md)

## Reproduce

- [Run the GeForce RTX 5090 comparison](../results/rtx_5090_27b_nvfp4/REPORT.md#reproduce-the-comparison).
- [Run the RTX three-route comparison](../results/rtx_27b_nvfp4_speed/REPORT.md#launch-the-measured-configurations).
- [Run SGLang benchmarks and serving checks](../benchmarks/sglang/).
- [Validate benchmark records](../contracts/benchmark-result-v1.schema.json).
