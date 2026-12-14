# GPU time in AX tree verification on Jetson Thor

At four requests, the mean summed GPU time for Gated DeltaNet (GDN)
projection and convolution fell from **10.97 ms to 7.37 ms** per
verification across 48 layers in the profiled graph. A separate trace
showed the host had stopped waiting for sequence lengths before building
a batched attention mask. The traces cover GPU work inside verification rounds.
Throughput and request latency require separate unprofiled server runs.

We used Qwen3.8-27B NVFP4 with DFlash2 on SGLang 1.0.0, 32 nodes, 16
draft positions, Triton attention and BF16 KV. The original code is
`194721900035`. The first tuning, `3db49b86aac6`, changes length
handling, tree building and the final GDN projection. The integrated
build, `7b4cc9d625d6`, also changes convolution and writes of accepted
state. The traces come from host 2. The kernel comparisons use both
120 W systems, one GPU at a time, Torch 2.14.1+cu130, Triton 3.8.0,
FlashInfer 0.7.4 and driver 595.78.

## Device traces

### Synchronization before target verification

We profiled the middle pass of a fixed C1, C4, C1 sequence with
10, 20 and 10 requests for 64 tokens. In the original build a
device-to-host copy and a CUDA synchronization appeared between
lattice construction and mask construction in **69 of 69 batched
rounds**. The two revised builds used a capacity bound on the host
and exact lengths on the device. Each had **zero** such transfers
and waits in 69 rounds, and matched all 40 original token sequences.
Across the entire capture, copies to the host fell from 333 (42,636 bytes)
to 264 (40,596 bytes). [Transfer counts](../../docs/reports/data/2026-12-14-thor-tree-verify/validation.json)

We correlated the CUDA API calls of the worker thread with graphs,
individual kernels and copies on the GPU. The table shows medians in
milliseconds. There were 56 complete rounds of four requests, 13 of two
or three and 50 single-request tails in each C4 capture.

| Actual requests | Build | Lattice | Target graph | State update | Draft graph | Uncovered time | Whole GPU span |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Original | 0.344 | 79.341 | 1.561 | 17.523 | 0.060 | 100.803 |
| 1 | First tuning | 0.342 | 79.525 | 1.587 | 17.444 | 0.058 | 100.881 |
| 1 | Integrated | 0.340 | 78.803 | 1.211 | 17.577 | 0.058 | 99.979 |
| 4 | Original | 1.181 | 99.929 | 6.536 | 19.370 | 4.790 | 134.438 |
| 4 | First tuning | 0.704 | 96.945 | 6.546 | 19.114 | 0.057 | 126.628 |
| 4 | Integrated | 0.704 | 96.058 | 4.997 | 18.861 | 0.057 | 123.760 |

The [GPU span](../../docs/reports/data/2026-12-14-thor-tree-verify/round-gpu.json)
runs from the first attributed device operation to the last in a round.
Uncovered time sums the gaps between the union of these operations. This
excludes intervals between rounds, misses work from other threads and
cannot resolve idle time inside a graph. It does not directly measure
Python time. The medians cover selected phases and cannot be added.

### Where the target graph spends its time

On host 2 we enabled CUDA graph node tracing in Nsight Systems 2026.4.1.
Only the middle C4 pass was profiled. Each server handled ten C1 prompts,
twenty C4 prompts submitted in fixed groups, then the ten C1 prompts again,
with 24 greedy output tokens apiece. Both revised builds matched all 40
responses from the original. The 18 full batches and 15 single-request
tails below are rounds of verification within that C4 pass. The other
rounds had two or three active requests.

| Actual requests | Build | Median sum of target kernel times | Mean GDN finish | Mean convolution | CUTLASS share |
|---:|---|---:|---:|---:|---:|
| 1 | Original | 81.64 ms | 1.98 ms | 1.03 ms | 88.94% |
| 1 | First tuning | 80.90 ms | 1.47 ms | 1.03 ms | 89.41% |
| 1 | Integrated | 80.34 ms | 1.47 ms | 0.83 ms | 89.59% |
| 4 | Original | 101.38 ms | 7.37 ms | 3.59 ms | 74.44% |
| 4 | First tuning | 98.64 ms | 4.61 ms | 3.60 ms | 76.42% |
| 4 | Integrated | 97.68 ms | 4.61 ms | 2.76 ms | 76.98% |

We assigned kernels to the worker's NVTX ranges using CUDA runtime launch
correlations. All kernels in the target verification ranges were graph
nodes. The means sum 48 layer calls per round. The last column divides
summed device-kernel durations for the identified CUTLASS GEMMs by summed
kernel durations in the target verification range. The integrated graph
at four requests had 128 FP8 calls (32.51%) and 129 FlashInfer NVFP4 calls
(44.47%). The latter include the final vocabulary projection. We used
demangled names to separate these operations because all share the short
name `device_kernel`.

The [node data](../../docs/reports/data/2026-12-14-thor-tree-verify/gpu-node-shares.json)
also cover draft verification, lattice construction and KV append. At four
requests their integrated medians were 18.87 ms, 0.74 ms and 1.61 ms.
These measurements include profiling overhead, exclude gaps and can count
concurrent work more than once. Use the unprofiled serving results to
estimate user-visible latency and throughput.

## GPU work on identical inputs

These are CUDA event timings, separate from server throughput. The tests
alternate the old and selected kernels on the same GPU. Each cell is the
percentage reduction in time, computed from the geometric mean of the
eight ratios of new to old median time, one per batch size from 1 to 8.
The three operations run at different frequencies, so each percentage
applies to its row alone. The [measurements](../../docs/reports/data/2026-12-14-thor-tree-verify/system-compiler.json)
use the same CUDA 13.0 assembler as the service. We observed less time on
all 96 comparisons across operations, hosts and shapes.

| Component | 16 nodes, host 1 | 16 nodes, host 2 | 32 nodes, host 1 | 32 nodes, host 2 |
|---|---:|---:|---:|---:|
| GDN preparation, inverse and finish | 3.92% | 4.37% | 24.35% | 24.94% |
| Convolution and history windows | 16.68% | 16.97% | 19.46% | 19.76% |
| Accepted state, all 48 layers | 20.79% | 20.55% | 20.72% | 20.77% |

**GDN verification.** Only the final projection changed. Four warps work
on 64 value columns for most shapes, or 128 columns for 32 nodes with
4–8 requests. Preparation and the triangular inverse retain their launch
and arithmetic order. Across 2,304 layer checks, outputs, keys, values
and gains matched bit for bit. An [earlier sweep](../../docs/reports/data/2026-12-14-thor-tree-verify/gdn-tuning.json)
found that changing the inverse could change the saved values. We timed
full batches. Each of 15 samples covered eight replays of eight layers.
The host seeds were 42 and 142 plus nodes and batch size.

**Convolution.** A warp shares weights across four nodes of a 64-channel
block. Each node still follows its own ancestry. The measured input is
the bias-free BF16 projection with 10,240 channels and a row pitch of
16,384 elements. The histories use three columns. We tested negative
slots, changed ancestors, shuffled slots and checked the whole window on
each replay. All 2,304 layer checks matched the one-node implementation,
including padding. The [initial sweep and sentinel tests](../../docs/reports/data/2026-12-14-thor-tree-verify/convolution.json)
separate the slot fix from timing the grouped launch. The production
benchmark uses the GDN sampling schedule above, with seeds 642 and 742
plus nodes and batch size.

**Accepted state.** The 16 × 128 tile writes an entire value dimension
for each group of 16 keys. Adjacent thread blocks work on the same head.
The path, 32-position reduction, FP32 pool and TF32x3 dot stay the same.
The second endpoint for a tracked prefix keeps its 32 × 32 tile. An
[exploratory sweep](../../docs/reports/data/2026-12-14-thor-tree-verify/snapshot.json)
screened 65 variants and narrowed the search for a 48-layer retest.
We compared all slots as 32-bit words for six cases per shape.
All 192 checks matched. We restored the same initial state before
each timed sample of three replays. The table uses 192 warmup replays
divided by batch size, 15 interleaved samples per kernel and seeds
342 and 442 plus nodes and batch size.

### Lattice construction

For the batched [tree builders](../../docs/reports/data/2026-12-14-thor-tree-verify/builder-compiler.json),
CUDA graph time fell by 38.27% and 38.22% on the two hosts. This is the
reduction from the geometric mean of nine ratios for 2, 4 and 8 requests
and 16, 32 and 64 nodes. All 576 comparisons matched. With one request,
the service uses a compiled builder. Across those three node counts, its
graph times were 0.42% shorter on host 1 and 0.42% shorter on host 2.
All 768 comparisons matched.

The checks covered tokens, depths, parents, ancestry, first child, next
sibling and convolution indices, including ties and masked branches. We
used 15 lattice positions, 16 candidates and temperature 1.55. The input
seed was 42 plus node count for compiled builders and 42 plus node and
request counts for batched builders. Each CUDA event pair covered 50 graph
replays. Timings used 16 alternating sample pairs for each compiled shape
and 12 for each batched shape. Input generation was outside the graph.

## Compiler and matrix multiplication checks

In the service, FlashInfer selected the system CUDA 13.0 assembler.
Standalone Triton used its bundled CUDA 13.3 by default. The early
GDN, convolution and state sweeps used CUDA 13.3. The two assemblers
reserved 28 and 38 local words per thread respectively for the wide
projection. On each host we checked the 33,536 bytes of the baseline
projection's executable section from the repeated sweep against the
service. They matched exactly. [Compiled kernels](../../docs/reports/data/2026-12-14-thor-tree-verify/isa.json)

The wide projection used 255 registers per thread. We tried
[28 changes](../../docs/reports/data/2026-12-14-thor-tree-verify/spill-system.json)
to the order of computation, tiling and compiler settings. Four changed
BF16 outputs. All 24 others took longer on average across batches 4–8
on both hosts. The variant that eliminated spills increased shared
memory by 4,104 bytes and cost 0.45% and 0.18% more time for the three
GDN stages. We kept the tuned Triton code. This experiment tests
compiler-generated code only. It leaves the performance of handwritten
assembly unknown.

Since matrix multiplication dominated the target graph, we also screened
[existing implementations](../../docs/reports/data/2026-12-14-thor-tree-verify/gemm-checks.json)
on synthetic inputs with the same matrix dimensions. These tests cover
15 shapes in each precision and require BF16 output bytes to match in
eager execution and CUDA graph replay. They do not establish accuracy on
real model inputs or measure serving speed.

- **FP8.** Of 195 combinations of a shape and a candidate from FlashInfer
  cuBLAS or Torch, 173 produced at least one different BF16 word from
  `sgl_kernel.fp8_scaled_mm`. Eight shapes had no exact alternative, even
  with scales repeated to suit the APIs. We retained the existing runner.
- **NVFP4.** The FlashInfer CUTLASS runner selected tactic `-1`, which
  resolves to index 0 in the tested implementation. On host 1 all 480
  combinations of 32 tactics and 15 shapes matched. Across the five row
  counts, index 0 had the lowest geometric mean time ratio for the
  gate/up and vocabulary projections. For the down projection index 26
  took 0.68% less time than the default.
  On host 2 a retest with new inputs, reversed row-count order and
  16 interleaved pairs found that index 26 took **0.87% longer**.
  Reusing the fastest setting for every individual shape from host 1
  changed average time by +1.03%, +0.48% and −0.27% respectively for
  gate/up, down and vocabulary projections. We kept the default.

See the [review and decision record](../../docs/decisions/2026-12-14-tree-verification.md)
for the alternatives proposed by Kimi Code, agy, Grok and Muse. The
[benchmark commands](../../benchmarks/sglang/README.md#gdn-tree-kernels-on-jetson-thor)
reproduce the three selected launch comparisons on GPU without model
weights. Add 100 to each seed on the second host.
