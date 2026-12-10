# MiniMax M2.7 NVFP4 throughput follow-up on Thor

The [opt-in W8A16 autoregressive profile](#pp2-autoregressive-serving-with-w8a16-attention)
is the fastest measured AX route in this report at one, two and four
concurrent clients. The earlier EAGLE3 and topology rows are retained as
controls and use different decoding or link settings where noted.

The [matched eager comparison](../minimax_thor_nvfp4/REPORT.md) measured
6.42 single-client and 31.23 four-client output tok/s for AX, versus
16.74 and 38.04 for vLLM 0.34.0. The eager comparison also showed why
an isolated four-client gap is not a regression claim. Reversing the
boot order reduced the AX versus stock gap from 7.9% to 0.7%.

Keep the two 120 W Thor systems, pinned NVIDIA M2.7 NVFP4 checkpoint,
PP2/TP1, 10GbE NCCL socket path, BF16 KV, four request slots and fixed
token-ID workload. Each lane uses two warm-up windows followed by four
timed passes in C1, C4, C4, C1 order, with eight requests and exactly
64 output tokens per request per pass. Exclude startup and warm-up.
Compare both C1 and C4 and report first-token latency alongside throughput. A win over the
previous eager numbers is directional, not a win over tuned vLLM or
stock SGLang using the same available optimizations.

The target, image digests and host setup are pinned in the
[baseline report](../minimax_thor_nvfp4/REPORT.md#pinned-inputs). In
the SGLang CUTLASS controls, use Triton attention, 512-token prefill
chunks, an 8,192-token total KV budget, a 4,096-token context limit
and at most four running requests. Disable radix caching, scheduler
overlap, prefill CUDA graphs and FlashInfer autotuning. Enable
decode CUDA graph capture at batch sizes 1, 2 and 4. The native
PP communication overlap flags below are separate from scheduler
overlap. In the vLLM graph control, use `FULL_DECODE_ONLY`
capture at the same batch sizes, a 4,096-token batch budget and
a 2 GiB BF16 KV cache per worker.

## Measured screen

| Configuration | C1 output tok/s | C4 output tok/s | C1 median TTFT | C4 median TTFT |
|---|---:|---:|---:|---:|
| AX with native decode CUDA graphs and FlashInfer CUTLASS | 17.31 | 40.26 | 428 ms | 662 ms |
| AX with native decode CUDA graphs and Marlin FP4/MoE | 17.29 | 39.03 | 544 ms | 769 ms |
| AX with native decode CUDA graphs, CUTLASS, and native PP overlap options | 17.41 | 43.55 | 420 ms | 677 ms |

Relative to the initial eager AX run, enabling decode graphs with capture
sizes 1, 2 and 4 improved C1 throughput by 2.70× and C4 by 28.9%. The
rank logs show replay rather than eager fallback. The candidate uses no
AX-specific kernel change. It is 3.4% and 5.8% above the earlier eager
vLLM throughputs and must still be compared against vLLM with graph
replay enabled and against stock SGLang with the same decode settings.

Switching both the FP4 linear and MoE backends to Marlin preserved C1
throughput but reduced C4 throughput and increased median TTFT at both
levels. The screen does not establish which of the two backend switches
caused the difference. It does show that this paired Marlin setup is
not an improvement over the measured CUTLASS graph configuration.

The combined native PP flags `SGLANG_PP_COMM_OVERLAP=1` and
`SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD=1` increased C4 throughput
by 8.2% over the same CUTLASS graph screen, with nearly unchanged C1.
The comparison does not isolate the contribution of each flag. The
optimized stock control must have access to both flags too.

## Graph-enabled controls

| Configuration | C1 output tok/s | C4 output tok/s | C1 median TTFT | C4 median TTFT |
|---|---:|---:|---:|---:|
| Stock SGLang with decode graphs, CUTLASS and native PP overlap options | 17.46 | 42.72 | 420 ms | 675 ms |
| Stock SGLang, same options on a second boot | 17.32 | 39.98 | 427 ms | 650 ms |
| AX TP1 Q/K RMSNorm fusion, same native graph, CUTLASS and PP options | 17.50 | 43.39 | 421 ms | 663 ms |
| vLLM 0.34.0 with full decode-only CUDA graphs | 17.01 | 38.67 | 503 ms | 828 ms |
| AX PP2 EAGLE3, three draft steps, 200K draft vocabulary | 17.42 | 25.66 | 447 ms | 793 ms |
| AX PP2 EAGLE3, one draft step, 32K draft vocabulary | 18.92 | 27.92 | 445 ms | 714 ms |
| AX PP2 EAGLE3, same one-step setup on a second boot | 18.82 | 27.97 | 443 ms | 649 ms |
| AX PP2 EAGLE3, one-step 32K with one extra native PP slot | 18.69 | 32.77 | 443 ms | 676 ms |
| AX PP2 EAGLE3, one-step 32K with relay-only tail and no extra slot | 19.15 | 27.69 | 439 ms | 659 ms |
| AX PP2 EAGLE3, one extra native PP slot and request limit eight | 18.71 | 32.47 | 445 ms | 695 ms |
| AX PP2 EAGLE3, two draft steps and one extra native PP slot | 18.96 | 31.81 | 442 ms | 648 ms |
| AX PP2 EAGLE3, one step, extra native PP slot and 34/28 layers | 18.53 | 33.45 | 453 ms | 665 ms |
| AX PP2 EAGLE3, eight-request limit and 2,048-token prefill chunks | 18.63 | 31.27 | 449 ms | 640 ms |
| AX PP2 EAGLE3, 2,048-token chunks and exact size-three graph | 18.50 | 32.65 | 441 ms | 642 ms |

![On two Jetson Thor hosts, AX Engine v1.0.0 with one-step EAGLE3 leads the selected stock SGLang v1.0.0 and vLLM v0.34.0 controls at one client, but trails them at four.](../../docs/figures/dual-thor-minimax-m27-nvfp4.svg)

The stock control completed all timed passes on the same socket path. It
is close to the AX-enabled native screen and rules out attributing that
screen's gain over eager SGLang to AX itself. The original stock quality
command failed before reaching the server because it was quoted as one
SSH argument. We retain the valid timed passes. The second stock boot
confirmed all 8/8 answers correct and complete at C1 and at C4, after
the timed passes closed.

The fused lane was 0.3% above the first optimized stock C1 result and
1.6% higher at C4, but did not exceed both rates from the preceding native
AX screen. In the second stock boot, pooled C4 throughput was 6.4% below
the first boot. The two C4 passes in that boot ran at 42.57 and 37.68
tok/s. These are separate boots with observable variation. This does
not establish a stable end-to-end improvement from the fusion.

Both vLLM ranks completed full decode graph capture. The timed
configuration retains BF16 KV and the same completion workload. The
fused AX route led this vLLM configuration by 2.9% at C1 and 12.2% at
C4, while stock SGLang with native tuning also led at both levels. The
difference against vLLM is not evidence of a repeatable AX-only gain.

## Separating native tuning, AX code and quality

The [review brief](../../docs/reviews/2026-12-10-minimax-thor-speed-qa-brief.md)
and reviews by [Grok](../../docs/reviews/2026-12-10-minimax-thor-speed-qa-grok.md),
[Muse](../../docs/reviews/2026-12-10-minimax-thor-speed-qa-muse.md), and
[AGY](../../docs/reviews/2026-12-10-minimax-thor-speed-qa-agy.md) agree that
graph replay and the NVFP4 MoE backend should be isolated before attributing
throughput to an AX change. Grok and Muse ranked Marlin first because it
is the weight-only route from the prior vLLM run. AGY ranked graph replay
first. All three consider PP communication overlap primarily a concurrency
test, and consider the proposed Q/K fusion a smaller independent change.

The opt-in `AX_MINIMAX_QKNORM` candidate reads strided Q/K directly and
combines their TP1 RMSNorm reductions and weighted output into one launch.
Its CUDA test compares fresh contiguous outputs with the pinned native
implementation, including CUDA graph replay. Supported shapes and dtypes
are guarded, and the default is off. No end-to-end gain is claimed without
an actual paired measurement.

Both Thor devices passed the CUDA test against the pinned SGLang 1.0.0
implementation. Q and K outputs were bitwise equal in the tested layouts,
including strided projections, contiguous tensors, BF16 and FP32 norm
weights, and graph replay. This is a kernel-level result. The actual
throughput comparison still uses a separate optimized stock boot.

In addition to capped generation, compare complete chat answers with EOS
enabled on objectively scored questions. Preserve the number of truncated
and incorrect answers. This small screen is a check for obvious damage,
not a general claim about MiniMax quality.

The fused route and vLLM each answered 8/8 correctly at C1 and 8/8 at C4,
with all responses complete. Native SGLang returned inline thoughts
terminated by `</think>`.
That format requires scoring the explicit final answer, not the whole
message. We kept the original response receipts and applied the same
final-answer rule to every engine. The quality workload ran only after
the timed throughput passes closed.

The fused and stock routes also matched all 16 timed C1 text digests.
At C4 the two routes matched 6/16, while repeat agreement within each
route was only 4/8. Those prefix differences are not a quality score.

The 768-token open-answer pilot completed just one of six stock
answers. With the same greedy settings at 2,048 tokens, stock
completed two of six. The MiniMax chat template emits its opening thought
marker in the prompt. An unfinished thought can therefore arrive as
unmarked response text. Exclude truncated answers from judging, report
their counts, and keep the same token cap and sampling policy for both
lanes. At 2,048 tokens, the repeated one-step candidate also completed
two of six. Both lanes finished the same two prompts, correctly giving
the three retry intervals and sticking to the supplied backup facts.
The same other four prompts hit the limit in both lanes. These results
do not show an AX-specific failure, but four matched truncations are
not evidence of broad quality parity. The
[publisher's inference guidance](https://huggingface.co/MiniMaxAI/MiniMax-M2.7#inference-parameters)
recommends temperature 1.0, top-p 0.95 and top-k 40 for a separate
sampled quality run. This does not change the timed greedy workload.

The matched sampled run used those settings, seed 42, four clients,
and a 2,048-token cap per answer. Stock completed 3/6 answers and
one-step AX EAGLE3 completed 4/6. Reviewers received only the prompts
and visible final answers with balanced anonymous A/B labels. All
three reviewers judged three pairs substantively tied, credited AX
with answering the index question that stock truncated, and found
that neither engine completed the cache or Traditional Chinese
prompt. They found no major factual errors in the completed answers.
The AX labels by brief order were B, B, A, A, A, B. This is a
small, single-seed quality screen and does not establish general
quality superiority.
[Blind brief](../../docs/reviews/2026-12-10-minimax-sampled-blind-qa-brief.md),
[Grok](../../docs/reviews/2026-12-10-minimax-sampled-blind-qa-grok.md),
[Muse](../../docs/reviews/2026-12-10-minimax-sampled-blind-qa-muse.md),
and [AGY](../../docs/reviews/2026-12-10-minimax-sampled-blind-qa-agy.md).

## PP2 EAGLE3 candidate

The SGLang 1.0.0 PP validation admits native EAGLE but not EAGLE3 in the
aggregate relay. MiniMax also captures EAGLE3 features only at the tail
in the stock implementation. The experimental `AX_MINIMAX_PP_EAGLE3`
patch keeps the native target verifier. It relays the ordered features
from stage 0 so the draft still receives all three original target layers.
Shape and presence checks happen before live graph replay because
the stock copy loop ignores absent keys and would otherwise preserve old
rows. Dummy rows are separate and preallocated before graph capture.

The [pinned full-vocabulary one-layer draft](https://huggingface.co/asherszhang/MiniMax-M2.7-EAGLE3-draft-vocab200k/tree/252b54f7d05a5d0db7734563ae10e2e6a81d6a7d)
has a BF16 3,072×9,216 input projection and a 200,064×3,072 language
head, confirmed from the `safetensors` header. The initial run targets
the same unmodified NVIDIA NVFP4 target weights and BF16 KV.

The [EAGLE3 review brief](../../docs/reviews/2026-12-10-minimax-pp-eagle3-qa-brief.md)
and [Grok](../../docs/reviews/2026-12-10-minimax-pp-eagle3-qa-grok.md),
[Muse](../../docs/reviews/2026-12-10-minimax-pp-eagle3-qa-muse.md), and
[AGY](../../docs/reviews/2026-12-10-minimax-pp-eagle3-qa-agy.md) reviews
agree on the validation, feature-order and graph-buffer requirements.
AGY flagged the missing draft worker on the first rank. The complete
SGLang scheduler source shows that rank 0 already runs its verify-shaped
model chunk through the plain target worker and does not enter the tail
worker's draft branch. We leave that worker and target verification
unchanged. In the pinned enum, `is_eagle()` includes EAGLE3, so the
existing graph dummy and verify branches already apply to this mode.

The candidate installed successfully in the pinned Thor image, and
SGLang resolved and validated the actual launch options as EAGLE3, PP2,
TP1 and BF16 KV. Both ranks captured target verify graphs for batch sizes
1, 2 and 4. On the first boot, HTTP `/ready` answered before the tail
finished draft graph capture. The driver's subsequent `/server_info`
query waited for live scheduler state and exceeded its five-second
deadline. The driver tore down that run without sending a generation
request, so it supplies no throughput or quality result. The second run
waited for both scheduler initialization markers and checked model
identity via `/model_info` before sending the same workload.

The second run finished both target verify graph captures, and the
tail also captured draft-decode and draft-extend graphs for batch sizes
1, 2 and 4. The tail reported target-verify replay in live decode
batches, and both ranks used the same QSFP interface as the stock lane.
Pooled throughput was 17.42 tok/s at C1 and 25.66 tok/s at C4. C1 was
effectively tied with tuned stock. C4 was 39.9% below the first tuned
stock run and 35.8% below its repetition. The native verifier typically
reported about 2.0 to 2.6 tokens advanced per verification at a
four-token target width. This proves the transport works, but the
full-vocabulary, three-step profile is not a performance improvement.
All eight objective answers were correct and complete at each
concurrency.

The next measured profile used the [pinned 32K-vocabulary draft](https://huggingface.co/asherszhang/MiniMax-M2.7-EAGLE3-draft-vocab32k/tree/180d09b2607081bb15acbeef20f72aa3fd72c133)
with one draft step. Native EAGLE3 maps the draft's token IDs back to
the same 200,064-token target vocabulary before verification. One step
also avoids the additional sequential inner draft forwards. The pinned
target and quality checks were unchanged. Both ranks replayed a
two-token target verify graph, and the tail replayed draft-extend.
Typical advance was 1.5 to 1.8 verified tokens. Both tested loads
again scored 8/8 correct and complete.

At C1 the two timed passes ran at 18.88 and 18.96 tok/s. The pooled
rate beat the faster stock boot by 8.4%, with first-token latency of
445 ms versus 420 ms. At C4 the pooled rate remained 34.7% below the
faster stock boot and 30.2% below the other. The second boot
reproduced the split at 18.82 and 27.97 tok/s. Its objective answers
were again all correct and complete at both loads. This is a
repeatable single-client throughput improvement and a multi-client
regression, not a general engine win.

[Grok](../../docs/reviews/2026-12-10-minimax-pp-narrow-qa-grok.md),
[Muse](../../docs/reviews/2026-12-10-minimax-pp-narrow-qa-muse.md)
and [AGY](../../docs/reviews/2026-12-10-minimax-pp-narrow-qa-agy.md)
all recommended checking C2 before changing the pipeline hot path.
Wider target forwards, tail draft work and PP idle time may all
contribute. The end-to-end throughput does not distinguish them.

| C2, two passes per lane | Output tok/s | Median TTFT |
|---|---:|---:|
| Stock SGLang, matched graph, CUTLASS and PP flags | 27.14 | 525 ms |
| AX PP2 EAGLE3, one draft step and 32K draft vocabulary | 24.14 | 494 ms |

The one-step candidate is 11.1% slower by throughput at C2 despite
lower first-token latency. The throughput benefit measured so far
is confined to C1. Both lanes used two concurrent warm-up requests,
then two passes of eight requests, with 64 output tokens per
request. Both verified the QSFP socket path. The initial profiler
attempt yielded no candidate trace because admin profiling was
not enabled. A separate stock C4 trace captured both ranks after
the timed workload with authenticated profiling enabled. A matched
untimed C4 trace captured the candidate on its second boot.

| Post-timing C4 trace, median span | Stock SGLang | One-step AX EAGLE3 |
|---|---:|---:|
| Rank 0 target GPU step, batch size 2 | 30.7 ms | 43.9 ms |
| Rank 1 target GPU step, batch size 2 | 37.7 ms | 47.0 ms |
| Rank 0 host waiting for the pipeline output | 9.1 ms | 99.5 ms |
| Rank 1 draft extend GPU span | Not applicable | 3.3 ms |

The CPU wait span includes work the other rank must finish before it
can return the output. It is neither the physical QSFP transfer time
nor an unprofiled request latency. The larger discrepancy is at the
pipeline output wait, not the draft extend GPU span. Test native
`--pp-async-batch-depth 1` against the same one-step candidate to
see whether scheduling one extra slot reduces that wait without
changing the verifier, model, or test workload.

The extra native slot cut the median front-rank output wait from
99.5 ms to 11.2 ms on the diagnostic C4 trace. C4 throughput rose
17.2% over the preceding one-step run, to 32.77 tok/s, while C1
remained at 18.69 tok/s. Both loads again completed all eight
objective answers correctly. C4 remains 23.3% behind the faster
stock boot, so the scheduling change improves the candidate but
does not close the gap.

The new timeline also changed the batch mix. The prior candidate
trace had 24 size-two verify steps. At depth 1, only eight of the
24 verify steps had size two, and the other sixteen had size one.
The tail's size-two target step was 48.5 ms versus 47.0 ms before.
The shorter host wait therefore did not make the target work
cheaper, and the admitted batch shapes changed. Test that separately
from any new tail relay code.

### Relay-only prototype

At one draft step, the tail's next proposal consists of the accepted
root token, the draft head's top-1 proposal mapped into the target
vocabulary, and fixed chain topology. Native EAGLE3 still builds a
complete verifier input at the tail to transmit those three fields.
The tail prototype assembles only the outgoing fields. It leaves
target verify, acceptance and draft extend untouched. The next
round still rebuilds the actual verifier input on each rank.

[Muse](../../docs/reviews/2026-12-10-minimax-pp-tail-qa-muse.md)
and [AGY](../../docs/reviews/2026-12-10-minimax-pp-tail-qa-agy.md)
flagged the scope of the skipped native block, tensor type and shape
guards, and the difference between proposal equality and full
fast-path behavior. The revision anchors the complete skipped block
and checks the last rank, one-step topology, live batch size, tensor
types and device. Fast mode is limited to greedy decoding. In the
pinned synchronous PP scheduler, worker-local batch edits are
restored and the incoming relay state is carried into the next round.
The scheduler's own CPU sequence-length copy still happens. This
prototype only removes redundant work inside the tail proposal.

In the live dual-Thor shadow run, both batch sizes 1 and 2 produced
three tensors exactly equal to native, including dtype and device.
The native path remained active and scored 8/8 correct and complete
at each test load. Shadow includes extra comparisons and uses short
requests for validation, so its timing is not a speed measurement.

The separate fast build ran the normal timed workload with the
relay-only branch active at both batch sizes. It scored 8/8 correct
and complete at each load. C1 rose from 18.82 to 19.15 tok/s, but
C4 was 27.69 versus 27.97 tok/s on the prior no-extra-slot boot.
The diagnostic front-rank wait remained large at 96.6 ms versus
99.5 ms. This removes real redundant tail work without fixing the
pipeline's multi-client bottleneck. It is not a reason to ship the
tail patch.

The microbatch-packing control raised the worker's request limit
from four to eight while still sending at most four concurrent
requests. The target, drafter, graph buckets and verify width were
unchanged. C4 fell from 32.77 to 32.47 tok/s, within the observed
spread, and both loads again scored 8/8. The trace still contained
sixteen size-one and eight size-two verify steps. The capacity
setting did not change the realized batch distribution in this
workload.

At the original request limit and with the extra native slot, the
two-step comparison reached 18.96 tok/s at C1 and 31.81 at C4.
It scored 8/8 correct and complete at each load. The wider
three-token verify graph pushed the median tail GPU step at batch
size two from 48.5 to 57.7 ms. The front-rank host wait stayed
near 11 ms and the batch-size distribution did not change. The
second draft step did not improve four-client throughput. A
separate test keeps the one-step setup and varies the layer split.

Moving three target layers from the tail to the first stage
changed the split from 31/31 to 34/28. The median size-two
target-verify steps shifted from 41.7/48.5 ms to 45.8/43.8 ms,
with the same batch-size distribution. C4 reached 33.45 tok/s,
2.1% above the equal-split trial but still 21.7% behind the
faster stock control. Both test loads scored 8/8 correct and
complete. The smaller difference is not by itself evidence of
a repeatable speedup from moving layers.

At the eight-request worker limit, increasing the prefill chunk
from 512 to 2,048 tokens changed the C4 trace from size-one and
size-two verify steps to size-one and size-three steps. Rank 0's
median output wait fell from 11.0 to 7.9 ms, but the new size-three
tail steps took 70.1 ms and aggregate C4 throughput fell from
32.47 to 31.27 tok/s. Both loads again scored 8/8. The fixed-width
runner rounds an uncaptured batch size up to the next graph bucket.
The baseline buckets were 1, 2 and 4, so an explicit size-three
bucket is a direct check of the padding cost in this configuration.

Both ranks captured the added size-three graph. Throughput reached
18.50 tok/s at C1 and 32.65 at C4, and both loads scored 8/8 correct
and complete. All 26 verify steps in the separate C4 diagnostic trace
had batch size two, so that trace does not isolate a size-three
padding gain. This run does not beat the earlier best C4 candidate
of 33.45 tok/s, let alone the tuned stock controls.

The supported [opt-in profile](../../docs/minimax-thor.md) is for
single-client throughput. Neither the relay-only prototype nor the
larger worker request limit is part of that profile.

## Where target verification spends its GPU time

In 24 stock C4 decode steps, grouped CUTLASS GEMMs accounted for about
375 ms of 726 ms of summed GPU kernel times on rank 0 and 383 ms of 862 ms
on rank 1. These are sums, not wall times. At scheduler batch size two,
one-step EAGLE3 verifies four token rows instead of two. The median per-step
grouped GEMM sum on rank 0 rose from 15.13 to 26.68 ms. The stages had
31 and 34 target layers respectively, so the corresponding per-layer
sums were 0.488 and 0.785 ms. This identifies a cost of extra verification
rows. It does not establish that the physical link is fast enough for TP2.

However, the tail did not spend more total time in its target step over
the 24-step sample after changing to depth 1 and 34/28. More time elapsed
between target spans and more batches contained only one request. The
[per-stream trace reader](../../benchmarks/sglang/trace_kernels.py) keeps
the two ranks separate and counts the time between consecutive target
annotations. That time includes other work such as draft execution,
prefill, and communication. It is not a measure of idle GPU time.

| C4 tail trace | Scheduler batch sizes | Target span sum | First-to-last target span | Median time between target spans |
|---|---|---:|---:|---:|
| Stock graph decode | 24 × 2 | 903 ms | 1,024 ms | 5.4 ms |
| One-step AX, native slot depth 0 | 24 × 2 | 1,125 ms | 2,644 ms | 66.2 ms |
| One-step AX, extra slot and 34/28 | 16 × 1, 8 × 2 | 891 ms | 1,470 ms | 24.9 ms |

This motivates separating inference admission from relay capacity. It is
not evidence that changing the number of admission slots will improve
end-to-end throughput.

The [one-layer probe](../../benchmarks/sglang/probe_minimax_nvfp4_moe.py)
used the real expert and router weights of layer 1 on Thor-01 and layer 32
on Thor-02, in the same pinned SGLang container with FlashInfer 0.7.4 and
PyTorch 2.14.1+cu130. Each layer has 256 experts, 3,072 hidden channels,
1,536 intermediate channels and eight experts per token. The probe uses
synthetic activations with either independent or correlated adjacent rows.
It does not reproduce live routing. Each graph calls the kernel on 16
different input batches. After at least 700 ms of GPU-active warm-up per
case, each variant was timed over 16 replays per round in four shuffled,
paired forward and reverse rounds with seed 2718.

| Rows and routing | Layer 1 stock / fastest tested (µs) | Layer 32 stock / fastest tested (µs) |
|---|---:|---:|
| 1, independent | 291.6 / 291.3 | 292.4 / 291.3 |
| 2, paired | 422.2 / 417.6 | 414.0 / 413.0 |
| 2, independent | 529.5 / 529.5 | 538.7 / 529.6 |
| 4, paired | 758.2 / 753.5 | 774.5 / 771.8 |
| 4, independent | 967.9 / 945.3 | 994.3 / 971.7 |

The screen covered 1, 2, 4, 6 and 8 rows, 24 occupancy-qualified
single-stage profile overrides, two combined overrides, and four
controls including the stock setting and fused-finalize on/off. All 600
shape/layer/variant cases were finite and bitwise equal to stock, with
bitwise eager/graph and changed-input replay checks. The fastest tested
variant in each case is selected after measurement and can differ by
layer or routing case. At four paired rows the best measured reduction
was 0.6% and 0.4%, too small to close the serving gap. Before sustained
warm-up, an apparent 13% two-row gain disappeared on repetition because
the initial stock sample was slow. No tactic override was enabled in AX.

Counting each active expert once, its three packed weight matrices plus
per-block scales contain about 7.96 MB. Dividing those logical bytes by
the stock latency gives roughly 218–245 GB/s across the probe, versus
the T5000's published peak of 273 GB/s. This is a working-set estimate,
not a DRAM counter or a proof of peak memory use. It favors reducing
bytes or verifying fewer rows over a wider search of the same kernel
tiles. [NVIDIA Jetson Thor specifications](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/)

## Does tensor parallelism fit this QSFP lane?

The [TP2 preflight](../../benchmarks/sglang/probe_thor_allreduce.py)
ran NCCL 2.30.7 on both Thor GPUs with the pinned image, `NCCL_NET=Socket`,
`NCCL_IB_DISABLE=1`, and `NCCL_SOCKET_IFNAME==mgbe0_0`. The bootstrap,
Socket transport and live peer sockets all matched the dedicated lane in
the completed runs. Each size used 60 samples of 16 consecutive
all-reduces on a CUDA graph. Both ranks checked the eager and captured
reduction result. Values below are the higher of the two rank medians,
not ICMP RTT or individual-call tail latency.

| Dedicated NIC settings | 8 B | 6 KiB | 32 B | 24 KiB |
|---|---:|---:|---:|---:|
| Original RX 512 µs / 64 frames, TX 256 µs / 16 frames | 599.8 µs | 1,168.8 µs | 599.4 µs | 1,133.7 µs |
| RX 16 µs / 1 frame, original TX, run A | 197.9 µs | 471.1 µs | 345.3 µs | 514.1 µs |
| RX 16 µs / 1 frame, original TX, run B | 199.7 µs | 426.8 µs | 238.2 µs | 459.8 µs |
| Original setting restored and rerun | 307.1 µs | 894.9 µs | 440.5 µs | 920.6 µs |
| RX 16 µs / 1 frame and TX 32 µs / 1 frame, completed run | 121.2 µs | 224.8 µs | 136.8 µs | 253.2 µs |

The first original-state measurement finished on both ranks, but the
process cleanup timed out after the socket evidence was collected. The
restored run closed cleanly after releasing the captured graphs and
removing an extra final barrier. The RX-only improvement reproduced.
The RX/TX condition had one successful run and one that timed out before
recording a result, so it is not a qualified configuration. The driver
required the dedicated interface to be down before changing interrupt
moderation and rejected TX values below 32 µs. After each experiment
the original settings and management routes were verified and the
temporary QSFP IPv4 addresses were removed. [NVIDIA interrupt moderation overview](https://enterprise-support.nvidia.com/s/article/understanding-interrupt-moderation)

For a conservative topology screen, count one Q/K statistics reduction
and two hidden-state reductions per layer. Even the successful RX/TX
run gives about 35 ms per one-row step and 40 ms per four-row step in
collectives alone (62 layers), before any model compute. The RX-only
measurements give about 65–71 ms at one row. The probe runs in isolation
with back-to-back operations and can understate an inference step's
critical path. This is a reason to retain PP2 on this socket link, not
a measurement of TP2 serving throughput.

[Grok](../../docs/reviews/2026-12-10-minimax-thor-topology-qa-grok.md),
[Muse](../../docs/reviews/2026-12-10-minimax-thor-topology-qa-muse.md)
and [AGY](../../docs/reviews/2026-12-10-minimax-thor-topology-qa-agy.md)
recommended checking acceptance by load and treating batched collective
timings as a screen. Muse also flagged shape-sensitive tactic enumeration.
In this pinned NVFP4/SwiGLU path the native filter uses stage and device
occupancy, but the probe result should not be generalized to another
FlashInfer version or quantization mode.

## PP2 with the same low-RX setting on both engines

Both engines ran on the same dedicated link with RX 16 µs / 1 frame and
unchanged TX. Both verified native CUDA graph use and the QSFP NCCL
Socket path. Stock used the pinned graph-enabled 31/31 profile with
native PP overlap. AX retained the pinned 32K one-step draft, one extra
native PP slot and the 34/28 split. After warm-up, the client ran
C1/C2/C4/C4/C2/C1. Each pass used eight fixed prompts with 64 output
tokens. AX requested the serving engine's exact speculative counters.

| Concurrent clients | Stock output tok/s | AX output tok/s | Stock / AX median TTFT | AX accepted / proposed drafts |
|---|---:|---:|---:|---:|
| 1 | 17.49 | 18.79 | 416 / 447 ms | 398 / 614 (64.8%) |
| 2 | 28.39 | 25.68 | 479 / 497 ms | 397 / 619 (64.1%) |
| 4 | 40.55 | 34.75 | 634 / 661 ms | 400 / 613 (65.3%) |

Each engine answered 8/8 objective questions correctly and completely
at C1 and at C4. AX kept its C1 throughput lead (+7.4%) and remained
behind at C2 (−9.5%) and C4 (−14.3%). The AX C4 passes were 34.38 and
35.12 tok/s. The stock passes were 43.42 and 38.03. The pass variation
makes a small cross-boot networking gain hard to isolate. These results
do show that the C4 loss did not coincide with lower draft acceptance.
The candidate emitted 1.65–1.67 output tokens per verification call,
including the first token produced by prefill.

In the earlier C4 captures, the 27 rank-zero output-receive spans issued
three `c10d::recv_` calls per span on stock and a median of 12 on AX
(range 6–12). This counts calls rather than wire packets or isolated
latency. Capacity and payload can be tested separately from acceptance.
The controlled candidates reserve a ring slot for relay without admitting
inference into it, or pack the verified-output tensors without changing
the target or draft computation. Judge both on serving results, not on
batch size or recv counts by themselves.

### Reserving an asynchronous slot did not improve C4

The [lab patch](../../benchmarks/sglang/sglang-1.0.0-minimax-compact-slots-lab.patch)
kept the same three slots in the PP ring but disabled request admission
into its third slot. Both stages still processed relays in all slots.
It held fixed the AX launch, 34/28 split, graph buckets, one-step
32K draft and the dedicated link's low-RX setting. The pinned-image
source was mounted in the test containers only.

| Same-link AX run | C1 output tok/s | C2 output tok/s | C4 output tok/s | C4 median TTFT |
|---|---:|---:|---:|---:|
| All three slots may admit requests | 18.79 | 25.68 | 34.75 | 661 ms |
| One slot reserved for relays | 18.90 | 26.24 | 33.10 | 683 ms |

The compact run's C4 acceptance stayed at 65.4%. It again completed
8/8 objective answers at C1 and 8/8 at C4. All 16 C1 output
digests matched the unmodified AX run, but some digests differed at
C2 and C4. In its separate C4 trace both ranks ran all 24 target verifies
at scheduler batch size two, and rank zero still made a median of 12
receive calls per output span. Batches did become denser, but the timed
C4 rate was 4.7% lower. The tail's traced 24 target steps occupied a
2,072-ms wall-time window versus 1,470 ms in the older three-slot trace.
That older trace used the original NIC settings, so the comparison only
diagnoses where to look, not the effect size of changing slot admission.

[Grok](../../docs/reviews/2026-12-10-minimax-pp-compact-slots-qa-grok.md),
[Muse](../../docs/reviews/2026-12-10-minimax-pp-compact-slots-qa-muse.md)
and [AGY](../../docs/reviews/2026-12-10-minimax-pp-compact-slots-qa-agy.md)
flagged late arrivals, cancellation and keeping the two ranks in lockstep
as additional qualification for an admission change. The measured C4
result does not support promoting this policy, so it remains a lab patch.

### Packing the PP verify output removed receive calls

The independent [packed relay lab patch](../../benchmarks/sglang/sglang-1.0.0-minimax-packed-output-lab.patch)
kept all three admission slots and the same low-RX setting, graph sizes,
split, checkpoint and one-step draft as the unmodified AX run. It omits
three tail draft-extend buffers that are not read when applying a PP verify
result. It packs the remaining integer verify fields into a single CUDA
byte tensor on the native communication stream. The receiver builds
views with the original shapes and dtypes before the native result
handler runs. Prefill and target feature proxies stay unchanged.

The [Grok](../../docs/reviews/2026-12-10-minimax-pp-output-pack-qa-grok.md),
[Muse](../../docs/reviews/2026-12-10-minimax-pp-output-pack-qa-muse.md)
and [AGY](../../docs/reviews/2026-12-10-minimax-pp-output-pack-qa-agy.md)
reviews flagged stream ordering and source lifetimes. The tested patch
waits for the existing ready event before packing and records the source
tensors on the communication stream so the allocator cannot reuse them
during the copy. A CPU codec test preserved bits, shapes and dtypes for
mixed integers, empty fields and strided fields across two hops at batch
sizes 1, 2 and 4. This check does not replace real GPU relay testing.

| Same-link AX run | C1 output tok/s | C2 output tok/s | C4 output tok/s | C4 median TTFT |
|---|---:|---:|---:|---:|
| Native tensor-dict relay | 18.79 | 25.68 | 34.75 | 661 ms |
| Packed verify output | 19.24 | 26.73 | 35.78 | 673 ms |

The follow-up C4 trace had the same 16 size-one and eight size-two
verify steps as the earlier three-slot capture. The median in 27
output-receive scopes was three `c10d::recv_` calls on each rank,
with a range of three to six, versus a median of 12 in the original AX
capture. This confirms fewer receive calls, not a fourfold serving
speedup. The C4 passes rose from 34.38 and 35.12 to 35.32 and 36.25
tok/s (+3.0% pooled), leaving the route 11.8% behind same-link stock
at C4. C1 improved 2.4% over the unmodified AX arm and 10.0% over stock.
Both objective sets again scored 8/8 with complete answers. All C1
digests matched and 10/16 C4 digests matched. This was one boot per
variant and does not qualify the codec as a production default.

## Attention projections with less weight traffic

The target trace also spent about 0.35 ms per layer in two small-row
BF16 projection kernels, separate from the NVFP4 experts. The
[attention probe](../../benchmarks/sglang/probe_minimax_attention_w8a16.py)
loaded six real projection pairs on each Thor. The pinned checkpoint
stores these matrices in FP32, so the probe first casts to the same BF16
used by the server. It compares the fused QKV and O projection against
Marlin with INT8 weights and BF16 activations (W8A16). The expert and KV
formats are not part of this change. Each captured graph cycles through
six different weights. After 700 ms of GPU-active warm-up it measures
six shuffled forward and reverse rounds of 80 CUDA graph replays.

| Layer operation, one row | Thor-01 BF16 / W8A16 (µs) | Thor-02 BF16 / W8A16 (µs) |
|---|---:|---:|
| Fused Q/K/V projection | 210.93 / 104.46 | 211.09 / 105.21 |
| Attention output projection | 156.40 / 83.14 | 155.49 / 83.27 |

The roughly 46–51% kernel time reductions held at 1, 2, 4 and 8
rows on both hosts. The selected group size of 64 had at most 0.74%
relative L2 error against BF16 in these synthetic-input cases. The
group-64 CUDA graphs matched their own eager outputs. Group 128 and
per-channel scaling were slightly faster in several cases but had
larger projection errors. This is a lower-precision option, not
bitwise parity with the BF16 reference. It is worth testing in a full
PP2 autoregressive server with both the standard short throughput
workload and complete-answer quality checks.

### PP2 autoregressive serving with W8A16 attention

Both arms used the same RX-only QSFP profile, 31/31 layer split,
native PP overlap, BF16 KV and CUDA graph sizes 1, 2 and 4. Both
were autoregressive. The source build loaded the same NVIDIA M2.7
NVFP4 checkpoint and built an extra group-64 INT8 copy of the attention
projection weights. It did not change the experts, KV format, sampling
policy, or the BF16 projection path for forwards larger than eight rows.
The AX run enabled `AX_MINIMAX_ATTN_W8A16=1` through the installed plugin,
without a model-source mount. Both ranks logged the active kernel route
during target graph capture. Both arms verified their dedicated link and
live NCCL Socket peers.

| Concurrent clients | Stock SGLang 1.0.0 output tok/s | AX Engine 1.0.0 W8A16 (source) output tok/s | Gain | Stock / AX median TTFT |
|---|---:|---:|---:|---:|
| 1 | 17.45 | 21.92 | +25.7% | 418 / 415 ms |
| 2 | 28.43 | 33.26 | +17.0% | 507 / 493 ms |
| 4 | 40.26 | 49.60 | +23.2% | 667 / 635 ms |

![MiniMax M2.7 serving on one two-host replica with stock SGLang v1.0.0 and AX Engine v1.0.0 W8A16, at one, two and four clients.](../../docs/figures/dual-thor-minimax-m27-w8a16.svg)

After warm-up, each arm swept C1/C2/C4/C4/C2/C1 with the same eight
token-ID prompts and exactly 64 greedy output tokens per request. The
two C4 passes were 42.83 and 37.98 tok/s for stock and 49.56 and 49.64
for the AX source package. The earlier mount-only prototype boot had
measured 21.59 / 32.84 / 49.38 tok/s at C1/C2/C4, with the two C4
passes at 49.32 and 49.44. The speedup survived the source integration
and exceeded the fastest stock pass. This does not establish a general
first-token latency gain. The W8A16 weights add about 1.31 GiB per rank.
[Exact values and pass timings](../../docs/reports/data/2026-12-10-minimax-thor-w8a16/throughput.json)

The design review flagged the extra weight copy, CUDA graph input
updates, and fallback for unsupported layouts. The packaged route shares
the probe's packing code, allocates scratch per projection before capture,
keeps the BF16 parameters for native fallback, and declares its derived
weights to SGLang's online-update guard.
[Grok](../../docs/reviews/2026-12-10-minimax-attention-w8a16-qa-grok.md) ·
[Muse](../../docs/reviews/2026-12-10-minimax-attention-w8a16-qa-muse.md) ·
[AGY](../../docs/reviews/2026-12-10-minimax-attention-w8a16-qa-agy.md)

### Answer checks for W8A16

Stock, the prototype and the source package scored 8/8 correct and
complete at C1 and again at C4. The source package passed a separate
GPU smoke test comparing Marlin graph replay with eager execution after
changing the input, for both shapes and for 1, 2, 4 and 8 rows. That
smoke test passed on both Thor hosts and confirmed that the pinned
SGLang updater's native preflight recognized the packed-weight guard.

In a separate [paired log-probability check](../../benchmarks/sglang/probe_minimax_decode_logprobs.py),
the AX source package and stock produced the same first token and the
same second greedy token on all 20 fixed prefixes. Their second-token
top tens shared a median of nine token IDs. The median absolute
log-probability change among shared entries was 0.17 and the maximum
was 1.15. This is a short fixed-prefix diagnostic, not evidence of
distributional parity or of answer quality on longer tasks.

The first sampled open-answer screen used the prototype, six prompts at
C4, request seed 42, temperature 1.0, top-p 0.95, top-k 40 and a
3,072-token limit. Stock completed 6/6 and W8A16 completed 5/6. The
cache-policy trade-off reply ran out of tokens in the AX arm. Three
blinded reviewers scored only visible answers and counted the unfinished
reply against AX.

| Blinded reviewer | W8A16 preferred | Stock preferred | Tied |
|---|---:|---:|---:|
| [Grok](../../docs/reviews/2026-12-10-minimax-m27-w8a16-blind-qa-grok.md) | 1 | 2 | 3 |
| [Muse](../../docs/reviews/2026-12-10-minimax-m27-w8a16-blind-qa-muse.md) | 1 | 2 | 3 |
| [AGY](../../docs/reviews/2026-12-10-minimax-m27-w8a16-blind-qa-agy.md) | 1 | 1 | 4 |

All three preferred the AX reply when the prompt explicitly requested
Traditional Chinese. Stock used mostly Simplified Chinese there. All
three preferred stock on the truncated prompt. Grok and Muse also
preferred stock on a grounded summary, because AX said the backup had
finished successfully when the note only said it had finished. AGY
scored that pair as a tie. No reviewer was told which arm was which.

#### Cache capacity in the matched-seed repeat

The first targeted repeat ran only the cache-policy prompt at eight
seeds and C4. At the 8,192-slot KV limit from the 64-token speed test,
stock retracted one request and completed 7/8. Its seed 42 now hit the
limit, whereas the same seed completed in the original mixed workload.
The AX arm also exhausted the KV pool, triggering one HTTP 500 with
the native scheduler's `retract_decode` OOM message on both ranks.
That is a real service failure at this capacity. The client exited on
the error, so there is no complete AX quality receipt from that run.

Four concurrent requests with the 74-token prompt and 3,072-token
output cap can use about 12,600 slots before scheduler headroom.
The capacity-controlled repeat therefore sets the same 16,384-token
pool in both arms. This separates response quality from the 8,192-slot
capacity failure without changing the prompt, sampling parameters,
output cap, concurrency or model precision in either arm.

Before evaluating long answers, both engines repeated the short greedy
speed sweep with the larger pool. The NIC profile and live NCCL socket
checks again matched, along with the resolved serving arguments apart
from the automatically assigned server seed. The sampled requests set
their own seeds explicitly. The aggregate speed gain persisted, but the
four-client result was smaller and varied between passes.

| Clients | Stock SGLang 1.0.0 output tok/s | AX Engine 1.0.0 W8A16 (source) output tok/s | Gain | Stock / AX median TTFT |
|---|---:|---:|---:|---:|
| 1 | 17.53 | 21.74 | +24.0% | 421 / 419 ms |
| 2 | 28.32 | 33.33 | +17.7% | 517 / 490 ms |
| 4 | 43.08 | 45.07 | +4.6% | 682 / 672 ms |

Stock's two C4 passes reached 43.05 and 43.12 tok/s. AX reached 48.56
and 42.05 tok/s. The second AX pass took 1.64 seconds longer, mostly
in the last four requests. This run does not show a C4 win on every
pass or establish that KV pool size caused the timing variation.

With the 16,384-slot pool, neither engine logged a retraction or returned
a request error. Stock completed 5/8 answers. W8A16 completed 7/8,
including seeds 42 and 44, which both hit the output limit on stock.
Both engines hit the limit at seed 45. This is one prompt repeated across
eight seeds, not eight independent tasks or an output parity test.

| Capacity-controlled open-answer batch | Stock SGLang 1.0.0 | AX Engine 1.0.0 W8A16 (source) |
|---|---:|---:|
| Complete answers | 5/8 | 7/8 |
| Reached the output cap | 3 | 1 |
| Request errors / KV retractions | 0 / 0 | 0 / 0 |
| Generated tokens, including reasoning | 20,809 | 19,367 |
| Batch elapsed, from server logs | 516 s | 429 s |

The elapsed times use the first sampled prefill and last chat response
timestamps on rank zero, rounded to seconds. AX finished the batch in
about 17% less time while producing two more complete answers. The
sampled batch did not force equal generated lengths, so its time
difference includes both engine throughput and how long the model
chose to generate.
[Per-seed quality receipt](../../docs/reports/data/2026-12-10-minimax-thor-w8a16/quality.json)

All three blinded reviewers tied the five pairs that both engines
completed and found no material content error in those answers. They
preferred AX on the two pairs stock did not complete and marked the
one shared truncation as a failure for both. The first screen's
grounding and language differences still stand. This follow-up did
not reproduce a W8A16 completion disadvantage under sufficient KV
capacity. The limited quality coverage is why this remains opt-in.
[Grok](../../docs/reviews/2026-12-10-minimax-m27-w8a16-repeat-qa-grok.md) ·
[Muse](../../docs/reviews/2026-12-10-minimax-m27-w8a16-repeat-qa-muse.md) ·
[AGY](../../docs/reviews/2026-12-10-minimax-m27-w8a16-repeat-qa-agy.md)

### Reproduce the W8A16 comparison

Use the pinned image and target in the
[machine-readable receipt](../../docs/reports/data/2026-12-10-minimax-thor-w8a16/throughput.json).
Both hosts need the same checkpoint. `rank` is `0` or `1`, `dist_addr`
is the rank-zero QSFP IP and rendezvous port, `qsfp_if` is the local
dedicated NIC, and `model_dir` is the checkpoint directory. Start one arm
at a time. Use the same network tuning and verify NCCL Socket bootstrap,
transport and live peer sockets on the data interface on both ranks. The
measured runs temporarily used RX 16 µs/1 frame and left TX at the
original 256 µs/16 frames.

```bash
export NCCL_SOCKET_IFNAME="=$qsfp_if" GLOO_SOCKET_IFNAME="$qsfp_if"
export NCCL_NET=Socket NCCL_IB_DISABLE=1 NCCL_SOCKET_FAMILY=AF_INET NCCL_DEBUG=INFO
export SGLANG_PP_COMM_OVERLAP=1 SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD=1
kv_budget=8192  # Use 16384 for the capacity-controlled long-answer repeat.

common=(
  --model-path "$model_dir" --served-model-name m27 --trust-remote-code
  --host 127.0.0.1 --port 30889 --nnodes 2 --node-rank "$rank" --dist-init-addr "$dist_addr"
  --tp-size 1 --pp-size 2 --quantization modelopt_fp4 --dtype bfloat16 --kv-cache-dtype bfloat16
  --attention-backend triton --fp4-gemm-backend flashinfer_cutlass
  --moe-runner-backend flashinfer_cutlass --mem-fraction-static 0.85
  --context-length 4096 --max-total-tokens "$kv_budget" --max-running-requests 4
  --chunked-prefill-size 512 --disable-radix-cache --disable-flashinfer-autotune
  --disable-overlap-schedule --skip-server-warmup --disable-prefill-cuda-graph
  --cuda-graph-bs-decode 1 2 4
)

# Stock arm, on each rank.
SGLANG_PLUGINS=none python -m sglang.launch_server "${common[@]}"

# AX arm, on each rank with the source package installed.
SGLANG_PLUGINS=ax-engine AX_MINIMAX_ATTN_W8A16=1 \
  python -m ax_engine_sglang.cli serve "${common[@]}"
```

Encode the frozen prompts once with the same target tokenizer. Run the
same client on rank zero for each arm and write to a fresh output path.
Score complete replies in untimed requests after the throughput sweep.

```bash
client=benchmarks/sglang/bench_minimax_thor.py
url=http://127.0.0.1:30889
out=results/minimax_thor_speed/raw/your-run
python "$client" encode "$model_dir" m27-prompts.json
python "$client" text --model m27 --url "$url" --token-ids m27-prompts.json \
  --clients 1 2 4 --out "$out"
for clients in 1 4; do
  python "$client" quality --model m27 --url "$url" --clients "$clients" \
    --out "${out}-quality${clients}"
done
python "$client" quality-open --model m27 --url "$url" --clients 4 \
  --sampling minimax-m27 --max-tokens 3072 --out "${out}-open"
python "$client" quality-open --model m27 --url "$url" --clients 4 \
  --sampling minimax-m27 --max-tokens 3072 --cases tradeoff \
  --seeds 42 43 44 45 46 47 48 49 --out "${out}-tradeoff"
```
