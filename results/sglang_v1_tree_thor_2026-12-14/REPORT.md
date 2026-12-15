# Faster AX tree verification on Jetson Thor

**With eight clients and a 32-node tree, AX gained 7.77% in output
throughput across twelve pairs of server restarts.** The pooled rate
rose from 162.81 to 175.45 tokens/s and the 95th percentile of request
completion time fell from 10.43 to 9.88 seconds. With AX choosing tree
size by batch, eight clients gained **4.31%**. The 32-node gain at one
client was **0.75%**.

The new code avoids a CPU wait before GPU verification and changes how
Triton computes Gated DeltaNet (GDN) outputs and saves accepted states.
We kept the Python plugin interface. The [Rust cache trial](../sglang_v1_radix_core_thor_2026-12-14/REPORT.md)
and [GPU instruction tests](../sglang_v1_tree_gpu_thor_2026-12-14/REPORT.md)
support concentrating on these changes.

The separate fixed-group test gained **6.17%** at eight clients with
all 1,120 sequences and verification counts matching across client counts.
Two limits matter for deployment. Short responses can start later, and
independent clients can receive different answers. The results apply to
**SGLang 1.0.0, Qwen3.8-27B NVFP4 and DFlash2** on one Thor per server.
They do not qualify the tree route for strict output parity. We have no
new B200 performance result.

[Throughput](#repeated-server-launches) ·
[Grouped requests](#fixed-groups-with-triton-attention) ·
[First-token latency](#streaming-latency) ·
[Individual changes](#changing-one-setting-at-a-time) ·
[State checks](#correctness-checks) ·
[Reproduction](#reproduction)

## Repeated server launches

We ran six pairs of fresh processes on each of two hosts. Startup order
alternated by pair and was reversed on the second host. The first
comparison on each host is part of this series. Each arm served **3,120**
timed nonstreaming requests through `/generate` and **5,040** streaming
probes. Each rate below pools output tokens and wall time in seconds.
"Original" and "integrated" refer to AX before and after the changes.

[Paired changes](../../docs/reports/data/2026-12-14-thor-tree-verify/restarts.json)
use the geometric mean of 12 within-pair ratios. For each 95% interval
we resampled whole launch pairs within each host 20,000 times with seed
20261214. These descriptive intervals cover restart variability for the
same prompts on the same hardware, with no correction for multiple
metrics. They cannot tell us how the estimates
would change on other machines, models or prompts. The exact count
compares full output sequences by pass and position.

| Clients | Original | Integrated | Change | 95% interval | p95 request seconds | Exact IDs |
|---|---:|---:|---:|---:|---:|---:|
| C1 | 41.56 | 41.87 | +0.75% | +0.49% to +1.00% | 5.33 → 5.29 | 240/240 |
| C2 | 68.22 | 71.33 | +4.56% | +4.39% to +4.74% | 6.43 → 6.15 | 960/960 |
| C4 | 115.94 | 122.39 | +5.56% | +5.48% to +5.64% | 6.96 → 6.55 | 946/960 |
| C8 | 162.81 | 175.45 | +7.77% | +7.23% to +8.35% | 10.43 → 9.88 | 686/960 |

### How much of the gain came from verification?

The server counts verifications per request. A step with four active
requests can add four counts. Dividing total counts by wall time gives
request verifications/s. Multiplying that rate by tokens produced per
verification gives throughput. This identity also holds for the geometric
means of the paired ratios. “Changed counts” records how many requests
had different verification counts.

At C8 both arms produced 122,880 tokens. Request verification counts fell
from 25,338 to 25,146 and total timed wall time from 754.74 to 700.37
seconds. The pooled rate increased 7.76%. In the paired comparisons the
server completed **6.95%** more request verifications per
second while producing **0.77%** more tokens per verification. These
figures include scheduling, prefill and client overhead. In 11 of the
24 C8 passes all 40 responses and counts matched. Throughput rose
**7.00%** on that subset. We selected these passes after seeing the
outputs, so the full series above is the primary estimate.

| Workload | Tokens/verify | Change | Verifications/s | Change | 95% interval for rate | Changed counts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 4.588 → 4.588 | +0.00% | 9.06 → 9.13 | +0.75% | +0.49% to +1.00% | 0 |
| C2 | 4.588 → 4.588 | +0.00% | 14.87 → 15.55 | +4.56% | +4.39% to +4.74% | 0 |
| C4 | 4.923 → 4.926 | +0.06% | 23.55 → 24.85 | +5.50% | +5.39% to +5.60% | 14 |
| C8 | 4.850 → 4.887 | +0.77% | 33.57 → 35.90 | +6.95% | +6.53% to +7.39% | 259 |

### How often did the outputs change?

The last two columns below compare all pairs of restarts of a single
build on the same host, at each pass and prompt position. These
[comparisons](../../docs/reports/data/2026-12-14-thor-tree-verify/position-check.json)
reuse responses. “Faster pairs” counts launch pairs with a throughput
gain. “Paired IDs” is the fraction of identical output sequences across
all twelve launch pairs and both passes at each concurrency.

| Workload | Change on hosts 1 / 2 | Faster pairs | Paired IDs | Same original | Same integrated |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 | +0.83% / +0.66% | 12/12 | 100.0% | 100.0% | 100.0% |
| C2 | +4.56% / +4.56% | 12/12 | 100.0% | 100.0% | 100.0% |
| C4 | +5.50% / +5.62% | 12/12 | 98.5% | 98.1% | 99.2% |
| C8 | +8.25% / +7.29% | 12/12 | 71.5% | 79.6% | 74.2% |

At C8, 274 of 960 paired sequences differed. In seven cases the
[first token](../../docs/reports/data/2026-12-14-thor-tree-verify/first-token-changes.json)
already differed. All seven were repetitions of the 2,266-token prompt.
This token comes from prefill, before the first verification for that
request. The logs show aggregate prefill counts and cannot reconstruct
each request's exact schedule. In the other 267 cases the difference
started later. C4 had 14 differences, all after the first token.

In the [complete-answer tests](../sglang_v1_tree_quality_thor_2026-12-14/REPORT.md)
each build scored 503/528 with independent clients across six repeats
of 88 numerical questions. With higher token limits the scores were
509/528 and 512/528. On the first run the new build missed an extra
question on one host at each limit. Changing prefill order reproduced
both wrong answers on the original build. In the fixed-group repeat
all 384 full output sequences matched. This sample shows no consistent
loss in accuracy across restarts and cannot establish a general quality gain.

## Letting AX select the attention backend

When we omitted the explicit attention backend, AX selected Triton and
applied its SM110 rule for batched verification. It uses 32 nodes with
two to four active requests and 16 with five to eight. Each launch
used the same concurrency order as the 32-node test (1, 2, 4, 8, 8,
4, 2, 1) with 20 requests per concurrent pass instead of 40. The C1
passes still contained ten requests each.

In the first comparison, C8 throughput rose 1.52% on host 1 and 7.77%
on host 2. Both hosts ran the original first. More than an hour of
other work separated the two launches on each host. We then ran
[four new pairs of adjacent launches per host](../../docs/reports/data/2026-12-14-thor-tree-verify/auto-restarts.json)
with balanced startup order. The table covers those eight pairs.
The only change to the driver was an empty stream schedule in the
integrated launch metadata. Neither side ran stream probes.

| Clients | Original | Integrated | Change | 95% interval | p95 request seconds | Exact IDs |
|---|---:|---:|---:|---:|---:|---:|
| C1 | 41.54 | 41.94 | +0.98% | +0.73% to +1.22% | 5.33 → 5.28 | 160/160 |
| C2 | 67.90 | 71.20 | +4.86% | +4.55% to +5.14% | 6.46 → 6.15 | 320/320 |
| C4 | 111.67 | 117.89 | +5.57% | +5.25% to +5.87% | 6.87 → 6.44 | 316/320 |
| C8 | 165.47 | 172.62 | +4.31% | +2.93% to +5.77% | 7.87 → 7.50 | 255/320 |

All eight pairs improved at each concurrency. At C8, throughput rose
4.07% on host 1 and 4.55% on host 2. The paired results include
**+4.08%** in request verifications per second and **+0.22%** in tokens
per verification. [Including the initial two comparisons](../../docs/reports/data/2026-12-14-thor-tree-verify/sensitivity.json)
with equal weight gives **+4.37%** at C8 (3.08% to 5.72%), close to
the eight-pair estimate. The shorter workload and different tree sizes
make this a separate baseline. We did not change the node selection rule.

## A second workload with shorter prompts

We repeated 24 tasks from the [quality study](../sglang_v1_tree_quality_thor_2026-12-14/REPORT.md)
with a fixed 128-token budget. Inputs of 44–150 tokens rotated between
math, Python output prediction and open-ended tasks, eight of each.
Each server ran one C1 and one C8 pass, with independent requests and
continuous refill. We used the same target, drafter and precision. The
two AX builds use the explicit Triton configuration with a 32-node tree.

[Stock SGLang](../../docs/reports/data/2026-12-14-thor-tree-verify/stock.json)
ran DFlash2 with plugins disabled at draft lengths 4, 8 and 16. Host 1
ran the five columns in order and host 2 in reverse. Rates are output
tokens per second. Each comparison against stock uses the fastest
observed stock length at that concurrency on that host.

| Host | Clients | Stock 4 | Stock 8 | Stock 16 | Original AX | Integrated AX | vs. AX | vs. best stock | Exact AX IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | C1 | 30.10 | 38.54 | 38.87 | 60.32 | 61.19 | +1.45% | +57.43% | 24/24 |
| 1 | C8 | 132.86 | 141.27 | 129.60 | 204.07 | 218.03 | +6.84% | +54.33% | 24/24 |
| 2 | C1 | 29.88 | 38.90 | 38.76 | 60.28 | 60.89 | +1.01% | +56.54% | 24/24 |
| 2 | C8 | 131.94 | 141.14 | 129.07 | 203.62 | 218.01 | +7.07% | +54.46% | 24/24 |

All 96 paired AX outputs and verification counts matched. At C8, the new
changes account for a **6.84–7.07%** gain over the original AX build.
Most of the 54% difference from stock was already present. The C1 gain
over the fastest stock configuration varied by task, from 39–40% for
math to 70–72% for the open-ended questions. The linked data breaks
these rates down by task using nonoverlapping request durations at C1.
Each configuration used only one process per host. We did not score
truncated responses or test stock for quality in this sweep.

## Controlling how requests arrive

### Fixed groups with Triton attention

Here each HTTP call contains one complete group, and no client refills
its slot while a group is running. The server can still split a group
internally. Waiting for the slowest member of a group reduces utilization.
These rates apply only to grouped submission.

We ran [four new pairs of adjacent launches on each host](../../docs/reports/data/2026-12-14-thor-tree-verify/fixed-restarts.json),
alternating the launch order and reversing it between hosts. Both sides
used the same benchmark driver and a 32-node tree. **All 1,120 sequences
and verification counts agreed**. C8 throughput rose **6.17%** with
9,080 request verifications per build. Each C8 p95 covers 40 whole HTTP
calls, each serving eight requests.

| Clients | Original | Integrated | Change | 95% interval | p95 group seconds | Exact IDs |
|---|---:|---:|---:|---:|---:|---:|
| C1 | 41.51 | 41.94 | +1.03% | +0.67% to +1.39% | 5.36 → 5.29 | 160/160 |
| C2 | 62.21 | 64.46 | +3.62% | +3.34% to +3.87% | 5.99 → 5.79 | 320/320 |
| C4 | 87.44 | 91.85 | +5.04% | +4.87% to +5.21% | 7.16 → 6.84 | 320/320 |
| C8 | 128.84 | 136.79 | +6.17% | +6.05% to +6.29% | 8.53 → 8.00 | 320/320 |

We ran this series after checking the timestamps of the
[initial comparison](../../docs/reports/data/2026-12-14-thor-tree-verify/throughput.json).
Both hosts had run the original build first, with gaps of 150 and 139
minutes. In those initial trials the C8 gains were 5.63% and 5.89%, and
all 280 sequences and counts agreed. [Including those trials](../../docs/reports/data/2026-12-14-thor-tree-verify/sensitivity.json)
gives a C8 gain of **6.09%** (5.94% to 6.23%).

### When the scheduler groups different requests

We tagged individual requests in a [separate streaming run](../../docs/reports/data/2026-12-14-thor-tree-verify/schedules.json)
and recorded the worker's batches on both hosts. The client submitted eight
passes of 40 requests at C8, refilling clients as they finished. Each request
generated 128 tokens. Comparing the same pass and input positions across
builds, **482 of 640** responses were identical. In ten of the sixteen
paired passes, the set of requests in every forward batch and the sequence
of forward modes matched. All 400 outputs in those passes matched.

We also compared every reference pass with every integrated pass on the
same host. Of 5,120 comparisons, all 3,000 with matching membership
agreed, versus 988 of 2,120 with different membership. These counts reuse
the same outputs. A change in output can affect later membership, and the
observer can alter timing. The result is consistent with sensitivity to
batching and does not establish a direction of causation.

In a final two passes per host the client released five waves of eight
independent streams, waiting for each wave to finish. The paired runs
agreed on 146 of 160 outputs. Even this form of client pacing did not
reproduce the same internal batches. The fixed batch API comparison above
uses a single HTTP request per group.

### FlashInfer attention

FlashInfer needs exact host offsets, so these runs keep the exact-length
path. GDN still uses Triton. We repeated the fixed groups with 128 output
tokens per request. The two hosts ran the builds in opposite order. All
[280 outputs and verification counts](../../docs/reports/data/2026-12-14-thor-tree-verify/flashinfer.json)
matched, with one launch pair per host.

| Clients | Host 1 tok/s | Change | Host 2 tok/s | Change |
|---|---:|---:|---:|---:|
| C1 | 34.40 → 35.16 | +2.20% | 34.54 → 35.56 | +2.96% |
| C2 | 49.97 → 51.99 | +4.04% | 50.14 → 52.29 | +4.29% |
| C4 | 99.82 → 104.89 | +5.08% | 99.94 → 105.36 | +5.42% |
| C8 | 127.57 → 135.76 | +6.42% | 127.72 → 136.07 | +6.53% |

In a separate 32-token continuous run on host 1, 49 of 50 outputs matched.
The exception was at C4. The earlier build `3db49b8` with extra reference
checks had matched 48 of 50. These attention tests do not exercise the
opt-in FlashInfer **GDN prefill** path on B200.

## Streaming latency

The clients sent separate, continuously refilled requests to
`/v1/completions` after each primary throughput run. All first nonempty
chunks contained one token. Time to first token (TTFT) and completion
times below are in milliseconds, original → integrated. Each row pools
all observations of that workload.

| Clients | Tokens | Requests per pass | Mean TTFT | Median TTFT | p95 TTFT | p95 completion | Exact IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 | 8 | 20 | 251 → 251 | 190 → 189 | 892 → 891 | 1002 → 1000 | 480/480 |
| C8 | 8 | 20 | 571 → 559 | 372 → 388 | 1098 → 1082 | 1449 → 1437 | 470/480 |
| C8 | 8 | 40 | 712 → 700 | 524 → 499 | 1133 → 1113 | 1582 → 1533 | 2793/2880 |
| C1 | 128 | 10 | 241 → 241 | 189 → 188 | 892 → 891 | 5335 → 5290 | 240/240 |
| C8 | 128 | 40 | 472 → 455 | 413 → 386 | 1105 → 1027 | 10577 → 9804 | 877/960 |

The table reports pooled quantiles. In the 20-request C8 test, the
pooled median rose by 16 ms while the mean and p95 fell. The paired
change in **per-launch medians** was +1.89% (95% interval −1.04% to
+4.84%), with −1.89% on host 1 and +5.83% on host 2. With 40 short
requests, the pooled medians differed by about −4.8%, while the paired
change was −16.32% (−26.89% to −4.16%). Taking a percentile of all
requests and comparing percentiles for each restart can give different
answers. Request arrival times matter in both cases.

The 128-token C8 streams improved by **7.08%** in throughput (7.00%
to 7.16%). The paired change in median TTFT was −6.47% (−6.73% to
−6.10%). These independent streaming requests differ from the primary
nonstreaming `/generate` calls.

### A repeat with more short streams

After the fixed groups, the same servers handled **independent streams**
at C8. Each launch ran 30 passes of 20 requests with eight output tokens.
In the initial comparison the pooled median TTFT rose from 364 to 385 ms
and 366 to 386 ms on the two hosts. We kept the same probes in the
eight additional pairs. These streams run after a different workload
from the main series, so we report them separately.

For the **4,800 streams per build** in those eight pairs, pooled median
TTFT increased from **366 to 383 ms**. All eight launch medians rose,
a paired change of **+4.63%** (4.29% to 4.96%). Mean TTFT fell from
557 to 554 ms, p95 TTFT fell from 1,095 to 1,073 ms and p95 completion
fell from 1,447 to 1,432 ms. Output IDs matched for 4,700 of the 4,800
requests. A throughput win can still cost users time at the median.

### Why a faster run can have a later first token

Short streams were sensitive to the timing of new requests. We sent 20
requests of eight output tokens per pass. Each of 12 shuffled blocks
contained a pass with eight clients refilling on completion and two
passes with fixed submission times. The server still had eight slots.
In the fixed tests, 20 client threads sent eight requests at the start
and the next 12 in groups of 3, 4, 1 and 4.

- **Early** groups started 1,100, 1,265, 1,440 and 1,845 ms into the pass.
- **Late** groups started 1,145, 1,320, 1,500 and 1,915 ms into the pass.

The timing offsets approximate refill times from earlier runs. The
[measurements](../../docs/reports/data/2026-12-14-thor-tree-verify/arrivals.json)
include the actual submission times. P95 absolute send-time error was
under 2 ms in each fixed case. Each row below represents 240 observations
per build. Times are in milliseconds, original → integrated.

| Host | Arrivals | Median TTFT | Mean TTFT | p95 TTFT | p95 completion |
|---|---|---:|---:|---:|---:|
| 1 | Refill | 367 → 381 | 564 → 544 | 1094 → 1073 | 1449 → 1431 |
| 2 | Refill | 364 → 384 | 552 → 551 | 1095 → 1073 | 1446 → 1433 |
| 1 | Early | 346 → 411 | 548 → 547 | 969 → 1043 | 1609 → 1408 |
| 2 | Early | 383 → 422 | 572 → 577 | 971 → 1045 | 1609 → 1409 |
| 1 | Late | 426 → 372 | 601 → 533 | 1075 → 974 | 1430 → 1354 |
| 2 | Late | 434 → 372 | 601 → 520 | 1070 → 974 | 1417 → 1354 |

For example, the first three refills on host 1 arrived about 53 ms
earlier with the new build. At fixed early submission times these three
requests waited a median of 417 ms for a first token, up from 344 ms.
The next single request at 1,440 ms instead waited 221 ms, down from
525 ms. Changing when work enters the queue moves the latency cost
between requests. A service with a first-token objective should replay
its own arrivals before adopting this configuration.

### Changing the prefill chunk

The [chunk comparison](../../docs/reports/data/2026-12-14-thor-tree-verify/chunks.json)
holds the plugin revision fixed when comparing settings and holds
the chunk size fixed when comparing revisions. We used one fresh launch
per cell with the same 32-node tree, reversing the order of builds and
the four initial chunk settings between hosts. We added 256 after seeing
high first-token latency at 4,096. The 512-token setting is the benchmark
default. We did not change the serving defaults.

On each host, the rate and exact ID count below are for one C8
`/generate` pass of 40 requests with 128 output tokens each. The last
three columns show **integrated** TTFT in ms from separate C8 streams.
The eight-token test refills 20 requests per pass for 12 passes. The
128-token test refills 40 requests per pass for two passes.

| Host | Chunk | Original → integrated tok/s | Change | Exact IDs | 8-token median | 8-token p95 | 128-token p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 256 | 156.25 → 166.41 | +6.51% | 40/40 | 382 | 1,467 | 1,413 |
| 1 | 512 | 162.21 → 174.02 | +7.29% | 11/40 | 384 | 1,075 | 976 |
| 1 | 1,024 | 151.76 → 162.50 | +7.08% | 40/40 | 467 | 1,029 | 1,065 |
| 1 | 2,048 | 157.41 → 168.08 | +6.77% | 16/40 | 828 | 1,061 | 1,086 |
| 1 | 4,096 | 165.86 → 177.18 | +6.83% | 40/40 | 1,007 | 1,158 | 1,021 |
| 2 | 256 | 156.42 → 166.20 | +6.25% | 40/40 | 385 | 1,470 | 1,415 |
| 2 | 512 | 164.15 → 174.03 | +6.01% | 17/40 | 381 | 1,075 | 979 |
| 2 | 1,024 | 151.80 → 162.09 | +6.78% | 35/40 | 468 | 1,037 | 1,078 |
| 2 | 2,048 | 156.39 → 167.15 | +6.88% | 40/40 | 833 | 1,061 | 1,085 |
| 2 | 4,096 | 165.74 → 176.73 | +6.63% | 40/40 | 1,006 | 1,157 | 1,022 |

For this prompt mix we kept 512 as the main test setting. The 4,096
chunk had the highest C8 rate across these single launches but raised
median TTFT for eight-token replies from about 0.38 s to 1.01 s.
A 1,024-token chunk gave the lowest p95 for short replies, at the cost
of C8 throughput and a higher p95 for 128-token replies. At 256 the
short-response median was close to the 512 result but its p95 rose to
about 1.47 s.

Chunk size also changes outputs. Even at C1, moving from 512 to each
other size changed both appearances of the 2,266-token prompt in both
builds on both hosts. The other 18 responses matched in each comparison.
The larger chunks receive no quality claim from the 512-token tests.

## Where the time went

In [Nsight traces](../sglang_v1_tree_gpu_thor_2026-12-14/REPORT.md#device-traces)
a host readback and synchronization before building the batched mask
occurred in 69 of 69 original rounds and zero of 69 integrated rounds.
All 40 responses agreed. At an actual batch of four the median gap
between attributed GPU operations fell from 4.790 to 0.057 ms per
round. This measurement includes all uncovered time within the device
span. It does not assign every gap to the host readback.

The GPU traces also show the combined contribution of convolution and
GDN projection falling from 10.97 to 7.37 ms of mean summed kernel time.
The median time for the accepted-state update at batch four fell from
6.536 to 4.997 ms. These times describe profiled runs and overlap
different parts of the serving pipeline. They cannot be added together
to predict a throughput gain.

### Changing one setting at a time

We measured [individual switches](../../docs/reports/data/2026-12-14-thor-tree-verify/controls.json)
with the same ten inputs and 128 output tokens in fixed groups. Each
comparison uses one process per setting per host, with the order
reversed on the second host. All four rate columns are relative changes
in output tokens/s when enabling the indicated optimization. Exact IDs
and changed verification counts cover all client levels in each row.

- **Remove forced wait** compares the integrated build with and without
  `AX_FORCE_SYNC=1`. This diagnostic forces a full device wait after
  building the mask, including on single-request rounds. The original
  implementation already had a fast path for single requests. This
  experiment measures the effect of a barrier in the integrated build.
- **State update** enables `AX_GDN_TREE_SNAPSHOT` on `b1685ee`.
  **Convolution** enables `AX_GDN_TREE_CONV` on `7b4cc9d`.
  Both tests and the forced wait test use C1, C8, C4, C2, C2, C4, C8, C1,
  with 80 inputs per concurrent pass and ten per serial pass.
  The convolution-on server also serves as the control without the
  forced wait.
- **GDN projection** enables `AX_GDN_TREE_FINISH` on `3db49b8` with
  the chain tile, convolution and view optimizations off. At four or
  more requests it processes 128 value columns at once for a 32-node
  tree. The 64-only variant keeps the smaller tile at every batch size.
  Both compare with the same untuned projection in the shorter fixed
  schedule of 140 requests. Each trial uses the same precision.

These controls share some observations, use different source revisions
and vary settings that can interact. Their percentages do not add up to
the integrated result.

| Host | Change | C1 | C2 | C4 | C8 | Exact IDs | Changed counts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Remove forced wait | +2.70% | +2.62% | +2.35% | +2.02% | 500/500 | 0 |
| 1 | State update | -0.34% | +0.50% | +0.58% | +0.89% | 500/500 | 0 |
| 1 | Convolution | -0.08% | +0.07% | +0.30% | +0.48% | 500/500 | 0 |
| 1 | GDN projection | +1.52% | +1.36% | +1.58% | +2.45% | 140/140 | 0 |
| 1 | GDN projection, 64 only | +1.50% | +1.39% | +1.39% | +2.13% | 140/140 | 0 |
| 2 | Remove forced wait | +3.26% | +2.68% | +2.35% | +2.10% | 500/500 | 0 |
| 2 | State update | -0.36% | +0.53% | +1.07% | +1.08% | 500/500 | 0 |
| 2 | Convolution | +1.54% | +1.23% | +0.97% | +0.96% | 500/500 | 0 |
| 2 | GDN projection | +0.33% | +0.63% | +1.03% | +2.07% | 140/140 | 0 |
| 2 | GDN projection, 64 only | -0.12% | +0.45% | +1.08% | +1.86% | 140/140 | 0 |

### Checking the small single-client changes

Both earlier state-update trials were slightly slower at C1. We repeated
the switch in [four fresh pairs on host 1](../../docs/reports/data/2026-12-14-thor-tree-verify/single-update.json)
using the integrated build. Startup order alternated. Each process served
five consecutive C1 passes of the ten frozen inputs. The earlier decrease
did not recur. Throughput rose from 41.85 to 42.11 tokens/s, a paired
change of +0.62% (0.14% to 1.12%). All 200 outputs matched, with 5,580
request verifications on each side. The individual differences ranged
from +0.05% to +1.41%. This is a one-host follow-up on a different build.

We also tested the projection alone on `3db49b8` with the same chain
settings as in the table. We ran six launch pairs per host with 24
shorter prompts, independent HTTP requests and 128 generated tokens per
request. Each launch ran C1 then C8. Pair zero used the rotating task
order. The remaining five pairs used shuffle seeds 43 to 47. Startup
order alternated within a host and was reversed on the second host.

| Clients | Original projection | Tuned projection | Change | 95% interval | Exact IDs | Changed counts |
|---|---:|---:|---:|---:|---:|---:|
| C1 | 60.06 | 60.35 | +0.49% | +0.14% to +0.85% | 288/288 | 0 |
| C8 | 209.69 | 215.26 | +2.66% | +2.58% to +2.73% | 277/288 | 8 |

All twelve C8 pairs improved. All eleven differing sequences came from
one pair. The measured change in request verifications per second was
+2.69%. A separate host 1 trace at C1 compared the trees, accepted
lengths and full outputs of the 24 prompts over 480 rounds per setting.
No differences appeared in that trace.

## Correctness checks

The [review decisions](../../docs/decisions/2026-12-14-tree-verification.md)
describe the slot guards and the handoff from verification to the draft
model. We also checked these paths in real SGLang servers, outside the
performance runs.

- On host 1, `AX_CHECK=1` and additional reference hooks covered 1,650
  committed tree paths and 79,968 layer executions of both the convolution
  and GDN verification. The scheduler supplied all batch sizes from 1 to
  8. With automatic attention selection AX used 32 nodes up to batch 4
  and 16 nodes from batch 5. Each live convolution and its entire window
  matched the original valid-slot computation. Each in-place state update
  matched the old launch on a duplicate allocation. We also checked
  device masks, plan slots and draft positions. All 120 stress requests
  returned, including 19 observed cancellations. The usage probe returned
  to baseline and the ten single-client reference answers repeated before
  and after. [Live checks](../../docs/reports/data/2026-12-14-thor-tree-verify/validation.json)
- On host 2 we enabled the
  [radix cache](../../docs/reports/data/2026-12-14-thor-tree-verify/radix.json)
  with 40 Mamba state slots, an extra buffer and a 256-token interval.
  We sent 140 requests for 64 tokens each at C1, C2, C4, C8 and C1.
  At the last completed checkpoint we had compared 840 working-state
  commits and 840 tracking launches, including 16 rows with an active
  checkpoint. No checkpoint destination overlapped a working slot or
  another active checkpoint. Cache hits reached 2,240 tokens in a
  prefill batch and all ten C1 responses repeated.
- Counts include warmup and the layer hooks include graph construction.
  The last periodic checkpoint can omit a few final rounds. The
  stress checks compare accounting probes, which have the precision of
  the server's log. Neither test is a leak detector.

### Slot reuse without forced synchronization

We then left `AX_CHECK` and `AX_FORCE_SYNC` off. A diagnostic copied GPU
prefix lengths and request indices into pinned CPU buffers asynchronously,
checking the results after the GPU event completed. We checked each slot
against the active request, each exact length against the device value
and each reservation against the required length. The latest persisted
counts cover 3,290 plans, 9,045 rows and 830 replacements of one request
by another at the same slot. All comparisons passed.

| Host and backend | Overlap | Plans | Rows | Slot replacements | Observed cancellations |
|---|---|---:|---:|---:|---:|
| 1, Triton | On | 1,050 | 2,782 | 274 | 54 |
| 1, Triton | Off | 990 | 2,611 | 274 | 55 |
| 2, FlashInfer | On | 1,250 | 3,652 | 282 | 50 |
| 2, automatic selection | On | No observer | No observer | No observer | 48 |

The FlashInfer checks covered 1,056 handoffs using the scheduler mirror
and 194 exact copies. With Triton, turning off overlap selected exact
copies. All ten serial references agreed between overlap modes. The
separate 64-token run matched 60 of 60 outputs at C1, C2 and C4 and
12 of 20 at C8 across those modes.

Each [stress test](../../docs/reports/data/2026-12-14-thor-tree-verify/production-checks.json)
used 16 clients and 240 mixed-length requests, including intentional
cancellations. All four tests finished without request errors. Logged pool
usage returned to the starting values and each test reproduced its own
ten serial references. We also mixed greedy decoding with sampling, default
parameters, JSON schema and log probabilities. The six greedy checks
matched their standalone results in each test. This exercises request
isolation without testing the distribution of sampled outputs.

## Workload and controls

The control is AX commit `194721900035`, including the earlier single-request fast path.
The integrated AX code is `7b4cc9d625d6`. The primary comparison used the same benchmark
driver for both builds and held the drafter, tree width, sampling parameters, precision
and cache settings fixed.

- Two independent NVIDIA Jetson AGX Thor systems, each in 120 W mode with driver 595.78.
  Each run used a single GPU and one server. No cross-host model parallelism.
- SGLang and AX package versions 1.0.0, Python 3.12.16, Torch 2.14.1+cu130, CUDA 13.0,
  FlashInfer 0.7.4 and Triton 3.8.0. The [measurement data](../../docs/reports/data/2026-12-14-thor-tree-verify/throughput.json)
  includes the container digest, checkpoint metadata hashes, plugin source digests and
  effective settings. Both hosts mounted local weights read-only.
- RadixArk/Qwen3.8-27B-NVFP4 and incoai/Qwen3.8-27B-DFlash2. The main comparison specifies
  Triton attention, FlashInfer CUTLASS FP4 GEMMs and BF16 KV. The drafter has 16 positions.
  Each target verification tree has 32 nodes. AX uses batched trees for eligible greedy
  requests and GDN replay on chain rounds. The SM110 launch rule that chooses 16 nodes for
  larger batches applies only when AX selects the attention backend.
- Eight request slots, 4,096-token context, 8,192 KV tokens, 512-token prefill chunks,
  CUDA graphs and overlapping scheduling. Radix cache and FlashInfer autotune disabled.
  Greedy decoding, seed 42, 128 output tokens per request with EOS ignored.
- Ten [frozen input sequences](https://github.com/defai-digital/ax-engine-sglang/releases/download/v0.4.0/parity-expanded-ids.json)
  of 23 to 2,266 tokens. Each server warms up on the longest prompt and on eight requests.
  Both timed series start and end with a single pass over all ten prompts at C1. Each
  concurrent pass repeats the list four times. Repetitions are measurements of the
  same inputs and do not increase the number of distinct prompts.
- Continuous submission uses one HTTP request per input and refills each client on completion.
  Its concurrency order is 1, 2, 4, 8, 8, 4, 2, 1. Fixed submission sends a complete group
  to the batch API, waits for the response, then sends the next group. Its order is
  1, 2, 4, 8, 1. The server controls internal scheduling in both cases.
- Throughput is total output tokens divided by total measured wall time at each concurrency.
  Percentages compare the two builds on the same host. Latencies use the median and
  nearest-rank p95 of requests or whole groups as indicated. Comparisons pair responses
  by pass and input position. The comparator reports zero-based locations of differences.
  Startup, warmup, profiling and diagnostic checks are excluded from throughput.

## Reproduction

Install each AX revision in the same SGLang 1.0.0 environment. Use the
benchmark tools from `15026e7` or later for both. Set `TARGET` and `DRAFT`
to local checkpoints and `PROMPTS` to the frozen input file above. Choose
a separate `OUT` for each build and host. The commands below reproduce the
request order, token budgets and streaming probes. Earlier measurements
stored the continuous probes in two files, which we joined in order for
validation with the public comparator.

```bash
common=(
  --target "$TARGET" --draft "$DRAFT" --input-ids "$PROMPTS" --lanes tree32
  --slots 8 --context-length 4096 --kv-tokens 8192 --output-tokens 128
  --mem-fraction-static 0.70 --attention-backend triton
  --fp4-gemm-backend flashinfer_cutlass --kv-cache-dtype bfloat16 --port 30517
)
continuous=()
for c in 1 8 8 1; do continuous+=(--stream-probe "$c" 8 2); done
for i in {1..6}; do continuous+=(--stream-probe 8 8 4); done
continuous+=(--stream-probe 1 128 1 --stream-probe 8 128 4
             --stream-probe 8 128 4 --stream-probe 1 128 1)
fixed=()
for i in {1..30}; do fixed+=(--stream-probe 8 8 2); done

python benchmarks/sglang/bench_27b_nvfp4.py "${common[@]}" \
  --concurrency 2 4 8 8 4 2 --repeat 4 "${continuous[@]}" --out "$OUT/continuous"
python benchmarks/sglang/bench_27b_nvfp4.py "${common[@]}" \
  --concurrency 2 4 8 --repeat 4 --fixed-groups "${fixed[@]}" --out "$OUT/fixed"
```

Compare runs with identical executable and model paths. The strict check
below covers the grouped `/generate` calls. The subsequent `--stream`
comparison includes the separate, continuously refilled probes.

```bash
compare=benchmarks/sglang/compare_27b_runs.py
python "$compare" "$BEFORE/continuous/tree32" "$AFTER/continuous/tree32" --stream
python "$compare" "$BEFORE/fixed/tree32" "$AFTER/fixed/tree32" --require-exact
python "$compare" "$BEFORE/fixed/tree32" "$AFTER/fixed/tree32" --stream
```

To repeat the main comparison, use a fresh output folder and process for
each launch. Reverse the order within a pair on the second host. Switch
which build starts first on each subsequent pair. Pass all pairs in
[host and restart order](../../benchmarks/sglang/README.md#matched-server-restarts)
to `compare_27b_restarts.py --mode stream`. Keep the reference first in
each command argument regardless of run order. The fixed-group repeat
uses the same comparison mode and four new pairs per host. Check that
the startup log records the expected server settings on both sides.
The initial diagnostic drivers also recorded the server information
returned by SGLang.

For automatic selection, change `--attention-backend triton` to
`--attention-backend auto`, keep `--concurrency 2 4 8 8 4 2`, use
`--repeat 2` and omit streaming probes. The benchmark's default is FlashInfer.
For the chunk trials, use `--chunked-prefill-size` with the explicit
Triton backend.

The [kernel benchmark commands](../../benchmarks/sglang/README.md#gdn-tree-kernels-on-jetson-thor)
need the same GPU and software stack but no model weights. The local raw
bundle includes run logs, stage manifests, diagnostic drivers and outputs.
The published summary omits generated text, raw token IDs and machine paths.
