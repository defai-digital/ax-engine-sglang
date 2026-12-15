# Does the Rust prefix cache speed up AX serving on Thor?

**Keep the existing backend choice for this workload.** SGLang's Rust
implementation more than halved median CPU lookup time with eight clients
sharing a prefix. Even in that case the measured CPU savings across all
index calls corresponded to about **0.04% of client time**. Throughput for
short responses changed by **+0.11%**.

The largest throughput gain, **+1.62%**, appeared with eight independent
streams, no cache hits and 128 output tokens. Those requests needed fewer
verification rounds. With fixed groups and identical outputs and counts,
the same workload showed a **+0.02%** difference. The [AX verification study](../sglang_v1_tree_thor_2026-12-14/REPORT.md)
addresses a different cost that also occurs with the radix cache off.

## What we measured

SGLang's radix index finds cached prefixes across requests. It is one
piece of CPU work for which a compatible native implementation already
ships with SGLang 1.0.0. Both servers still build and verify the same
AX candidate trees on the GPU. The comparison cannot predict the effect
of writing a different part of AX in Rust.

We used the [same two Jetson Thor systems and models](../sglang_v1_tree_thor_2026-12-14/REPORT.md#workload-and-controls)
as the verification study. Both sides use AX `7b4cc9d625d6`, 32-node trees,
Triton attention, overlapping scheduling, eight request slots, 4,096
tokens of context, 512-token prefill chunks and seed 42. This study
enables radix caching, uses a pool of 16,384 KV tokens and 80 Mamba slots
and tracks checkpoints every 256 tokens with the extra buffer.

### Checking the backend

On an earlier launch with radix caching, the log reported that the Rust
toolchain was unavailable at `cargo --version --verbose`. SGLang used
`UnifiedTreeCore`. For the comparison we set `SGLANG_RUST_BUILD_MODE=never`
for both launches, selected each backend explicitly with
`SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND` and verified the class in the
service log. Both hosts had the same bundled binary. Python used
`UnifiedTreeCore` and Rust used `RustUnifiedTreeCore`. An unexpected
class, cache hit count or effective server setting failed the benchmark.
These settings apply to the test processes only.

### Inputs and timing

Each request uses the first 1,024 tokens of the longest
[frozen input](https://github.com/defai-digital/ax-engine-sglang/releases/download/v0.4.0/parity-expanded-ids.json)
and one of eight short inputs of 23–35 tokens. We flush the server's
prefix cache before each group of eight requests.

- **Cold.** Put the short input first, giving each request a different
  first checkpoint. All reported zero cached tokens.
- **Shared.** Put the long segment first. Before timing, send the first
  1,025 tokens of the long input and request one output token. Every
  measured request reported exactly 1,024 cached tokens.

The two layouts have different token order. Compare the backends within a
layout. The workload tests cache access and generation speed, and carries
no semantic quality score.

In the stream test, each process warms up on both layouts, then runs three blocks in shuffled
order. Each block contains all eight combinations of layout, one or eight
HTTP clients (C1 or C8), and eight or 128 greedy output tokens. Every
combination includes eight streams through `/generate`, with EOS ignored.
A group starts when the client submits the requests and ends once all
streams finish. Cache flushes and priming fall outside that interval.
Time to first token (TTFT) measures the arrival of the first nonempty
chunk at each client.

## Independent streams

Each row below combines four fresh [launch pairs](../../docs/reports/data/2026-12-14-thor-tree-verify/tree-core.json)
per host. We alternated startup order within each host and reversed it on
the second. The server seed was 42 throughout. The two arms of each pair
used the same workload order, with shuffle seeds 42 through 45. Each arm
served 1,536 measured requests, 192 per row, using the same eight inputs
per layout throughout. All first chunks contained one token.

Tables show Python → Rust. Output tokens per second use total output
divided by total measured wall time. The change is the geometric mean of
the eight paired rate ratios. The 95% intervals resample whole launch
pairs within each host 20,000 times (seed 20261214). They describe
restart variation on these machines. We did not adjust them for multiple
workloads or metrics. Exact IDs require the full generated sequence to
match at the same input and repeat position.

| Layout, clients, tokens | Output tok/s | Change | 95% interval | Median TTFT, ms | Exact IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold C1 8 | 10.53 → 10.53 | -0.01% | -0.28% to +0.31% | 478 → 475 | 192/192 |
| Shared C1 8 | 25.07 → 25.03 | -0.15% | -0.66% to +0.43% | 197 → 197 | 192/192 |
| Cold C1 128 | 45.90 → 45.86 | -0.08% | -0.51% to +0.41% | 519 → 519 | 192/192 |
| Shared C1 128 | 37.96 → 37.93 | -0.07% | -0.55% to +0.49% | 198 → 198 | 192/192 |
| Cold C8 8 | 18.71 → 18.76 | +0.28% | -0.23% to +0.78% | 1723 → 1719 | 171/192 |
| Shared C8 8 | 87.94 → 88.04 | +0.11% | -0.16% to +0.38% | 257 → 257 | 192/192 |
| Cold C8 128 | 136.96 → 139.18 | +1.62% | +0.65% to +2.40% | 1724 → 1721 | 152/192 |
| Shared C8 128 | 139.93 → 140.85 | +0.65% | -0.26% to +1.73% | 257 → 257 | 179/192 |

At C1 all four differences were within 0.15% of zero. The median TTFT
was essentially unchanged on shared C8. Its pooled p95 was lower for
Rust, from 274 to 260 ms at eight tokens and 276 to 263 ms at 128.
The paired changes in per-launch p95 were −1.77% and −4.47%. Each launch
contributed only 24 observations to each percentile. The interval for
the second estimate included zero.

### Verification counts and output agreement

`spec_verify_ct` counts rounds for each request. The sum over all
requests divided by elapsed time gives verifications/s. A batched step
can contribute several counts. Multiplying this rate by output tokens
per verification gives throughput. The same identity holds for paired
geometric mean ratios. It describes the work the server completed,
including prefill and waits. It cannot identify kernel speed by itself.

At C8 with 128 output tokens each backend produced 24,576 tokens per
layout. With cold inputs, verification counts fell from 4,112 to 4,034.
Tokens per verification rose **1.94%** and verifications per second fell
**0.32%**. With shared inputs, counts fell from 5,920 to 5,881. Across
both hosts the paired changes were **+0.68%** and **−0.02%**.

The two hosts reached the shared result differently. At 128 tokens,
tokens per verification rose 2.36% on host 1 and fell 0.98% on host 2.
Verifications per second fell 1.52% on host 1 and rose 1.50% on host 2.
These are aggregate observations. They do not isolate an effect of
faster lookups. “Changed counts” gives the number of responses with a
different verification count out of 192.

| Workload | Tokens/verify | Change | Verifications/s | Change | 95% interval for rate | Changed counts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold C1 8 | 2.909 → 2.909 | +0.00% | 3.62 → 3.62 | -0.01% | -0.28% to +0.31% | 0 |
| Shared C1 8 | 5.333 → 5.333 | +0.00% | 4.70 → 4.69 | -0.15% | -0.66% to +0.43% | 0 |
| Cold C1 128 | 5.851 → 5.851 | +0.00% | 7.84 → 7.84 | -0.08% | -0.51% to +0.41% | 0 |
| Shared C1 128 | 4.197 → 4.197 | +0.00% | 9.05 → 9.04 | -0.07% | -0.55% to +0.49% | 0 |
| Cold C8 8 | 3.220 → 3.354 | +4.07% | 5.81 → 5.59 | -3.64% | -6.75% to -0.94% | 17 |
| Shared C8 8 | 5.333 → 5.333 | +0.00% | 16.49 → 16.51 | +0.11% | -0.16% to +0.38% | 0 |
| Cold C8 128 | 5.977 → 6.092 | +1.94% | 22.92 → 22.85 | -0.32% | -1.14% to +0.35% | 38 |
| Shared C8 128 | 4.151 → 4.179 | +0.68% | 33.71 → 33.70 | -0.02% | -1.29% to +1.04% | 18 |

IDs varied between launches of the same backend as well. The last two
columns compare all pairs of restarts within a host at the same repeat
and prompt position, giving 288 comparisons per cell and backend. These
comparisons reuse responses. The main intervals above use the eight
cross-backend pairs only.

| Workload | Change on hosts 1 / 2 | Faster pairs | Paired IDs | Same Python | Same Rust |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold C1 8 | -0.19% / +0.17% | 3/8 | 100.0% | 100.0% | 100.0% |
| Shared C1 8 | -0.60% / +0.30% | 3/8 | 100.0% | 100.0% | 100.0% |
| Cold C1 128 | -0.35% / +0.18% | 3/8 | 100.0% | 100.0% | 100.0% |
| Shared C1 128 | -0.40% / +0.26% | 3/8 | 100.0% | 100.0% | 100.0% |
| Cold C8 8 | +0.40% / +0.16% | 5/8 | 89.1% | 87.8% | 91.3% |
| Shared C8 8 | -0.15% / +0.37% | 5/8 | 100.0% | 100.0% | 100.0% |
| Cold C8 128 | +1.24% / +2.00% | 6/8 | 79.2% | 72.2% | 81.6% |
| Shared C8 128 | +0.80% / +0.51% | 4/8 | 93.2% | 92.7% | 91.7% |

## Fixed eight-request groups

We added a [separate control](../../docs/reports/data/2026-12-14-thor-tree-verify/tree-core-fixed.json)
after seeing the cold C8 difference. It uses eight more launch pairs,
the same eight prompts per layout, the same priming and cache checks,
and the same three blocks per process. Each block contains the four C8
workloads in shuffled order. The client submits each group as one
nonstreaming `/generate` call with the inputs in a fixed order.
Latency measures the entire call. This changes both submission and
response delivery, so only compare the two backends within a row.

| Layout, clients, tokens | Output tok/s | Change | 95% interval | Median batch, ms | Exact IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold C8 8 | 18.77 → 18.78 | +0.04% | -0.06% to +0.14% | 3410 → 3409 | 192/192 |
| Shared C8 8 | 98.51 → 98.43 | -0.09% | -0.20% to -0.002% | 650 → 650 | 192/192 |
| Cold C8 128 | 139.75 → 139.78 | +0.02% | -0.06% to +0.10% | 7319 → 7316 | 192/192 |
| Shared C8 128 | 138.52 → 138.57 | +0.03% | -0.09% to +0.15% | 7387 → 7382 | 192/192 |

All **768 output sequences and verification counts** matched. Every
throughput change was within 0.10% of zero. In the cold 128-token case,
both backends took 4,032 request verifications. The throughput change
was **+0.02%** overall, +0.06% on host 1 and −0.03% on host 2.
The streaming difference did not carry over to this control. A real
change in scheduling can matter to a service. These measurements give
little evidence that replacing CPU index operations would deliver the
streaming gain for other arrivals.

## Time inside the prefix index

We timed [calls to the index](../../docs/reports/data/2026-12-14-thor-tree-verify/tree-core-methods.json)
in separate processes with eight output tokens per request. The table
shows Python → Rust. Lookup time is median thread CPU time for one
`match_prefix` call. The percentage divides total CPU time for all
observed operations by elapsed client time in the same groups. This
includes calls that can overlap GPU work.

| Layout | Clients | Host 1 lookup, µs | Host 1 all calls | Host 2 lookup, µs | Host 2 all calls |
|---|---|---:|---:|---:|---:|
| Cold | C1 | 66.9 → 44.2 | 0.100% → 0.089% | 64.1 → 42.5 | 0.103% → 0.093% |
| Cold | C8 | 78.5 → 59.0 | 0.117% → 0.106% | 66.3 → 50.7 | 0.117% → 0.101% |
| Shared | C1 | 88.2 → 47.3 | 0.129% → 0.109% | 87.1 → 46.6 | 0.132% → 0.111% |
| Shared | C8 | 25.9 → 10.2 | 0.201% → 0.162% | 26.4 → 10.7 | 0.202% → 0.161% |

The Rust backend reduced median lookup time in every measured case.
With eight clients and a shared prefix, the difference in CPU time for
all index calls was about 0.04 percentage points of client time on each
host. This small share makes it hard to attribute a change of several
percent in request throughput to faster index calls alone.

We wrapped top-level public Python methods on the selected class,
including the Rust adapter, with `thread_time_ns` and `perf_counter_ns`.
All recorded calls on each server ran on one thread. We excluded nested
calls from separate timing and counted only complete calls inside each
client window. The 7 boundary calls took 11.4 µs combined in wall
time. The probe includes clock and adapter costs, omits work outside the
methods, and changes how often the scheduler polls. It cannot identify
how much of the measured CPU work lay on the critical path.

## How to reproduce

Use the [prefix cache benchmark](../../benchmarks/sglang/README.md#python-and-rust-prefix-cache-backends)
at `15026e7` with the same executable and checkpoint paths. Run it once per backend,
host and shuffle seed. Reverse startup order on alternate seeds. For the
fixed control, repeat with `--fixed-groups` and fresh output directories.
Run the [restart comparison](../../benchmarks/sglang/README.md#matched-server-restarts)
with `--mode tree-core` separately for each submission method. Pass Python
first in every `--pair`, even when Rust ran first. The stream driver at
`4ea8972` predates the optional fixed mode. The comparator recognizes
those files as streams.

Revisit this choice for services where profiling shows substantial CPU
time in prefix management. Large indexes, longer contexts, frequent
eviction and more concurrent clients could change the balance. These
tests used one model pair, a small cache and a maximum of eight active
requests. They do not measure the cost of a Rust extension for another
part of the plugin or a CPU assembly implementation.
