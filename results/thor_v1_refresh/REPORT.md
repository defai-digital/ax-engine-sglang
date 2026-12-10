# Jetson Thor refresh and QSFP validation · December 10, 2026

## Why the README still had 0.5.x numbers

The previous Tendem table was measured on both hosts on December 2 using
stock SGLang 0.5.23 and AX 0.7.0. Its later README update changed how the
two historical rates were presented, but did not rerun them. The previous
Qwen4 comparisons used a 0.5.24 development runtime and different stock
lanes on the two hosts. The existing 1.0.0 C1–C8 study used one host and a
different drafter and prompt set, so it cannot replace either older
measurement. The legacy per-host tables and charts stay in the
[performance archive](../../docs/performance.md#jetson-thor-qwen38-27b).

As of this run, [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)
was the current stable release. AX Engine 1.0.0 was installed from repository
commit `1bc28be8b483e13e38756b66ed3c4c61a46eb96e`, which pins
`sglang==1.0.0`. This AX version is a source build, not a claim that 1.0.0
is available on [PyPI](https://pypi.org/project/ax-engine-sglang/).
Both hosts used the official SGLang image at digest
`sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97`.
Stock lanes used `SGLANG_PLUGINS=none` and AX lanes loaded only
`ax-engine`. The two timed AX builds produced the same wheel SHA-256
`2f50875b11e8e03304d7063b5bdb5a2bfc2606b26676f732be5ead8b94eca2a4`.
The pinned image includes PyTorch 2.14.1+cu130, FlashInfer 0.7.4 and
Transformers 5.19.0.

## Run order and measurement rules

1. Stage the pinned image, AX source and frozen inputs on both 120 W
   Jetson Thor SM110 hosts. Validate the same Tendem target, BF16 and mixed
   NVFP4 drafter and receipt inputs on both hosts.
2. Run separate loopback benchmarks on both machines in parallel, one
   model server at a time per host. For Tendem, retain the original
   24 interleaved prompts, seed 42, four separate warm-up prompts, 128 greedy
   output tokens, C1/C4/C4/C1 and four request slots. Pool each host's two
   equal-load passes by total output tokens divided by summed wall time.
   Average the two host rates with equal weights only when both passed
   the same route, releases, settings and input checks. That number is
   per host, not aggregate throughput of a distributed server.
3. After both GPU benches exit, reserve both hosts for TCP goodput and
   RTT on the 2.5GbE management path and a single dedicated QSFP lane.
   Do not run an inference benchmark during the link stress test.
4. Run stock, non-speculative, two-node PP2 on both links. Rank 0 drives
   HTTP locally, PP/TP settings, target and prompt IDs stay identical, and
   the NCCL and Gloo socket interfaces follow the selected path. Record link
   attribution independently of the throughput. Remove temporary addresses
   and stop both dedicated containers when the test exits.

The Tendem checkpoint revisions and prompt provenance are in the
[original report](../jetson_thor_tendem/REPORT.md#hardware-and-checkpoints).
This run checked that both hosts still point to the original measured model
paths and have matching config, target shard-index and receipt SHA-256
sums. The target and drafter weight SHA-256 checks were done when those
snapshots were staged for the December 2 study.
[Input fingerprints](../../docs/reports/data/2026-12-10-thor-v1-refresh/inputs.json)
The Qwen4 launch reused the older Qwen4 checkpoints and receipts. On both
hosts, stock DFlash2 and both AX mixer modes failed before serving because
the official image's Transformers did not recognize `qwen4_moe`. There is
no 1.0.0 Qwen4 throughput or mixer comparison. Keep the
[historical Qwen4 numbers](../../docs/performance.md#jetson-thor-qwen4-35b-a3b)
with their original development runtime until the checkpoint is supported
by the stable stack.

Stock SGLang 1.0.0 also rejected the mixed NVFP4 Tendem drafter on both
hosts. The weight loader received a `[1024, 5120]` tensor for the
`[1024, 2560]` quantized parameter. That is a startup failure, not zero
throughput. Use the same BF16 drafter on both engines to measure the
engine speedup. Any measured AX NVFP4 value is a configuration result, not
a matched stock comparison.

## Tendem results

With the same BF16 Tendem drafter, AX Engine 1.0.0 reached
**52.54 tok/s at C1** and **139.54 tok/s at C4**, up **45.4%** and
**49.3%** over stock SGLang 1.0.0.
All cells are end-to-end output tok/s. A dash indicates that the lane
did not complete. Stock used the 16-position built-in DFlash2 chain. AX
used a 16-position drafter with a maximum of 32 verify nodes, 16 nodes
per grouped request, threshold 2, and width-eight GDN replay for chain
rounds. The reported SGLang verify shape is 32 on the AX routes, not a
different 32-position drafter.

| Engine | Drafter | Thor-01 C1 | Thor-01 C4 | Thor-02 C1 | Thor-02 C4 | Mean C1 | Mean C4 |
|---|---|---:|---:|---:|---:|---:|---:|
| Stock SGLang 1.0.0 | BF16 | 36.14 | 94.01 | 36.14 | 92.96 | 36.14 | 93.49 |
| Stock SGLang 1.0.0 | NVFP4 | — | — | — | — | — | — |
| ax-engine-sglang 1.0.0 (source) | BF16 | 52.65 | 139.62 | 52.42 | 139.45 | 52.54 | 139.54 |
| ax-engine-sglang 1.0.0 (source) | NVFP4 | 61.42 | 148.21 | 61.66 | 147.38 | 61.54 | 147.80 |

![Versioned per-host-mean Tendem throughput chart.](../../docs/figures/jetson-thor-tendem-v1-throughput.svg)

These are serving-speed and startup-compatibility measurements, not a new
answer-quality evaluation. The separate
[1.0.0 quality report](../sglang_v1_quality_thor_2026-12-10/REPORT.md)
used different prompts and a different DFlash2 drafter.
[Measurements and pass receipts](../../docs/reports/data/2026-12-10-thor-v1-refresh/measurements.json)

## QSFP link results

Each condition used 20 source-bound ICMP pings from each host and one
five-second TCP stream in each direction, with both model servers stopped.
The routes resolved to their intended interfaces. Median RTT is shown as
Thor-01 / Thor-02. TCP columns are receiver goodput.

| Path | Link rate (Gb/s) | 01 → 02 (Gb/s) | 02 → 01 (Gb/s) | Median RTT (ms) | TCP retransmits, forward / reverse |
|---|---:|---:|---:|---:|---:|
| Management Ethernet | 2.5 | 2.35 | 2.35 | 1.12 / 1.08 | 0 / 0 |
| QSFP lane 0 | 10 | 6.01 | 6.05 | 0.85 / 0.83 | 64 / 37 |

The measured TCP goodput was roughly 2.6× the management path. The QSFP
lane did not saturate its 10GbE line rate in this single-stream test.
These are networking results, not distributed model throughput.

## Stock SGLang 1.0.0 PP2 results

The same Qwen3.8-27B NVFP4 model used one GPU per rank, tensor-parallel
size one, pipeline size two and autoregressive decoding. Both paths
used eager prefill and decode, BF16 KV, Triton attention, FlashInfer
CUTLASS FP4 GEMMs, an 8,192-token KV pool and the same eight request
slots. The rank-0 loopback client sent eight fixed prompts per
pass, with seed 42 and 64 greedy output tokens. After the warm-up runs,
it timed C1/C4/C4/C1. Reported request p50 is the median of the two
matching pass medians, not time to first token.

| PP2 interconnect | C1 output tok/s | C4 output tok/s | C1 request p50 (s) | C4 request p50 (s) |
|---|---:|---:|---:|---:|
| Management Ethernet | 6.18 | 33.41 | 10.33 | 7.65 |
| QSFP lane 0 | 5.94 | 36.19 | 10.78 | 7.06 |

Moving from management Ethernet to QSFP changed throughput by
**−4.0% at C1** and **+8.3% at C4** in this pair of launches. The
management C4 passes were 30.23 and 37.34 tok/s, while the QSFP passes
were 36.74 and 35.64 tok/s. The fastest management pass beat both QSFP
passes, so the pooled C4 gain does not establish a repeatable speedup.

Both ranks' NCCL bootstrap and socket transport logs, live TCP peers and
receiver byte counters confirmed the selected path. About 126 MB was
received by rank 1 over each path across warm-up and timed serving. The
QSFP driver TX figures were inconsistent with peer RX and are omitted
from the published counters. This comparison does not test AX
speculative decoding over PP2 or establish a speedup over an equivalent
one-host server.

## QSFP interpretation

Each Thor reported four live 10GbE lanes, with no RDMA device detected.
That is the active host mode, not the cable rating. Both drivers returned
operation-not-supported for the QSFP module read, so the installed cable
part number was not confirmed. NVIDIA documents a separate 25GbE-per-lane
boot configuration that requires reflashing, and used a 4×25GbE-rated
MCP1600 QSFP28 copper cable for that test. Four lanes can offer 100 Gb/s in
aggregate in that configuration, not on a single lane. This experiment did
not reflash either Thor, change the management path, or tune MTU. [NVIDIA Jetson Thor QSFP guide](https://docs.nvidia.com/jetson/archives/r39.2/DeveloperGuide/SD/Kernel/Enable25GbEthernetOnQSFP.html)

Keep two use cases separate. Independent AX replicas can serve different
requests in parallel. This can increase aggregate capacity without
splitting any one request, and does not need a fast inter-GPU link. This
is the next comparison to run if the model fits on one Thor. Use the
same global load, and compare total throughput and p95 time to first token
for one versus two replicas. If the model cannot fit on one Thor,
PP2 instead lets the hosts split the weights of a single model across
two stages. Stock SGLang 1.0.0's integrated DFlash does not support
ordinary PP2, and AX's TreeSpec delegates to that constraint. AX GDN
Replay also requires PP1. The PP2 comparison uses stock autoregressive
decoding, not the AX speculative routes in the single-host chart.
[SGLang 1.0.0 speculative validation](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/speculative_hook.py) ·
[Earlier Flash-Next PP2 study](../../docs/reports/2026-11-19-jetson-thor.md)


## Design review

The [QA brief](../../docs/reviews/2026-12-10-thor-refresh-qa-brief.md) went
to [Codex](../../docs/reviews/2026-12-10-thor-refresh-qa-codex.md),
[Grok](../../docs/reviews/2026-12-10-thor-refresh-qa-grok.md),
[Muse](../../docs/reviews/2026-12-10-thor-refresh-qa-muse.md), and
[AGY](../../docs/reviews/2026-12-10-thor-refresh-qa-agy.md). The reviewers
agreed that missing lanes must not enter the two-host mean, and that seeing
NCCL bootstrap alone is insufficient to verify the data path. The summarizer
checks successful pass receipts, resolved settings, and matching workloads.
The PP2 runner pins the socket transport, checks both rank logs for the
selected interface, verifies the live TCP peer, and records both interfaces'
traffic. Muse flagged the double equals in the Docker argument. This is
intentional: Docker's value starts with `=`, which requests exact name
matching in NCCL. [NCCL network settings](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-socket-ifname)

The short PP2 experiment uses one timed launch per path in management/QSFP order.
The two timed passes per load do not control for launch order, thermal drift
or caching. Use counterbalanced launches and a longer-prefill workload before
making a deployment-level performance claim. There is no matched PP1 AR
control in this test. The earlier single-host table used different graph,
prompt and output settings and cannot serve as that control.

## Reproduce

Install the AX checkout above into the pinned image with
`python -m pip install --no-index --no-deps --no-build-isolation /path/to/ax-engine-sglang`.
Mount frozen model and receipt inputs read-only. Run the single-host harness
in an isolated server environment on each host. The lane order can be
reversed on the second host to reduce order bias, and a new output
directory can be used to retry only the affected lanes.

```bash
python benchmarks/sglang/bench_thor_v1_refresh.py --out /work/thor-results \
  --tendem-target "$TARGET" --tendem-bf "$BF16_DRAFT" --tendem-nv "$NVFP4_DRAFT" \
  --tendem-receipts "$BF16_DRAFT/receipts" --qwen4-target "$QWEN4_TARGET" \
  --qwen4-draft "$QWEN4_DRAFT" --qwen4-prompts "$QWEN4_PROMPT_IDS"
```

After both hosts are idle, run the two-node tests from a coordinator with
SSH access. Both hosts need the image and matching model snapshots at
the supplied home-relative paths. `iperf3`, `iproute2`, `curl` and
non-interactive permission to add and remove the dedicated link IPv4
addresses are needed. Each output directory must be new.

```bash
python benchmarks/sglang/bench_thor_qsfp.py network --hosts "$HOST_A" "$HOST_B" \
  --out /tmp/thor-link
python benchmarks/sglang/bench_thor_qsfp.py pp2 --hosts "$HOST_A" "$HOST_B" \
  --out /tmp/thor-pp2 --model-subdir "$TARGET_HOME_RELATIVE" \
  --receipts-subdir "$RECEIPTS_HOME_RELATIVE" --port 30680
```
