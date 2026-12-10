## Verdict

One real measurement flaw exists, in the MoE probe: tactic validity is enumerated once at 2 rows and applied at 1/2/4/8 rows. The collective preflight has no flaw of that kind, but its numbers are a lower bound and need fixed interpretation rules. Before any engine change, capture the already-supported spec counters at C1/C2/C4. If the preflight clears a stated threshold, the next run is an unchanged stock TP2 control, not an AX change. If it fails, the most informative change is batch-size-gated adaptive EAGLE3 on PP2.

## Measurements (read from the report, probes, and harness)

- Tuned stock SGLang 1.0.0 PP2 runs 17.46 / 42.72 output tok/s at C1/C4, and 17.32 / 39.98 on a second boot. The C4 pooled spread is 6.4%, with passes at 42.57 and 37.68 tok/s ([REPORT.md](/Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md)).
- The best one-step 32K AX EAGLE3 lane peaks at 33.45 tok/s at C4 (extra PP slot, 34/28 split) and repeats near 18.8–19.2 at C1. At C2 it loses 11.1% on throughput (24.14 vs 27.14).
- At scheduler batch size 2, grouped MoE GEMM GPU-event sums are 26.68 ms per rank-0 step for the wider verify input versus 15.13 ms for native decode. These are sums, not round-trip latency or exclusive cost.
- Post-timing C4 trace medians: rank-0 target step 30.7 ms stock vs 43.9 ms EAGLE3, rank-1 37.7 vs 47.0, rank-0 pipeline-output wait 9.1 vs 99.5 ms. The extra native slot cut that wait to 11.2 ms and raised C4 17.2%, without making target work cheaper.
- Native verifier advance is about 1.5–1.8 tokens per verify at width 2 (one-step 32K) and 2.0–2.6 at width 4 (three-step full vocabulary). These come from verifier logs, not the request-level counters.
- The harness already captures per-request `spec_verify_ct`, proposed drafts, and correct drafts when asked, and pools accept rate plus tokens per verify per concurrency ([bench_minimax_thor.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/bench_minimax_thor.py:94)). The reported EAGLE3 lanes did not publish these counters.
- Kernel quality gates hold: Q/K fusion outputs are bitwise equal to native, and every timed lane scored 8/8 on the objective check. C4 text digests agree only 6/16 across routes and 4/8 within a route, so greedy C4 output is not bit-stable under batching.
- The MoE probe loads all 256 experts of the pinned NVFP4 layer, replays a 16-call CUDA graph per variant, checks bitwise equality against eager and against changed inputs, warms the GPU before timing, and sweeps paired and independent routes ([probe_minimax_nvfp4_moe.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/probe_minimax_nvfp4_moe.py)).
- The collective probe captures `graph_ops` back-to-back NCCL all-reduces (8/16/32, default 16) at rows 1/2/4/8 for 8-byte Q/K sums and 6 KiB hidden states, records per-rank GPU-event means, barriers only between sizes, and holds the process group 60 s so a controller can validate live sockets ([probe_thor_allreduce.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/probe_thor_allreduce.py)).

## Estimates (derived, with assumptions)

- MoE cost per token at SBS2: EAGLE3 advances ~1.65 tokens per 26.68 ms of MoE sums (0.062 tok/ms) versus native 1 token per 15.13 ms (0.066 tok/ms). The verify is roughly tied on MoE sums alone, so draft work plus pipeline overhead fully explains the C4 loss. Directional only, because sums can overlap.
- TP2 collective budget: 62 layers (31/31 split) × 3 collectives per decode step = 186 collectives per step. Roughly, TP2 beats PP2 only if 186 × mean critical-path collective cost fits inside PP2's per-step wait plus bubble. That implies a per-collective bar near ~150 µs at C1 but only ~50 µs at SBS2, with rows-2 messages doubled. Treat both as order-of-magnitude gates, not pass criteria.
- TP2 prefill moves about 62 × 2 × rows × 6 KiB per round, versus one boundary transfer of rows × 6 KiB under PP2. At a 512-token chunk that is hundreds of megabytes over 10GbE, so TTFT likely regresses under TP2 even if decode ties. TTFT must be a first-class readout.
- Significance floor: C4 boot-to-boot spread is ~6%, so the +2.1% layer-split and +1.6% fusion deltas are noise, while the +8.4% C1 EAGLE3 win exceeds the ~1% C1 spread and is real.

## Hypotheses (each with its settling test)

- The C4 loss is pure cost-per-verify-row, with flat accept rate across loads. Settle with the spec counters at C1/C2/C4; a falling accept rate would instead implicate load-dependent numerics, which the 4/8 within-route C4 digest agreement makes plausible.
- A pinned CUTLASS tactic or finalize setting recovers part of the MoE gap. Settle with a fixed staged sweep (see flaw below), then a full-model confirmation, since one-layer means are not step time.
- TP2 on the 10GbE socket lane is credible at decode rows. Settle with the preflight under the interpretation rules below, then a stock TP2 control.
- The probe's `tune_max_num_tokens=512` selects the same stock tactic as serving. Unverified from this workspace; the operator must confirm against the installed SGLang 1.0.0 call path before treating probe "stock" as serving stock.

## The one probe flaw: single-shape tactic enumeration

[probe_minimax_nvfp4_moe.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/probe_minimax_nvfp4_moe.py:155) queries `get_valid_tactics` once with a rows-2 sample, then times and validates the same profile pairs at rows 1, 2, 4, and 8. Tactic validity is shape-dependent: the API takes problem shapes as inputs, and this repo's own FP8 harness intersects valid tactics across every operand shape ([ab_fp8_verify.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/ab_fp8_verify.py:71)). A pair valid at rows 2 but invalid at rows 8 can therefore crash the sweep or silently fall back while wearing the pair's label, and pairs valid only at other shapes are rejected before testing. This flaw is dormant in the controls-only sweep (`None`/`-1` profiles) but active for exactly the pending staged tactic decision. Fix it by re-querying valid tactics per row count, intersecting within each case, allowing per-shape pairs, and flagging any pair whose timing and outputs both tie fallback as a suspected silent fallback.

## Collective-preflight interpretation rules

- Read the result as a lower bound: 16 back-to-back collectives on an idle GPU, divided per op, omit compute interleave, HBM contention on unified memory, and connection cool-down between layers.
- Ranks free-run through 60 unpaired samples, so per-op critical path is unrecoverable. Use the max across ranks of median and p95, never one rank's file.
- Require per-op time to be flat across `--graph-ops` 8/16/32; a drop with more ops marks amortization or pipelining artifacts.
- Socket attribution lives only in the 60 s controller window plus the recorded NCCL environment. Store the socket evidence and the controller verdict next to the JSON, and treat a handshake timeout as an unattributed run even though the results file exists.

## Recommended sequence

1. Capture counters first (no engine change): rerun the pinned one-step 32K workload with spec-counter capture at C1, C2, and C4. Record accept rate and tokens per verify per level plus the realized batch-size mix. This decides whether the adapter gates on batch size (flat acceptance, cost-driven loss) or needs a numerics investigation (falling acceptance).
2. If the preflight clears the bar (projected 62 × (p95 Q/K + 2 × p95 hidden) at rows ≤ 2, max across ranks, small against the ~50–150 µs-per-op budget, flat across graph depths, socket path verified): run the unchanged stock TP2 control first with identical graphs, CUTLASS, PP-overlap-equivalent flags, BF16 KV, and native target confirmation. Compare PP2 against PP2 and TP2 against TP2 separately, with throughput, TTFT, trace/graph evidence, and objective plus blinded open-answer quality. Only then run a matched AX TP2 candidate. Note the TP1 Q/K fusion does not transfer to TP2.
3. If the preflight fails: implement SBS-gated adaptive EAGLE3 on PP2 (one-step 32K speculation when the scheduler batch is 1, native AR otherwise), keeping the native verifier and BF16 KV. This keeps the repeatable C1 win and deletes the C4 loss by construction, and the C2 data already suggests the cutoff sits between SBS 1 and 2.
4. Defer further PP bandwidth work: the extra slot already cut the C4 wait to ~11 ms and the relay-only prototype left it at 96.6 ms, so bytes on the wire are not the bottleneck. Any relay-precision reduction preserves weights but perturbs activations, so it needs disclosure and a full quality recheck, and its effect on acceptance is measurable through the new counters.
5. Any weight-format change (Marlin isolation, FP8, repacking) needs disclosure, a same-format stock control, and rerun of objective plus blinded quality, because native tuning is not an AX-only gain. Do not weaken existing baselines: every new AX lane must face a stock lane carrying the same best-known native options.

Key files: [REPORT.md](/Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md), [probe_minimax_nvfp4_moe.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/probe_minimax_nvfp4_moe.py), [probe_thor_allreduce.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/probe_thor_allreduce.py), [bench_minimax_thor.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/bench_minimax_thor.py), [minimax-thor.md](/Volumes/Ext16TR0/code/ax-engine-sglang/docs/minimax-thor.md).
