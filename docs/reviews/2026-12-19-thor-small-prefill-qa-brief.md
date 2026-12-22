# Small prefill graphs for deterministic Tendem on SM110

Read only. Review the working tree, including untracked files.
Do not modify files, run tests, contact the servers, delegate work,
access private configuration or fetch data. This is an offline
design review of the SGLang 1.0.0 single-rank launcher.

Read in order.

1. [The two page and chunk configurations](../../results/thor_nvfp4_hotpath/REPORT.md#full-occupancy-on-a-second-tendem-prompt-set)
2. [The graph count experiment](../../results/thor_nvfp4_hotpath/REPORT.md#limiting-deterministic-prefill-to-13-graph-sizes)
3. [Launcher](../../benchmarks/sglang/run_tendem_thor.sh),
   [fixed and streamed groups](../../benchmarks/sglang/bench_tendem.py)
   and [capacity test](../../benchmarks/sglang/check_thor_capacity.py)

On the second prompt set, 8-slot B with 38 prefill buckets had 426
and 428 ms p95 time to first token. With exactly the same settings
except 13 prefill buckets (32 through 1,024), p95 reached 524 and
615 ms. Each launch ran three passes of 24 streams. Only the first
eight requests in the first pass crossed 500 ms. The first group
has 835 tokens. The scheduler admitted 831 then four. The server
log shows a graph miss at four with 13 buckets and a hit with 38.
The installed prefill runner rejects padding larger than 2x actual
tokens. Its default first bucket is four. The 13-bucket launch
saved at least ten seconds of capture. Long runs and output hashes
were within the documented gates. We will test extra sizes on the
same device and include new prompts and near-limit probes.

Recommend a specific list of small sizes for the chunked profile,
and the smallest decisive A/B with acceptance and rollback criteria.
Consider alignment, short final fragments, cache capacity, startup
time and repeatability. Distinguish evidence from untested assumptions.
Answer in English in at most 280 words.
