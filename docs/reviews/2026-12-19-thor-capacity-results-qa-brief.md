# Review Tendem page alignment and KV headroom

Read only. Inspect the current workspace including untracked files.
Do not change files, run tests, access models, use the network, run
other assistants or contact the Thor hosts. This is a design review
for one GPU on SGLang 1.0.0 with the mixed 27B NVFP4 Tendem drafter.

Read in order.

1. [Capacity criteria](../decisions/2026-12-17-thor-nvfp4.md#room-for-speculative-tokens-at-the-context-limit)
2. [Launcher](../../benchmarks/sglang/run_tendem_thor.sh) and
   [capacity client](../../benchmarks/sglang/bench_tendem.py)
3. [Page and EOS study](../../results/thor_nvfp4_hotpath/REPORT.md#kv-pages-and-speculative-reservations)
4. The small aggregate fields in [long prompts](../reports/data/2026-12-17-thor-nvfp4/tendem-long.json).
   Select results tpfPageLow, tpfPageSafeLow, tpfPageSafe64 and
   tpfPageWideSplit1/64. Inspect admission_observations. Use a compact
   JSON query, skip raw timing arrays.
5. The summary and per-pass retraction and occupancy fields of
   [full contexts](../reports/data/2026-12-17-thor-nvfp4/kv-capacity.json).
   The suffixes d and f mean deterministic and throughput.

The current 4,096 input-plus-output limit leaves no separate decode
reservation if all slots are full. With one-token pages, adding 64 KV
positions per slot allowed simultaneous occupancy at the limit on
both profiles. At eight slots two near-limit output mismatches
disappeared on unchunked deterministic prefill. The alternate
deterministic configuration is 64-token pages, 1,024-token chunks,
a 16,384-token prefill budget and 4,608 KV positions per slot.
One cold start passed all token checks, at 73.70 long C8 tok/s
instead of 66.57 with unit pages and 4,160 positions. Further starts
and independent tests are in progress. No global default change.

Recommend a setting for each profile. What remaining evidence or
counterexample would change your recommendation? Consider whether
aligning chunks is enough for repeatability, attainable occupancy,
the 512-position reserve, optional overrides and memory cost.
Give at most 350 words with a ranked list of concrete risks and
file references, then a proposed acceptance test. Separate evidence
from hypotheses.
