# Read-only design review of near-capacity Tendem serving on one Thor

Read only. Do not change files, create agents, run tests, inspect remote
hosts or access credentials. Use only repository sources. Give advice
for the eight- and four-slot Jetson Thor launcher on SGLang 1.0.0.

1. Read `benchmarks/sglang/run_tendem_thor.sh` and
   `ax-engine-sglang/tests/test_tendem.py`.
2. Check `ax-engine-sglang/ax_engine_sglang/plugin.py` and the model and
   tree conditions in `ax-engine-sglang/ax_engine_sglang/defaults.py`.
3. Read the long-prompt and admission sections in
   `results/thor_nvfp4_hotpath/REPORT.md`, then inspect the existing
   test in `benchmarks/sglang/bench_tendem.py`.

The served context is 4,096 and the launcher allocates 4,096 KV
tokens per slot. The resolved tree uses 32 verification positions,
15 steps and top-k two. SGLang's 1.0.0 `get_decode_reserve` uses twice
the larger of verification tokens or steps times top-k with unit pages.
For larger pages it uses twice the larger of verification tokens or
`ceil((p - 1 + steps) / p) * p * top_k`. With pages of 64, 128 or 256
and unchunked prefill, we measured four, four and twelve retraction
events in the 32,768-token pool. The 256-page test changed the same
greedy response twice across 160 comparisons. We are testing extra
headroom separately. This finding alone says nothing about unit pages.

Should the **unit-page** launcher reserve 64 extra KV tokens per slot?
We plan cold starts with and without the extra capacity, simultaneous
4,032-token prompts and 64-token replies, ordinary short controls and
idle KV checks. What would disprove a need for the extra capacity?
What would justify it? What could be confounded by more memory or
different admission? Give the most important missing control, a
short decision rule and any code or stability hazard. Separate
observed evidence from assumptions. Limit the answer to 400 words.
