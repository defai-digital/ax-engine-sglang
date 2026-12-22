# Sixteen verification nodes on the deterministic Tendem tree

Read only. Review files in this checkout. Do not edit or run
anything, contact a server or open local receipts. Limit your
answer to the design and avoid private paths.

On df-thor-02 we can test a fixed 16-node verification tree with
the same 16-position draft, 8 slots, greedy requests, Triton,
64-token pages, a 1,024-token chunk, the 17 prefill graph sizes
and 36,864 KV positions. The deterministic command uses 32 nodes
throughout. The throughput configuration changes shape when five
requests run. That switch affects greedy replies. Our earlier
fixed-16 test used a different chunk size, page size and prompt
set. No launcher changes have been accepted here.

Read in order

1. `results/thor_nvfp4_hotpath/REPORT.md` from "Node policy and
   request scheduling" through "Separating the node policy and
   deterministic inference", then "Repeating the holdout with the
   17 prefill sizes".
2. `benchmarks/sglang/run_tendem_thor.sh` and
   `ax-engine-sglang/tests/test_tendem.py` for profile boundaries.
3. `ax-engine-sglang/ax_engine_sglang/defaults.py` for the tree
   policy and draft block and `ax_btree.py` for tree width.
4. `benchmarks/sglang/bench_tendem.py`, `bench_thor_answers.py`
   and `check_thor_capacity.py` for measurements.

Consider changing only the launcher's FC1_TREE_N in a private
copy. Use four balanced pairs of fresh starts, C1/C4/C8 streams
of 72 prompts at 128 tokens and 88 numerical questions in both
submission modes. Compare greedy replies within each configuration
against its C1 and restart, and report differences across settings
and against AR. Only consider an explicit alternative if C8
streaming improves by at least 2% consistently, first-token time
holds, greedy repeats and strict answer counts hold, and the
full-context turnover checks pass. Keep the default and report
tradeoffs at lower occupancy and on complete replies.

Give a verdict and up to three actionable risks or improvements
in under 300 words. Name the file or metric, the condition and
a test. Address whether the proposed gate is sufficient and
how to avoid misrepresenting verification width or parity.
