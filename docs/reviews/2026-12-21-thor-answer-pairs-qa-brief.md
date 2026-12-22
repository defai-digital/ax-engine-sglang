# Checking per-prompt stability with normal EOS on Thor

Read only. Use the named files in the checkout. Do not edit,
run tests, connect to servers or open data outside the checkout.

On the first pair of deterministic Tendem launches, fixed 16
and 32 verification nodes each scored 84/88 strict and permissive.
However, the 16-node arm lost one previously correct answer
and gained a different one. Only 14/88 ID sequences matched.
Each arm was internally repeatable. The Qwen4 BF16 trial also
needs paired checks of output hashes, finish, length and
verification counts across both submission modes. The normal-EOS
client saves hashes and scores, unlike the fixed-length checks
that store IDs.

Read in order

1. `benchmarks/sglang/bench_thor_answers.py` and
   `ax-engine-sglang/tests/test_thor_answers.py`.
2. `benchmarks/sglang/compare_qwen4_runs.py` and the
   `compare_ids` helper in `benchmarks/sglang/bench_tendem.py`.
3. `benchmarks/sglang/README.md` for the Thor answer commands
   and `results/thor_nvfp4_hotpath/REPORT.md` for "Qwen4 with
   smaller BF16 tiles" and "Tendem with 17 prefill sizes and
   normal EOS".

Answer in at most 280 words. Give a decision on a small offline
comparator for two existing bench_thor_answers receipts. Identify
the most important alignment and validation checks, how to
distinguish ID, count and score regressions when the protocol
order reverses, and which conditions should be opt-in failures.
Address target-only controls, one-token stops and the absence
of an answer-key digest in the earlier data. Recommend the smallest
useful scope and name two regression tests.
