# Qwen4 DFlash2 Optuna pilot review

Review read-only. Do not launch a server, contact a GPU pod, or edit files.
Read these in order.

1. `results/qwen4_rtx5090_launch_safeguards/REPORT.md`
2. `benchmarks/sglang/run_qwen4_5090.sh`
3. `benchmarks/sglang/bench_qwen4_dflash2.py` and `compare_qwen4_runs.py` in the same directory
4. `benchmarks/sglang/tune_tree_optuna.py` for the existing, separate tree tuner

The proposed runner is benchmark-only. It screens the three remaining
configurations in a fixed width-{4,8} × prefill-{32,64,128;32,64,128,256}
grid against the unmodified AX defaults (4, bounded). Each Optuna trial
uses fresh servers, two timed passes per route and alternating launch
order. Infeasible launches and first-token tail regressions do not rank.
No early pass pruning. Shortlist at most two candidates and evaluate each
against the defaults with two fresh launches per route in ABBA order, on
a disjoint tokenized workload. Compare end-to-end rates in both pairs
and retain exact output comparisons as a diagnostic, not proof of quality.
Keep separate per-GPU studies, pinned model inputs, resolved server
settings, and raw receipts. Do not change runtime defaults.

Return up to five findings ordered by severity. For each, name the
failure mode, propose a concrete check or fix, and separate blockers
from optional improvements. Focus on validity, feasibility, and launch
ownership. Do not market the fastest screen result as a verified win.

## Decisions after review

The panel agreed that the old 19–21-token workload could hide the effect
of removing the 256-token bucket. The pilot now uses disjoint length-mixed
samples, checks the launch's resolved configuration and capture log, and
records observed prefill graph or eager batches. It checks process and GPU
ownership before timing and aborts on a failed reference instead of
ranking candidates against a missing control.

The panel also flagged restart noise, pooled-tail noise and lack of exact
greedy parity. The implementation keeps the screening score separate from
holdout results, applies both gates independently in each holdout pair and
adds a default-to-default calibration mode. The per-pair TTFT test pools
48 requests at each concurrency, so it remains a small-sample diagnostic.
The exact-output switch is opt-in because the prior stock/reference runs
were not repeatable. Performance-only results cannot change defaults or
stand in for a deterministic reference or quality evaluation.
