# Qwen4 restart variation follow-up

Read-only review. Do not use a GPU, start a server, or edit files.
Read `results/qwen4_rtx5090_optuna/REPORT.md`, then the calibration and
streaming validation code in `benchmarks/sglang/tune_qwen4_optuna.py`.

The follow-up runs two more default-to-default pairs on the same frozen
holdout workload and physical RTX 5090. The first pair already published
is retained as a separate historical pair. Match prompt digest, binary
revisions, GPU identity, and full resolved serving configuration across
all six launches. Each uses C1, C4, C4, C1 with 24 fixed-length timed
requests per pass. Compare launch medians, pooled per-launch TTFT p95,
within-launch and paired token agreement, server-wide acceptance length
and observed graph/eager batches. Two-second GPU telemetry on the new
pairs is descriptive, and is not a causal test or per-pass power measure.

Return up to three methodological concerns and how to present the
observed variation without claiming a confidence bound or a candidate win.

## Decisions after review

Retain all pass rates and keep the historical pair distinct. The aggregator
compares recorded provenance and resolved settings, not unrecorded server
fields. Treat 48-request tails, server-wide acceptance and thermal samples
as diagnostics. Check the prompt size of each p95 observation instead of
assuming that it comes from the longest input. The fixed pass sequence
and observed token divergence limit attribution. Neither the A/A results
nor the separate profiler capture modify the pilot's keep-defaults decision.
