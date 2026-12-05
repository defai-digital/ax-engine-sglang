# Qwen4 active versus idle conditioning

Read only. Do not start a server, use a GPU, or edit files.
Read `results/qwen4_rtx5090_restart_variation/REPORT.md`, then
`benchmarks/sglang/probe_qwen4_warm_state.py` and the streaming client it reuses.

Four fresh servers use unchanged RTX 5090 AX defaults. Each runs four
C4 passes before and after a 45-second diagnostic interval. Two intervals
include four more C4 passes and any idle time left in the window. The other
two are entirely idle. Order is active, idle, idle, active. Every measured
pass has the same eight warmups and 24 timed prompts with 128 output IDs.
The launch-level after/before ratio is the comparison unit. Adjacent active
and idle ratios are compared in both orders, with token agreement and raw
TTFT as diagnostics. This is not a throughput result for a new setting.

Return up to three findings, including what a difference can and cannot
say about restart drift, warmup or GPU clocks. Specific fixes only.

## Decisions after review

Treat the experiment as a test of persistence after ordinary warmup, not
of clock ramp or the immediate end of a busy interval. Preserve the idle
remainder and the first pass rather than silently discarding them. Compare
launch ratios, not individual requests as independent replicates. Keep
fixed-length token-ID checks as diagnostics. Streaming chunks are not
assumed to be speculative rounds.
