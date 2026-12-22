# Qwen4 wider BF16 projections on Jetson Thor

Read-only design review in this checkout. Do not edit files, call other agents, access the network, run commands on devices, execute benchmarks or change the workspace.

## Reading order

1. The "Deterministic BF16 matrix multiplications" section of `results/thor_nvfp4_hotpath/REPORT.md`, including the wider outputs, Qwen4 traces and Tendem stream overlap. The current Qwen4 opt-in has ten products, 22 tile rules and four paired starts per width and slot count. The Tendem serving switch was removed.
2. `ax-engine-sglang/ax_engine_sglang/ax_thor_bf16.py`, `ax-engine-sglang/tests/gpu_thor_bf16.py`, `ax-engine-sglang/tests/test_thor_bf16.py`.
3. For exact timings, the Qwen4 `larger_output_controls` record in `docs/reports/data/2026-12-17-thor-nvfp4/thor-matmul.json` has the raw samples from two isolated sweeps.

## Proposal to test

Keep the same explicit opt-in. On the day-0 Thor stack, consider only BF16, K=2048 and N in {2560, 8192, 9216, 12288, 12352}, batch-invariant matmul with at most 32 rows and the same bias, layout and alignment checks. Try BM=16 for 1–16 rows, BM=32 for 17–32, BN=128 and four warps. Leave larger batches and the vocabulary head alone. The two kernel sweeps support these rules. We still need equivalence for all rows and tails, live values, graph timings and same-server HTTP comparisons between the two opt-in versions. The public default stays off.

## Answer

Give a go or no-go for a controlled trial. Identify concrete performance and correctness risks. Specify a minimal test and promotion gate, particularly when some requests use over 32 rows. Say where resource limits might make the larger tiles a poor trade. Cite relevant functions. Limit to 300 words.
