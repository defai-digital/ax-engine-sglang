# Which Thor tile policies merit a serving option?

Read-only QA and design review. Work only in the checkout including untracked sources. Do not edit files, run tests or benchmarks, use other agents, access a device, or use the network.

## Read in order

1. The section “Deterministic BF16 matrix multiplications” through “Why Tendem kernel gains did not reach clients” in `results/thor_nvfp4_hotpath/REPORT.md`. Distinguish the primary paired series from the earlier Qwen4 pilot. The final installed-package section and other ongoing experiments will be updated separately.
2. If useful, inspect the relevant parts of `docs/reports/data/2026-12-17-thor-nvfp4/thor-tiles-http.json` and `thor-tile-profiles.json` in the same directory. Compare the two models only within their own paired launches.
3. Read `ax-engine-sglang/ax_engine_sglang/ax_thor_bf16.py` and the launch gates in that package’s `defaults.py` and `plugin.py`, then `ax-engine-sglang/tests/gpu_thor_bf16.py` and `benchmarks/sglang/run_tendem_thor.sh`.

## Questions

Given the client rates, numerical comparisons, stream overlap and cost of maintaining the two policies, decide separately whether Qwen4 and Tendem should be off by default, automatically enabled, diagnostic only, or removed. For any option you would remove, recommend the smallest maintainable way to keep the experiment reproducible. Identify a concrete gate or measurement that might change the decision. If changing a switch after this paired series, what needs retesting for a defensible release?

## Answer

Give a verdict for each policy, the decisive evidence, up to three specific issues or tests and one residual risk. Cite file names or functions. Limit the answer to 350 words.
