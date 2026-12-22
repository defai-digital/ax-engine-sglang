# Verify the remaining Jetson Thor release questions

Read-only review of local changes relative to `ccc5db3`. Do not edit
files, call external services, connect to either device or run tests.
Review only the questions below. Hardware measurements continue while
this review runs. Ignore unrelated files and pending report sections.

## Reading order

1. `docs/decisions/2026-12-17-thor-nvfp4.md`, especially the final
   review. The earlier reviews questioned initialization order.
2. `ax-engine-sglang/ax_engine_sglang/defaults.py`, in particular
   `_plan_qwen4_thor`, `plan`, `resolve` and `install`. Check the
   resolution tests in `test_quality_profile.py` and `test_defaults.py`
   under `ax-engine-sglang/tests/`.
3. `benchmarks/sglang/run_qwen4_5090.sh` and the new
   `thor-deterministic` route. Check `test_qwen4_optuna.py`.
4. `benchmarks/sglang/stress_multiuser.py`, especially the optional
   first-chunk cancellation gate and the existing delayed gate, and
   `ax-engine-sglang/tests/test_qa_tools.py`.
5. In `results/thor_nvfp4_hotpath/REPORT.md`, read the sections on
   deterministic inference, projection checks, tree temperature and
   cancellation. Records are in
   `docs/reports/data/2026-12-17-thor-nvfp4/{determinism,draft-graphs,checks}.json`.

## Evidence to evaluate

The actual Qwen4 runtime is SGLang 0.5.24.dev1+gcd1dc28. Its
`sglang/srt/arg_groups/pipeline.py` calls graph configuration at line
219, deterministic inference at 272 and attention compatibility at 274.
The deterministic handler begins with `cfg = resolving_view(server_args)`.
No extra copy of this external runtime is included here. With the MoE,
attention and DeepGEMM overrides omitted, six real launches succeeded
with widths 4, 8, 6, 6, 8, 4 in that order. The new launcher is a
shortcut for that configuration. Its separate smoke run is pending.
The installed plugin also passed live cancellation on both targets.

## Answer format

Give a concise independent verdict for deterministic startup, the
launcher and cancellation. Distinguish a demonstrated issue from a
hypothesis. For any remaining blocker, list the function, trigger,
observable failure and a minimal test or fix. Identify incorrect claims
only in the listed report sections. Do not repeat a previous finding
without checking it against the new evidence. Use at most 400 words.
