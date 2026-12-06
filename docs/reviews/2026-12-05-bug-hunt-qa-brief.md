# QA request: concrete correctness bugs (2026-12-05)

You are reviewing code read-only in the repository at /Volumes/Ext16TR0/code/ax-engine-sglang. Do not edit files, run servers, or change git state.
Goal: find concrete correctness bugs, especially boundary cases not covered by the passing CPU suite. Do not report style, performance-only opportunities, or speculative concerns without a failing scenario.

## Context

The baseline command `.venv/bin/python -m unittest discover -s ax-engine-sglang/tests` passes 582 tests with 8 skips. The newest commits add fixed-input Qwen4 state-reference and linear-verifier audit tools. The plugin targets SGLang 0.5.23 and CUDA inference, but this review must distinguish code-proven bugs from GPU-only hypotheses.

Read first, in this order:
1. `benchmarks/sglang/qwen4_state_reference.py` and `ax-engine-sglang/tests/test_qwen4_state_reference.py`.
2. `benchmarks/sglang/qwen4_commit_probe.py`, `benchmarks/sglang/audit_linear_verify.py`, and their tests.
3. The changed-file summaries from the newest commits if available through your read-only tools.
4. Only as needed to validate a finding: related plugin source under `ax-engine-sglang/ax_engine_sglang/` and benchmark utilities.

## Answer format

Numbered findings ordered by severity. Each finding must include:
- exact `path:line` references;
- a concrete input/state sequence that triggers it;
- the incorrect result and expected behavior;
- a minimal fix and regression test;
- confidence: CONFIRMED by code execution, CONFIRMED by code trace, or SUSPECTED.

If you find no concrete bug, say so plainly and list the highest-value untested boundary cases instead. Maximum 700 words.
