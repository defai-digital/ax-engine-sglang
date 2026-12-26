# Read-only fresh correctness bug hunt

Review the current committed HEAD (`d266f7b`) for new, concrete correctness bugs. Do not edit files, install packages, launch servers, or create reports. This is a fresh hunt after the fixes recorded in the 2026-12-25 reviews; do not repeat those resolved findings. Prefer one reproducible high-confidence defect over a list of speculative concerns.

## Ordered reading list

1. `AGENTS.md` and `ax-engine-sglang/pyproject.toml` for scope and supported Python versions.
2. Pure-Python state and control flow: `ax-engine-sglang/ax_engine_sglang/runtime.py`, `ax_adaptive_live.py`, `ax_chain.py`, `ax_btree.py`, `ax_dflash_plan.py`, and `ax_state_cap.py`.
3. Launch and validation boundaries: `auto.py`, `cli.py`, `config.py`, `defaults.py`, `doctor.py`, `qualification.py`, and `worker_gen.py`.
4. Result processing: `benchmarks/sglang/paired_ci.py`, `paired_speed.py`, `accept_oracle.py`, and `benchmarks/baselines/common.py`.
5. The directly corresponding tests under `ax-engine-sglang/tests/`, especially `test_runtime_tools.py`, `test_adaptive_live.py`, `test_dflash_plan.py`, `test_worker_gen.py`, `test_benchmark_tools.py`, and `test_quality_profile.py`.

Inspect immediate callers and callee contracts. Focus on boundary shapes, empty inputs, state isolation, stale state after exceptions, counter deltas, filtering, and accepted-versus-rejected inputs. GPU-only speculation without a code-level reproducible failure is out of scope. Style, documentation, performance suggestions, and missing optional hardening are not findings.

You may run read-only Python reproductions if your tools permit them, using `.venv/bin/python` from the repository root. Do not rely on the system `python3`: it lacks NumPy and setuptools. The project virtualenv has Python 3.12, NumPy, and setuptools.

## Answer format

Start with `BUG` if you confirm at least one new correctness defect, otherwise `PASS`. For each bug provide:

- exact `path:line` locations;
- the smallest concrete reproduction and relevant input values;
- observed behavior versus required behavior;
- a minimal fix direction and a focused regression-test direction.

Explicitly list any reproductions you ran and their outputs. If you cannot confirm a suspected bug, omit it.
