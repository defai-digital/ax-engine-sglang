# QA brief: v1 deployment and JIT tool lookup

Read-only review; do not modify files. Focus on a confirmed deployment failure and the smallest robust fix, not general architecture advice.

## Incident

On clean H200 and RTX PRO 6000 virtualenvs, SGLang 1.0.0 and AX 1.0.0 passed unit/CUDA checks, but stock AR startup failed during prefill JIT with `FileNotFoundError: [Errno 2] No such file or directory: 'ninja'`. The `ninja` Python distribution is installed (`import ninja` reports 1.13.2), but the benchmark invoked `/tmp/.../venv/bin/python` without activating the venv, so its `bin` directory was absent from `PATH`. The same failure occurred on both GPUs. It was not OOM.

Current uncommitted changes:
- `benchmarks/sglang/bench_27b_nvfp4.py` adds backend/KV options and prepends `Path(sys.executable).parent` to the child `PATH`.
- `benchmarks/sglang/README.md` documents the options.
- `ax-engine-sglang/tests/test_bench_27b_nvfp4.py` adds backend-option coverage.
- Full local suite: 631 tests OK, 9 skipped.
- The main README recommends `source .venv/bin/activate`; `ax_engine_sglang.cli.serve()` currently imports `run_server` in-process and does not adjust `PATH`.

## Required reading

1. Current `git diff`.
2. `benchmarks/sglang/bench_27b_nvfp4.py`, especially `run_lane` and `launch_config`.
3. `ax-engine-sglang/ax_engine_sglang/cli.py`.
4. `ax-engine-sglang/README.md` and root `README.md` installation instructions.
5. Existing distribution/CLI tests.

## Questions

1. Is prepending the interpreter's bin directory to child `PATH` the right general fix for JIT tools, and should the formal `ax-engine-sglang serve` path do the same for users who invoke it without activation?
2. Should installation also validate Ninja/compiler/CUDA linker prerequisites up front, or is that too environment-specific? Identify any concrete missing prerequisite check that would prevent a misleading late failure.
3. Are there deployment paths still unfixed: `python -m sglang.launch_server`, direct benchmark invocation, or `ax-engine-sglang serve`?
4. Which small tests would prove the fix without requiring a GPU?

Give a verdict and minimal changes only. Do not demand broad packaging rewrites or new documentation files.

## Answer format

### Verdict
APPROVE or CHANGES

### Findings
Severity, exact file, observable failure, smallest fix. If none, "None."

### Missed risks
One short paragraph separating confirmed issues from unverified environment-specific concerns.
