# Review of the 1.0.1 release changes

Read only. Do not edit files, run servers, contact any host, or read outside
this repo. No progress notes. The changes are the three newest commits on
`release-1.0.1` (61d5da6, 9fdcff9, dd9e0f3). If you cannot run git, read the
files below; the new ones are complete, the others are small edits.

Read in order:

1. `ax-engine-sglang/ax_engine_sglang/auto.py` (new), then
   `ax-engine-sglang/ax_engine_sglang/cli.py` and `parse` / `SERVER_FLAGS` in
   `ax-engine-sglang/ax_engine_sglang/doctor.py`. `--ax-auto [dflash2|tendem]`
   fills in the drafter, speculative flags, slots and chain variables for
   Qwen3.8-27B. Launches without it must behave as before.
2. `_build_backend` in `ax-engine-sglang/ax_engine_sglang/ax_chain.py` and
   `ax-engine-sglang/ax_engine_sglang/ax_eagle_sampling.py`. SGLang 1.0.0 removed
   `_build_backend_from_str`; the replacement is `_build_resolved_backend(*,
   model_runner, resolved, init_new_workspace)`. SGLang 1.0.0 also applies
   top-p on the original distribution and then top-k in `eagle_sample`.
3. `scripts/check_sglang_anchors.py` (new) and
   `ax-engine-sglang/tests/test_sglang_anchors.py`, `test_auto.py`,
   `test_eagle_sampling.py`.
4. `scripts/install.sh`, `benchmarks/sglang/gpu_wheel_smoke.sh`,
   `benchmarks/sglang/gpu_wheel_smoke.py`, `.github/workflows/ci.yml`,
   `.github/workflows/pypi.yml`.
5. `README.md` (quick start), `ax-engine-sglang/README.md` ("Automatic
   launch"), `docs/README.md` (install and upgrade).

Look for: user flags or environment variables that `--ax-auto` overrides,
drops or misparses; a launch it accepts but should refuse; checks that pass
when they should fail; shell errors under `set -euo pipefail`, including leaked
server processes; documentation that disagrees with the code.

Answer in at most 350 words: a verdict (release, or fix first), then findings
by severity. For each give `path:line`, a concrete input, and the wrong result.
Mark anything you inferred but did not confirm in the code. Report only
problems in these changes, no style notes or feature proposals. State what you
could not check.
