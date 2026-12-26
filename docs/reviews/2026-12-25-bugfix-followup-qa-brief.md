# Read-only follow-up verification

Review the current worktree after the first final-QA round. Do not edit files, install packages, launch servers, run tests or background tasks, or create reports. The already completed local test results are listed below. Report only concrete unresolved or newly introduced correctness bugs with `path:line` and a reproduction. Start with `PASS` if none is confirmed; otherwise `FAIL`.

## Resolution of the first-round disagreement

Grok demonstrated that the proposed oracle tightening was invalid for real EOS/token-budget-clipped outputs. The repository fixture `results/pod_workspace/results/track_l_s0o/fi16` has 144 saved responses, and the stricter matcher rejected 130. For example, `code[0]` has 173 saved tokens and a legal 174-token dump ending in token 198. The original prefix behavior is therefore restored. A comment now states both clipping directions explicitly, and `test_oracle_accepts_output_clipping_but_rejects_a_divergent_dump` verifies that a clipped dump matches while a divergent dump fails. The real fixture again matches 144/144 responses. Treat this as preservation of existing behavior, not a production bug fix.

Grok also found that `--port 1 --ax-auto tendem model` still left the model behind the flags. The parser now performs common post-processing for both `--ax-auto tendem` and `--ax-auto=tendem`: a following model moves to argv's front when no target was supplied, and a redundant identical target is removed. The tests cover default, separated-family, and equals-family forms, with prior flags and with `--model-path`. `MODEL --ax-auto eagle` must remain rejected.

## Other changes to recheck

- `paired_ci.py`: disjoint lanes fail instead of writing an empty successful report, including with `--allow-subset --allow-unequal-repeats`.
- `defaults.py`: stable HC is validated with `AX_AUTO_DEFAULTS=0`.
- `config.py` and `defaults.py`: MTP3 plus stable HC is rejected because the native MTP3 worker skips that patch.
- `ax_chain.py`: required tree capture with no batch-1 graph gives a clear error; unused main capture with trees off skips `max([])` while still calling the original capture.

## Ordered reading list

1. `ax-engine-sglang/ax_engine_sglang/auto.py` and `ax-engine-sglang/tests/test_auto.py`.
2. `benchmarks/sglang/accept_oracle.py` and the oracle tests in `ax-engine-sglang/tests/test_benchmark_tools.py`.
3. The other production changes and their tests listed above.
4. Existing invalid-family, graph-capture, stable-HC, and MTP3 compatibility tests.

## Current verification

- Full CPU suite: 955 tests, OK, 16 environment-dependent skips.
- `benchmarks/sglang/test_paired_ci.py`: passed.
- Contract schema validation, compileall, and `git diff --check`: passed.
- Real round-dump fixture matching: 144/144 saved responses.
- No NVIDIA runtime is available; graph capture is tested at the existing mocked runner boundary.

Give concise evidence for any finding and the smallest useful regression test. Do not request stylistic changes or speculate about unobserved GPU behavior.

## Outcome

Grok, Muse, and Agy all returned `PASS` on the current worktree. They agreed that the five production fixes are sound and that the oracle preserves legal clipping while rejecting divergent dumps. The first-round disagreement over longer oracle dumps was resolved by Grok's real-fixture evidence and the 144/144 regression check; the stricter matching change was withdrawn. Agy's optional sandbox test run hung and was stopped, then Agy completed this static review without rerunning tests. The locally run 955-test suite remained green.
