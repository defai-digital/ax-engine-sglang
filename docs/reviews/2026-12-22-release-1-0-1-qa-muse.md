Verdict: fix first.

High
- `ax-engine-sglang/ax_engine_sglang/auto.py:54`: `serve M --ax-auto eagle` is accepted as `dflash2` with stray `eagle` passed on, but it should refuse `takes dflash2 or tendem, not 'eagle'`. `test_auto.py` only covers `--ax-auto=eagle`.
- `ax-engine-sglang/ax_engine_sglang/ax_eagle_sampling.py:11`: `_STOCK_FILTER` is top-k then top-p, while 1.0.0 does top-p on the original then top-k, so `_patched_source` raises `filter changed` on the pinned runtime and breaks `AX_EAGLE_JOINT_SAMPLING=1`. The unit test uses the old order and passes. [SGLang source not read; 1.0.0 order per brief.]

Medium
- `ax-engine-sglang/ax_engine_sglang/auto.py:87,97`: `--ax-auto --speculative-algorithm ""` or `--speculative-draft-model-path ""` isn't refused/kept; auto appends its own flag and wins. Docs say an explicit algorithm is refused.
- `ax-engine-sglang/ax_engine_sglang/auto.py:101`: `--ax-auto --max-running-requests 0` adds `--cuda-graph-max-bs-decode 0` with no refusal; it should refuse.
- `ax-engine-sglang/README.md:53` vs `auto.py:29`: `AX_DRAFT_MODEL=/x serve M --ax-auto` yields `env={}` in code, but docs say only chain/tree vars suppress the chain env.

Low
- `scripts/check_sglang_anchors.py:219`: only `Load` attributes are checked, so the `Store` at `ax_chain.py:619` passes unchecked; a renamed SGLang backend attr would still pass. [Inferred.]
- `benchmarks/sglang/gpu_wheel_smoke.py:117`: `--auto` checks generations and log only, unlike the explicit path's `graph is True`, so an eager fallback with a clean log passes. [Inferred; not run.]

Could not check: SGLang 1.0.0 source, signatures, and flag names; the three-commit git diff (no shell); running tests, scripts, or servers; GPU runners and bash versions.
