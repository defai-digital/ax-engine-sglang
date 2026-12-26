# Read-only second-round bug hunt

Review the repository at current HEAD `3e5cbaf`. Do not edit files, install packages, launch servers, or create reports. The complete plugin CPU suite passes 955 tests with 16 environment-dependent skips. The previous review round already fixed and verified issues in `auto.py`, `defaults.py`, `config.py`, `ax_chain.py`, `accept_oracle.py`, and `paired_ci.py`; do not repeat those findings unless you have a new concrete reproduction.

Find reachable correctness bugs demonstrated by a small CPU reproduction or precise input/state sequence. Check existing tests and call sites before reporting. Avoid style suggestions, speculative performance ideas, GPU-only claims without evidence, and third-party SGLang issues.

## Assigned scope

- Grok: `ax-engine-sglang/ax_engine_sglang/doctor.py`, `qualification.py`, `ax_state_cap.py`, `ax_lattice.py`, `ax_qsa.py`, `ax_ple.py`, `ax_rng.py`, `ax_nvfp4_*.py`, `ax_minimax_attention_w8a16.py`, and their tests. Focus on validation, state/index boundaries, lifecycle, and accepted configurations whose behavior differs from the reported route.
- Muse: `ax-engine-sglang/ax_engine_sglang/ax_gdn_*.py`, `ax_verify_*.py`, `tree_kernels.py`, `ax_btree_kernels.py`, `fc1_*.py`, `ax_thor_bf16.py`, and their tests. Focus on shape/token boundaries, state ownership, graph cleanup, and mixed-request behavior. Use CPU/mocked boundaries for reproductions.
- Agy: `scripts/*.py`, `benchmarks/sglang/*.py`, `benchmarks/baselines/*.py`, and their tests, emphasizing files and branches not covered by the prior benchmark review. Focus on malformed/empty inputs, stream/protocol handling, statistics, recovery, subprocess lifecycle, and failed runs reported as passing.

## Suggested reading order

1. Your assigned production modules.
2. Tests covering those modules.
3. Call sites needed to establish reachability and expected contracts.

## Answer format

For each confirmed finding, provide:

1. Severity and one-sentence summary.
2. Exact `path:line` references.
3. A concrete input/state sequence and observed versus required behavior.
4. The smallest useful regression test.
5. A minimal fix direction.

End with `No confirmed finding` if you cannot establish one. Do not include a finding merely to fill the report.
