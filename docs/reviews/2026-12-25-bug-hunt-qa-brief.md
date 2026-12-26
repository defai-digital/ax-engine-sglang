# Read-only bug hunt

Review the repository at its current HEAD. Do not edit files, run servers, install packages, or create reports. The existing CPU suite passes 951 tests with 16 environment-dependent skips, so prioritize concrete untested edge cases over style observations.

Find reachable correctness bugs that can be demonstrated with a small CPU reproduction or a precise input/state sequence. Check existing tests before reporting an issue. Avoid speculative performance ideas, GPU-only claims without evidence, and pre-existing third-party SGLang issues.

## Assigned scope

- Grok: `ax-engine-sglang/ax_engine_sglang/config.py`, `defaults.py`, `auto.py`, `cli.py`, `compat.py`, `policy.py`, `plugin.py`, and their tests. Focus on parsing, validation, lifecycle, environment handling, and mismatches between accepted configuration and behavior.
- Muse: `ax-engine-sglang/ax_engine_sglang/worker_gen.py`, `ax_draft.py`, `ax_chain.py`, `ax_btree.py`, `ax_eagle_sampling.py`, `ax_dflash_*.py`, and their tests. Focus on state ownership, token/index boundaries, sampling correctness, cleanup, and mixed-request behavior.
- Agy: `benchmarks/sglang/*.py`, `benchmarks/baselines/*.py`, and their tests. Focus on result validation, stream/protocol handling, statistics, subprocess lifecycle, and cases where a failed run can be reported as passing.

## Suggested reading order

1. Your assigned production modules.
2. Tests covering those modules.
3. Call sites needed to establish reachability and expected contracts.

## Answer format

For each confirmed finding, provide:

1. Severity and one-sentence summary.
2. Exact `path:line` references.
3. A concrete input/state sequence and the observed versus required behavior.
4. The smallest useful regression test.
5. A minimal fix direction.

End with `No confirmed finding` if you cannot establish one. Do not include a finding merely to fill the report.
