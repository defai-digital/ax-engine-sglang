PASS

Verified [paired_speed.py](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/paired_speed.py:58-64) and [test_benchmark_tools.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_benchmark_tools.py:432-450) read-only.

Rejected cases both raise `SystemExit`:

- No filter: `selected(a)={(code,1),(math,1)}` vs `selected(b)={(code,1)}`, so `keys != selected(b)` rejects partial coverage.
- `--sets chat`: both selections empty, so `not keys` rejects empty selection.

Accepted case still succeeds: `--sets code` gives `{(code,1)}` on both sides, nonempty and equal, then takes the `no per-request records` path since fixtures lack `requests`.

Surrounding `points()` duplicate/diagnostic checks, `prompt_sha256` equality, `output_tok_s` aggregate, and request/timing length checks show no new reachable correctness bug.
