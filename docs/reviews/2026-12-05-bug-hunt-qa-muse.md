1. False-negative layer coverage in commit audit.

* Where: [qwen4_commit_probe.py:23](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_commit_probe.py:23) only checks count and uniqueness of `layer["layer"]`.
* Trigger: take [test_qwen4_commit_probe.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_qwen4_commit_probe.py:12) `fixture()`, change both rounds’ `draft_kv[0]["layer"]` from `0` to `1`, call `summarize(records, draft_layers=1)`.
* Incorrect: passes, reporting 2 rounds validated. Expected: `ValueError: missing or duplicate GDN/KV observations`, because layer 0 was never observed. Same hole accepts `[1,2]` for `draft_layers=2`.
* Fix: replace set-size check with `sorted(...) != list(range(draft_layers))`, matching [qwen4_state_reference.py:112](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_state_reference.py:112).
* Regression test: fixture with shifted id must raise `missing or duplicate`.
* Confidence: CONFIRMED by code trace.

2. Invalid `sum_abs` accepted as exact in state reference.

* Where: [qwen4_state_reference.py:84-90](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/qwen4_state_reference.py:84) `checked()` enforces `max_abs==0 iff unequal==0` and `max<=sum`, but never `sum==0 iff unequal==0`.
* Trigger: `dict(elements=8, unequal=0, max_abs=0.0, sum_abs=1.0, dtype="torch.float32")` passed as any `temporal`/`conv`/`k`/`v` metric to `summarize_reference`.
* Incorrect: passes, then `mean_abs` becomes non-zero for exact tensors. Expected: `ValueError: invalid tensor metrics`.
* Fix: add `or (m["sum_abs"]==0) != (m["unequal"]==0)` to the guard.
* Regression test: above dict must raise `invalid tensor metrics`; valid exact dict with `sum_abs=0.0` still passes.
* Confidence: CONFIRMED by code trace.

Highest-value untested boundaries (no concrete bug proven): `replay_prefix` with `k_heads=0` raises `ZeroDivisionError` not `ValueError`; `metrics` requires identical dtypes so a future fp32-vs-bf16 KV projection would abort the diagnostic; `replayed_graph` type is unchecked so `bool("false")==True` could fake graph coverage in `summarize`.
