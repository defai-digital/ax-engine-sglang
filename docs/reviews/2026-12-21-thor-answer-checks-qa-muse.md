Decision: needs changes — do not use for pass/fail yet.

- `benchmarks/sglang/compare_thor_answers.py`: `--no-score-loss` only rejects when `answer_key_verified is None`. Trigger: scored vs legacy (verified False) with same `prompt_sha256` but different `expected` lists — incomparable scores still gate exit 1/0. Require verified True.
- `benchmarks/sglang/bench_thor_answers.py`: answer-key digest hashes `str(Decimal)`. Trigger: `expected` 1 vs 1.0 scores equal but digests differ, spurious “different answer key”. Normalize numerics.
- `benchmarks/sglang/README.md` (“Normal EOS…”): instructs to check `prompt_sha256`+IDs before hash compare, but prompts omit expected. Trigger: same questions, changed answers → same digest, false-green. List answer-key as required.
- Same section legacy note: “check original inputs” does not forbid `--no-score-loss` on unverified. Trigger: two pre-digest 84/88 runs hiding 1 loss/1 gain. State scores incomparable unless expected lists proven identical.
- `ax-engine-sglang/tests/test_thor_answers.py`: missing legacy+`--no-score-loss` rejection test and 1-vs-1.0 key test; no test that `fixed_to_refill` lost/gained inverts when one run used `--reverse` (order unrecorded).
