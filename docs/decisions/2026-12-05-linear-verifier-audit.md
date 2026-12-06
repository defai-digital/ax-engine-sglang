# Fixed-input verification baseline

Keep SGLang's worker and scheduler in place. Start with an offline audit of
greedy linear rounds using fixed candidates and target-selected token IDs.
The same audit can accept a trace from another drafter once its adapter can
present this linear verification boundary. It does not define a new serving
ABI or change the shared host oracle's version.

## Observe two boundaries separately

The existing [commit corpus](../../contracts/speculation-v1.json) checks
first mismatch, target bonus, EOS and the output budget. Its retained draft
count is a host-level result. It is not the size of SGLang's worker commit.

| Boundary | Facts to record |
|---|---|
| Target verify input | Opaque request ID, already emitted anchor, pre-verify cache length, draft tokens after the anchor, one target prediction per input row |
| Worker commit, before scheduler truncation | Valid output tokens only, commit length, new sequence length, last GDN step, logical draft KV positions and the input IDs that produced those rows |
| Scheduler output | Remaining output budget at entry, effective EOS IDs (empty if ignored), visible token IDs and whether generation stopped at this boundary |

The worker can commit the anchor and the accepted draft rows, but not
materialize the new bonus token until the next round. A terminal round
can expose fewer output IDs than the worker produced. The audit checks the
worker's pre-cleanup fields and does not infer which allocations survive
request completion. After a nonterminal round it checks the next anchor,
logical sequence length and remaining output budget by request ID, even
when requests switch batch rows.
[SGLang v0.5.23 worker](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/speculative/dflash_worker_v2.py) ·
[Scheduler request finish rules](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/schedule_batch.py)

## Run the CPU check

```bash
python benchmarks/sglang/audit_linear_verify.py benchmarks/sglang/fixtures/linear_verify_greedy_v1.json
python -m unittest discover -s ax-engine-sglang/tests -p test_linear_verify_audit.py
```

The fixture is synthetic. It covers a match followed by a mismatch, full
acceptance with EOS inside the accepted prefix, a target bonus that is
EOS, a length cut, and a second round after batch rows change. An audit
may end partway through a request and reports open requests explicitly.
Each batch must have a uniform verify width. This format excludes ragged
verification, sampled requests, text stop rules, cancellations, zero-budget
scheduling, prefill, and tree verification. The diagnostic
cannot validate real KV tensor contents, state payloads or performance.
The four fixture rounds were also checked against the token-packing and
commit-length function from the pinned upstream worker on CPU. The GDN
unit test exercises the AX adapter with a mock fold and checks row-to-slot
mapping after reordering, not the CUDA fold itself.

## Next validation gate

On the pinned Qwen4 runtime, capture the worker and scheduler fields at
their actual call sites in a separate, non-overlap diagnostic launch.
Only include rounds that reached the scheduler's output boundary. An
overlap launch may enqueue work that never becomes visible and needs a
separate cancellation-aware receipt. Reject a trace
that substitutes oracle-derived values for observations. Use the same
fixed target inputs on both sides, then check selected GDN state and KV
contents against a reference and compare the next target forward. The
first Native Tendem adapter can use the same audit after it exposes
equivalent rows. Only measure speed in a separate uninstrumented run.

A future deployment manifest should keep required capabilities, suggested
settings and benchmark qualification separate. No new manifest is needed
to exercise the fixed-input correctness gate.

## Native snapshot and draft-KV probe

The [RTX 5090 commit audit](../../results/qwen4_rtx5090_commit/REPORT.md)
documents the first live diagnostic and its bounds. It checks routing and
readback from native GDN snapshot scatter and draft KV writes. The oracle
still consumes the target IDs from the same forward. This can isolate a
commit error without treating a difference between two nondeterministic
forwards as a rollback bug. An independent next-forward reference is a
separate gate, as is comparing native GDN against AX ReplaySSM.

The [independent prefix-state follow-up](../../results/qwen4_rtx5090_state_reference/REPORT.md)
recomputes the accepted GDN prefix and draft K/V, then pairs a fixed next
target forward with native repeat controls. Interpret a difference from
state substitution only after the unchanged-state controls are repeatable.

## Receipt hardening follow-up

The read-only bug-hunt panel found disjoint validation gaps. Claude identified
the untranslated GDN slots in the paired next-forward diagnostic and the offline
reader's trust in cached `expected_*` fields. Muse identified shifted draft-layer
IDs, contradictory exact-tensor error sums, and truthy string-valued evidence.
A follow-up Claude review identified self-consistent rows with a shortened
verify width. Agy's initial review found no concrete correctness bug.

The follow-up shares one translated-slot helper between commit and paired
forward checks. The offline reader now derives commits from frozen draft and
prediction rows, requires those rows to match the requested width, requires
exact draft-layer coverage, and checks evidence boolean types. State-reference
metrics must have zero `max_abs` and `sum_abs` exactly when their tensors are
equal. The initial findings and final review answers are preserved under
`docs/reviews/2026-12-05-bug-hunt-qa-*` and
`docs/reviews/2026-12-05-bugfix-final-qa-*`.

The CPU suite passes 588 tests with 8 skips, and the three audit CLIs run
standalone. The preserved RTX 5090 `run-full`, `run-ref4`, `run-ref5`, and
`run-ref-cutlass` receipts pass the hardened readers. The changed paired-forward
hook was checked with a non-identity mock slot mapping; it was not rerun on a
GPU in this follow-up. Agy, muse, claude, MiniMax-M4, glm-5.4, and qwen4-max
returned APPROVE in the final panel. Their remaining notes concern test
coverage, direct-library reporting, or GPU-only hypotheses, not a confirmed
serving regression.
