# Read-only QA: DFlash draft-vocabulary history

Review the current uncommitted diff for a correctness fix in incremental draft-vocabulary eligibility. Do not edit files, run formatters, use Git mutations, or change configuration. This is a read-only review.

## Ordered reading list

1. `ax-engine-sglang/ax_engine_sglang/ax_dflash_draft_vocab.py`, especially `history_in_subset`, `History`, and `request_in_subset`.
2. `ax-engine-sglang/tests/test_dflash_draft_vocab.py`, especially incremental-history and truncation/refill cases.
3. The current diff for only those two files.

## Reproduced defect and intended behavior

Before the fix, a request with 64 eligible output tokens passed `request_in_subset`. Deleting its last 20 outputs, appending excluded token `LEADING_ROWS`, then appending 19 eligible tokens made the full rescan return `False`, while the cached check incorrectly returned `True`: the old `RECHECK = 8` cursor did not inspect the excluded token. This can select the packed draft vocabulary even though a recent token lies outside it.

The fix rescans the current 64-token output window and retains only the prompt-side excluded-position cache. It must remain equivalent to `history_in_subset` across append, truncation, same-length refill, net-growth refill, slice replacement, and output-list rebinding. Empty history remains ineligible; sampling and batch gates are unchanged.

## Evidence already obtained

- The new regression test failed before the source fix (`AssertionError: True is not false`) and passes afterward.
- Focused suite: 8 tests passed.
- Full CPU suite: 738 tests passed, 11 skipped.
- 40,000 seeded incremental/full-rescan comparisons passed with arbitrary in-place truncation, refill, and slice replacement.
- Real GPU serving and draft CUDA-graph replay were not run.

## Review focus

Check sliding-window boundary arithmetic, stale cached state after every mutation pattern, prompt/output offset handling, unintended behavior changes, and whether the regression test proves the original bug. Do not request unrelated refactors or micro-optimizations unless they are required for correctness.

## Required answer format

Start with `PASS` if there are no actionable findings, otherwise `FAIL`. Then list findings ordered by severity with file:line, a concrete triggering sequence, expected vs actual behavior, and the smallest fix. Explicitly state `No actionable findings` when passing. Mention any material validation gap separately.
