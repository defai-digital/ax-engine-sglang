# QA brief: re-review the revised tendem.json pairing diff (2026-12-05)

Read-only. Do not edit files. Repository: ax-engine-sglang. Review `git diff HEAD`.

This is the SECOND review of the issue-#4 pairing-record change. The first round
(docs/reviews/2026-12-05-pairing-qa-*.md) found blockers; all were addressed. Verify each fix and
check for regressions introduced by the fixes themselves.

## What changed since your last review

1. Alias precedence: the tree block derivation now uses `dflash_block_size(args, None)` (covers
   `--speculative-num-draft-tokens` AND `--speculative-dflash-block-size`). Alias 8 + record 16
   gives FC1_DRAFT_BLOCK=8; alias 0 is refused by the env validation ("FC1_DRAFT_BLOCK must be at
   least 2", one existing doctor test updated to this message).
2. Record == flag everywhere: when the record supplies the block, plan() declares
   `speculative_num_draft_tokens` AND shallow-copies args with the value set, so replay eligibility,
   the tree block/FC1_DRAFT_BLOCK and the SM110 attention choice see it exactly as a flag. New test
   asserts record-only and flag-16 launches produce identical args/env on SM100/SM110/SM120, with
   and without AX_GDN_CHAIN_REPLAY=1. `resolve_attention()` now also loads tendem.json; a new
   SM110 early/late-hook integration test asserts Triton is declared early and survives.
3. AX_AUTO_DEFAULTS=0: no args copy happens (it lives in the AUTO_DEFAULTS section), so the record
   changes nothing, including with AX_GDN_CHAIN_REPLAY=1 (tested).
4. Malformed records: non-Mapping records are ignored with an unknown-schema note;
   `pairing_block_size`/`pairing_notes` guard Mapping/str fields, bool and non-integer float blocks
   are rejected, non-list `requires` is ignored (no per-character notes). doctor reports
   `drafter.pairing` only for a record with the expected schema.
5. Unpinned revision: repo match + no --revision now yields a "names no revision (not checked)"
   note instead of silence.
6. The config-mismatch note moved to the declaration site so the native DFLASH route gets it too.
7. README: launch-defaults table mentions the alias and the record; pairing paragraph documents
   flag-equivalence, silent unreadable fallback, and AX_AUTO_DEFAULTS=0.

Tests: 529 pass (20 in test_tendem.py). CPU only.

## Questions

A. Confirm each former blocker is actually fixed in the code (not just the tests).
B. Any NEW inconsistency introduced by the args shallow copy (e.g. mutated args leaking into
   `launched.attention_backend` handling in resolve(), Qwen4 early return, verified/parity paths,
   doctor's resolved_args merge)?
C. Anything left that should block commit? Be specific and concise; do not re-open settled scope
   (tree_nodes/fp4_gemm_backend keys remain future work).
