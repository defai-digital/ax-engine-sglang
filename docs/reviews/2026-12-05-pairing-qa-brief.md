# QA brief: tendem.json pairing-record support for GitHub issue #4 (2026-12-05)

Read-only review. Do not edit files. Repository: ax-engine-sglang.

The uncommitted diff (`git diff HEAD`) implements GitHub issue #4 of defai-digital/ax-engine-sglang:
let `serve` and `doctor` read an optional `tendem.json` (schema `tendem-pairing-v1`) from the
drafter's repository so a Tendem DFlash2 drafter trained on 16-token blocks launches correctly from
its name alone. Its `config.json` deliberately keeps `dflash_config.block_size: 8` to stay a drop-in
for the public drafter.

## Issue requirements (acceptance)

1. When `--speculative-num-draft-tokens` is absent and the drafter has a pairing record, take the
   block from `serve.speculative_num_draft_tokens` ahead of `dflash_config.block_size`, with a launch
   note. The flag still wins.
2. Target check in doctor (and a note in serve): compare with `target.repo`, and `target.revision`
   when the target is given by name. A mismatch is a note, not an error.
3. Non-empty `requires`: print the entries before weights are read.
4. No record: unchanged behavior. Unknown schema: ignore the file and note it.

## Implementation

- `tendem.py`: `PAIRING_SCHEMA`, `PAIRING_REASON`, `pairing_block_size()`, `pairing_notes()`.
- `defaults.py::plan()` gains a `pairing` keyword: validates the schema, emits target/requires notes,
  declares `speculative_num_draft_tokens` from the record (tree and native DFLASH routes, no explicit
  flags, not verified, not parity), and the tree block derivation reads the record before
  `dflash_config.block_size` so `FC1_DRAFT_BLOCK` follows it. A contradicting explicit
  `FC1_DRAFT_BLOCK` raises the existing mismatch error.
- `resolve()` and `doctor.diagnose()` load `tendem.json` via the same `read_json` used for
  `config.json` (absent/unreadable -> None -> old behavior). doctor reports `drafter.pairing`.
- Tests: ax-engine-sglang/tests/test_tendem.py PairingRecordTest (8 tests); full suite 519 pass.
- Docs: ax-engine-sglang/README.md pairing paragraph.

## Questions

A. Does the diff satisfy each acceptance point, including the note semantics and flag precedence?
B. Consistency hazards: `speculative_num_draft_tokens` is declared via `declare_resolution` while
   `FC1_DRAFT_BLOCK` is env — any route (tree64, chain, replay, native DFLASH, Qwen4, verified,
   parity, AX_AUTO_DEFAULTS=0) where they can now disagree or where the record changes a launch it
   should not touch? Check `plugin.py::TreeSpec.handle_server_args`,
   `config.py::server_args_error`/`startup_config`, and the parity/verified guards.
C. `read_json` on `tendem.json` for local dirs and HF repos: any failure mode that now breaks or
   slows a launch without a record (extra hub request per launch, offline mode)?
D. Test gaps that matter for commit. Anything that should block?
Do not propose new features beyond the issue's scope (tree_nodes/fp4_gemm_backend keys are future
work by design).
