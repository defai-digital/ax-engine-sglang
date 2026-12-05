Review done. Read-only; I inspected the implementation, tests, and docs but ran nothing (shell is disabled), so the “519 pass” claim is unverified.

## A. Acceptance points

1. **Block from record, flag wins, launch note — yes, with one alias hole.** [defaults.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py) declares `speculative_num_draft_tokens` from the record only when both draft-tokens flags are absent, parity/verified are off, and the algorithm is tree or DFLASH; the tree block derivation then reads the record before `dflash_config.block_size`, so `FC1_DRAFT_BLOCK` follows it, and a contradicting explicit `FC1_DRAFT_BLOCK` raises the existing mismatch error. The launch note appears when the record differs from `block_size 8`, as in the motivating case. Hole: the tree derivation reads only `speculative_num_draft_tokens`, not its alias `speculative_dflash_block_size`, so an explicit `--speculative-dflash-block-size` alone blocks the declare but not the `FC1_DRAFT_BLOCK` fallback to the record — a silent divergence (pre-existing shape, now three-way).
2. **Target check as note — yes.** [tendem.py:pairing_notes](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/tendem.py) compares `target.repo` always and `target.revision` only when the launch names that same repo; mismatches only append notes, and both serve (via `describe`) and doctor surface them.
3. **`requires` printed before weights — yes.** Notes are emitted during `plan()` and printed by `resolve()` in the resolution hooks, before schedulers load weights.
4. **No record / unknown schema — mostly yes.** Absent or unreadable file yields `None` and old behavior; unknown schema is ignored with a note. Gap: a `tendem.json` containing valid JSON that is not an object (list, string) crashes `plan()` at `pairing.get("schema")` with `AttributeError`, since only the doctor report guards with `isinstance`. That needs an `isinstance` guard.

## B. Route consistency

`speculative_num_draft_tokens` (declared arg) vs `FC1_DRAFT_BLOCK` (env) by route:

| Route | Arg source | Env source | Verdict |
|---|---|---|---|
| Tree (incl. chain `AX_TREE=0`) | Record, or flag | Same block | Agree |
| tree64 | Overwritten with `tree_nodes` by design (`steps = block-1`) | Record/flag | Agree by design |
| Native DFLASH | Record, or flag | Not set (tree-only) | No pair to disagree |
| Replay (`AX_GDN_CHAIN_REPLAY=1`) | Record declared, then gate errors | n/a | Disagree: gate reads raw args only, so pairing 16 without an explicit flag is refused with “requires --speculative-num-draft-tokens 8 (or 16)” |
| Qwen4 DFLASH | Ignored (early return before declare) | Not set | Untouched, but target/requires notes still print |
| Parity / verified | Skipped both places | Drafter config / explicit | Agree on measured values |
| `AX_AUTO_DEFAULTS=0` | Nothing (`resolve` returns early) | Nothing | Agree; only doctor still shows pairing notes via direct `plan()` call |

The replay interaction is the one decision to settle: either replay genuinely still requires the explicit flag (then say so in the error/docs), or the width gate should consider the pairing block. Auto-replay/btree gating has the same blind spot, so implicit-16 does not fully replicate explicit-16 there.

## C. `read_json` failure modes

No launch-breaking mode found. Local dirs cost two `stat` calls; HF repos cost one extra hub request per launch (resolve loads once thanks to the `_ax_defaults_resolved` marker; neither `resolve_attention` nor `graph_hook` fetches the record). Missing file (404), offline mode, and auth failures all land in the existing broad `except` and yield `None`, i.e. old behavior. The only cost without a record is one small round-trip per serve/doctor invocation when online.

## D. Gaps and blocking verdict

Should block commit:

- Non-dict `tendem.json` crash (`plan` line 808; also harden `pairing_block_size`/`pairing_notes`, whose `except` omits `AttributeError`). Cheap fix plus a test with a list/string record.
- Replay-gate decision above (code or documented intent plus a test).

Non-blocking but worth a test or note: `requires` given as a string would emit per-character notes; explicit `--speculative-dflash-block-size` vs record on the tree route; Qwen4 ignoring the record block; local-directory targets always getting the repo-mismatch note; doctor with unknown schema or no record. Existing [test_tendem.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_tendem.py) covers the happy paths, flag precedence, parity/verified, invalid `serve` values, and doctor happy-path well. The [README paragraph](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/README.md) matches the implementation.
