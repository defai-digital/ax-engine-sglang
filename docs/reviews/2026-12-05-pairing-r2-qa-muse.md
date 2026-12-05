Verified in code (read-only; tests not re-run).

## A. Former blockers — fixed in code

- **Alias precedence**: [defaults.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py) tree derivation now uses `dflash_block_size(args, None)` (both flags), and the declare gate uses the same helper. Alias 8 + record 16 yields block 8; alias 0 yields block 0, which `FC1_DRAFT_BLOCK` min-2 validation in [config.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/config.py) refuses.
- **Record reaches replay/tree/attention**: `plan()` declares `speculative_num_draft_tokens` and shallow-copies `args` with the value before `_plan_tree_replay`, `_plan_gdn_chain_replay`, the tree block, and the SM110 attention path. `resolve_attention()` now loads `tendem.json`, so the early hook plans with the record.
- **AX_AUTO_DEFAULTS=0**: the declare + copy live inside the `!= "0"` guard; with `=0` (+replay) the replay gate sees raw `None` and refuses, as tested.
- **Malformed records**: `plan()` treats non-`Mapping`/wrong-schema as unknown with a note; `pairing_block_size`/`pairing_notes` in [tendem.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/tendem.py) guard `Mapping`, reject `bool`/fractional blocks, and ignore non-list `requires`. Doctor reports `drafter.pairing` only on schema match.
- **Unpinned revision**: repo match + no `--revision` emits the "names no revision (not checked)" note.
- **Native DFLASH note**: config-mismatch note moved to the declaration site, before the tree/native split.
- **README**: table and pairing paragraph updated as claimed.

## B. New inconsistency from the shallow copy — none in the listed paths

The copy is correctly scoped: it happens after the Qwen4 early return, inside the AUTO_DEFAULTS guard, and is excluded under verified/parity (verified still reads raw args and refuses without a flag). It is a local `copy.copy` that sets only the int field, so nothing leaks back into `server_args`/`launched`; the `launched.attention_backend=None` handling is preserved through the second copy. Doctor's `resolved_args` merge picks up the declared 16, matching the flag path.

Two gaps, both under-coverage rather than leaks:

- **Doctor replay eligibility still raw** (leftover, see C): [doctor.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py) calls `_plan_gdn_chain_replay` with raw `args`, so pairing-only + replay reports `eligible: False` while the same report's derived env/args show replay enabled. Flag 16 reports eligible.
- **Explicit alias + replay** (pre-existing, not a regression): the replay gate and verified check read only `speculative_num_draft_tokens`, so `--speculative-dflash-block-size 8` alone is still refused there. Pairing (which sets `num_draft`) is the consistent one.

## C. Blocking verdict

One fix before commit: thread the pairing-derived width into doctor's `gdn_chain_replay` probe (e.g. check the declared `speculative_num_draft_tokens` from `settings.args`). It is the unaddressed half of first-round blocker B1 and leaves a within-report contradiction on auto-replay launches. Cheap, no serve behavior change.

Non-blocking nits: native-route pairing note mentions `FC1_DRAFT_BLOCK` (tree-only); [README](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/README.md) "no draft block" sentence omits alias/record; doctor's `isinstance(pairing, dict)` vs `Mapping` (harmless, `read_json` returns dict).
