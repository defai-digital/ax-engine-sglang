# Code review: `tendem.json` pairing record for issue #4 (uncommitted diff)

**Should not be committed yet.** The single-slot tree launch works as intended. On SM100, SM110 and SM120, though, the multi-slot tree launch with a pairing record and no draft-tokens flag still differs from the same launch with `--speculative-num-draft-tokens 16`. A malformed `tendem.json` can also crash the launch.

Everything here comes from reading the code. My sandbox blocked writing a probe script and running the test suite, so I did not reproduce these cases or rerun the 519 tests.

## A. Acceptance points

1. **Draft block from the record: partly met.**
   - What works: with no flag on a single-slot tree launch, `defaults.py:843-849` declares 16 and `defaults.py:985-988` sets `FC1_DRAFT_BLOCK=16`. The launch output names the record as the source, and an explicit `--speculative-num-draft-tokens` wins.
   - **Blocking — the alias flag loses on the tree route.** `defaults.py:846-847` treats `--speculative-dflash-block-size` as explicit, but the tree block step at `defaults.py:983-988` only checks `speculative_num_draft_tokens`. So `--speculative-dflash-block-size 8` plus a record of 16 gives `FC1_DRAFT_BLOCK=16` (and `speculative_num_steps=15`) while SGLang drafts 8. The two now disagree, so "the flag still wins" fails for the alias. Before this diff the alias also wasn't read at line 983, but with block 8 it happened to match the drafter config.
   - **Blocking — the record does not reach the replay check** (see B1).
2. **Target check: met.** A mismatch is only a note, and the revision is compared only when the launch names the target repository.
   - When the launch names the repository without `--revision`, `revision` is None, so no note appears even though the record pins a revision. Optional fix: add a note that the record pins a revision and the launch uses the default branch.
   - doctor reports `drafter.pairing` as the schema string even when the schema is unknown and the file was ignored. That is misleading; report None or a "used" flag instead.
3. **`requires` entries printed before weights load: met in the normal path.** `describe()` prints them at the resolution hook, which runs before weight loading. Two gaps:
   - With `AX_AUTO_DEFAULTS=0`, `resolve()` returns early (`defaults.py:1128-1132`), so nothing is printed. doctor's `plan()` still produces these notes, so doctor and serve disagree.
   - If `plan()` raises `LaunchConfigError` later, the notes collected so far are dropped with the result and never printed.
4. **No record / unknown schema: met.** One crash risk:
   - **Should fix:** `read_json` can return valid JSON that isn't an object (a list or a string). `pairing.get` at `defaults.py:808` then raises `AttributeError`.
   - `"target": "repo/x"` makes `target.get` at `tendem.py:28` raise.
   - `"requires": "abc"` is split into one note per character.
   - `resolve()` doesn't catch any of these, and doctor only catches `LaunchConfigError`, so an optional advisory file can crash the launch or doctor. Fix: treat anything that isn't a `Mapping` as an unknown schema, and check `target` and `requires` with `isinstance`.

## B. Consistency hazards

1. **The record block never reaches the replay check (blocking).** The record value goes only into `result.args`. `_plan_tree_replay` (`defaults.py:537`) calls `_plan_gdn_chain_replay`, which reads the raw `args.speculative_num_draft_tokens` (`defaults.py:294`). That value is None, so the check fails (`defaults.py:304`) and replay is not enabled. Conditions: SM100, SM110 or SM120, `--max-running-requests 8`, the measured multi-user lane, record of 16, no flag. Compared with the same launch using flag 16:
   - The record launch loses `AX_GDN_CHAIN_REPLAY` and the replay verify defaults (`_plan_gdn_verify_sm100/sm120`).
   - It also loses `AX_BTREE`, the SM120 `AX_BTREE_NODES_BY_BATCH`, and the SM110 Triton attention (`tree_rounds_as_measured` is false).
   - Without replay, chain rounds keep per-position state snapshots, which cost 10 GB at eight slots. On an RTX 5090 that could run out of memory.
   - Same cause on native DFLASH: with `AX_GDN_CHAIN_REPLAY=1` and only the record, the launch is refused with "requires --speculative-num-draft-tokens 8".
   - doctor's replay eligibility (`doctor.py:233`) also uses the raw args, so it reports the same wrong conclusion.
   - **Suggested fix:** once the record block is chosen, have the later steps see it as if it were the flag (for example a shallow copy of `args` with the value set), and keep the reason text so it still names the record. **`resolve_attention()` (`defaults.py:1195-1200`) must also read `tendem.json`.** Otherwise the early SM110 hook decides "no Triton", and `resolve()` deletes the Triton choice at `defaults.py:1156-1158`. Today both paths ignore the record and agree; once the record reaches the replay check, they will disagree.
2. **Two declarations of the same field.** The resolution hook declares 16 (handle_moe_kernel_config), then `TreeSpec.handle_server_args` with tree64 declares `tree_nodes` (`plugin.py:30`). This matches the explicit-flag path: native `DFLASH.handle_server_args` sees 16, and `speculative_num_steps = FC1_DRAFT_BLOCK - 1 = 15`. I couldn't find SGLang's `overrides.py` locally to confirm that a later declaration overwrites an earlier one. Native DFLASH probably already declares the block before tree64 today, so the risk is low, but one GPU or launcher smoke run should confirm it.
3. **Routes that behave correctly:**
   - parity and verified: excluded at both places, which is correct.
   - Qwen4: returns early, so the block isn't applied and only the notes appear. Tendem is a 27B drafter, so this doesn't matter.
   - `AX_AUTO_DEFAULTS=0`: the block isn't applied.
   - `FC1_TREE64=0`: the declared value and `FC1_DRAFT_BLOCK` match.
   - `config.server_args_error` uses `draft_block` under tree64, so there is no conflict.
4. **Judgment call, not blocking:** without a flag, a user who sets `FC1_DRAFT_BLOCK=8` to override the record is now refused. This is consistent with the existing rule that it must match `dflash_config.block_size`, but it means an explicit env setting loses to a lower-priority default. Either document it or treat the env value as explicit, like the flag.

## C. `read_json` failure modes

- **Local directory:** one extra `is_file()` call, negligible.
- **HF repository:** one extra `hf_hub_download` per launch (and per doctor run). A missing file means one extra request and a 404, then None, so no launch breaks.
- **`HF_HUB_OFFLINE=1`:** returns None quickly.
- **Unreachable network without the offline flag:** may wait up to the etag timeout of about 10 s. `config.json` already pays the same cost in that situation, so this only adds one more wait.
- **Silent fallback:** a hub error and a missing file both return None. A temporary failure silently falls back to block 8, and doctor and serve could disagree. Not blocking, but worth a sentence in the README.
- **Resolution runs once:** `resolve()` is guarded by `_ax_defaults_resolved`, so the record is read once per process and the hooks can't see different values.

## D. Test gaps

Must add before commit:
1. A multi-slot tree launch (`max_running_requests=8`, `AX_SSM_POSITIONS`, `AX_CHAIN_WIDTH=8`) on SM120, SM110 and SM100. It should check that the record-only launch and the flag-16 launch give the same `AX_GDN_CHAIN_REPLAY`, `AX_BTREE`, node table and attention choice. With the current code this test fails.
2. `--speculative-dflash-block-size 8` plus a record of 16: `FC1_DRAFT_BLOCK` must be 8.
3. A record that isn't a dict or has a malformed `target`/`requires`: the launch must not crash.

Nice to have:
- The native DFLASH route declaring 16.
- Qwen4 and `AX_AUTO_DEFAULTS=0` leaving the block unchanged.
- A `resolve()` integration test confirming `tendem.json` is loaded and the declared value arrives.
- After the fix: `resolve_attention` agrees with `resolve()` on SM110.
- doctor's output for an unknown schema.

Smaller issues:
- `serve.speculative_num_draft_tokens: true` becomes 1, and `16.7` becomes 16. Excluding `bool` would be enough.
- `test_parity_and_verified_keep_their_measured_block`: the verified half passes flag 8, so it doesn't show that the record is ignored under verified.

**Summary:** blocking issues are B1 (the record doesn't reach the replay check, and `resolve_attention` must be fixed with it) and A1's alias flag. Should fix in this change: the A4 crash on malformed records. Everything else can wait for a follow-up or a docs note.
