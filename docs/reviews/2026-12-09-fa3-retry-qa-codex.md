### Verdict

APPROVE

### Findings

- **Minor** — [test_maintenance.py](sandbox:/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_maintenance.py). The test executes a genuinely rebuilt function and catches the original `NameError`, but both expansion sites use two rows and only the final descales are checked. In memory, the test still passed when I removed either insertion independently. Use different row counts and assert the descales at each expansion site.
- **Minor** — [test_maintenance.py](sandbox:/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_maintenance.py). The test does not verify that rolling back the cache-hit retry removes the helper. The outer `patch.dict` would hide a leaked helper during cleanup. Repeat the absence assertion immediately after the second rollback, inside `patch.dict`.

### Missed risks

The root cause is correct. Caching only the rebuilt function preserves its identity, and calling `patch_item` on every lookup restores the helper on retry without changing normal backend construction or rollback semantics. I found no blocker or major regression. All 29 maintenance tests passed in a read-only run. I did not rerun the full CPU suite or validate on a GPU.
