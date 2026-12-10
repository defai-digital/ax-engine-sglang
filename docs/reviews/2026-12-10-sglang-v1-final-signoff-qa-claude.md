### Verdict
APPROVE

### Findings
None.

### Missed risks
I read only this file, so four things are unchecked: whether `raw_gdn_ring_bytes` matches the upstream fold's real per-layer ring layout (k, v and fp32 a/b, but no q or conv-window channels), whether `max_speculative_num_draft_tokens()` can return `None` for a GDN model when replay is on but speculation is off (`fold_record_len(None)` would then crash the budget), whether all three width lists in `fold_record_len` are non-empty lists that can be concatenated, and whether `get_speculative_mamba2_params_all_layers()` returns the raw ring in the layout `commit_gdn_replayssm_fold_after_verify` expects.
