我先對照 2026-12-06 的 install-once review 與這次 follow-up 的程式與測試，確認 rollback 契約有沒有被改動。

先前的 review 結論我已對上。接著讀各家 minor findings，並核對 follow-up 實際改了哪些程式。

### Verdict
APPROVE

### Findings
None.

### Missed risks
Installers that still patch and then call `mark_installed` with no `installation()` of their own (`ax_btree_graph`, `ax_draft`, `fc1_fused`, `fc1_conv`, `fc1_plan`, `ax_gdn_recurrent`, `ax_verify_attention`, `ax_dflash_activity`, `ax_dflash_draft_vocab`) still keep earlier upstream wraps when the body raises outside `plugin.register`, and a retry wraps those targets again. The new no-scope test covers a probe, and the btree test covers only a successful double call. `ax_draft` treats a second directory as different by exact `!=`, and its test stubs `_installed` and `_installed_directory` instead of rolling an active `installation()` back, so a directory written outside the patch set would still pass. A module loaded both as a top-level name and as `ax_engine_sglang.*` still has two flags. `ax_lattice.install` and `ax_nvfp4_verify.install(rows)` stay on their previous paths.
