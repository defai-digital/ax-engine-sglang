### Verdict
APPROVE

### Findings
None.

### Missed risks
When an outer [installation()](../../ax-engine-sglang/ax_engine_sglang/compat.py#L45-L58) is active (as in [plugin.register](../../ax-engine-sglang/ax_engine_sglang/plugin.py#L41-L62) or when [fc1_fused.install](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L122-L334) invokes [ax_btree_graph.install](../../ax-engine-sglang/ax_engine_sglang/ax_btree_graph.py#L46-L60)), nested `with installation():` blocks yield the existing `PatchSet` without catching exceptions, preserving single-pass rollback at the outermost scope; when called standalone, each updated tail now creates and rolls back its own `PatchSet` (including the `_installed` / `_value_tile_installed` flag and `_installed_directory` in [ax_draft.install](../../ax-engine-sglang/ax_engine_sglang/ax_draft.py#L117-L216)). Remaining caveats are minor: `AutoConfig.register("ax_draft", AxDraftConfig, exist_ok=True)` in `ax_draft.install` stays outside `installation()` (idempotent on retry, not rolled back), imports performed mid-block inside `ax_gdn_recurrent.install` and `fc1_fused.install` would leave module-import side effects even though `PatchSet` rolls back prior attribute/item patches, `ax_lattice.install` and `ax_nvfp4_verify.install` remain uncovered if called standalone outside `plugin.register`, and [test_install_once.py](../../ax-engine-sglang/tests/test_install_once.py#L102-L117) (7 tests passing) directly exercises failure rollback on `ax_btree_graph.install` while the other eight installers are verified by inspection.
