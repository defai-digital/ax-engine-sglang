我先對照 `installation()` 的契約，再逐一看列出的 install tail 與測試，確認巢狀呼叫時 rollback 行為有沒有被改掉。

契約本體已對上。接下來核對每個 install tail 的進入點、提早 return，以及 `with` 區塊結束後還有沒有補丁。

### Verdict
APPROVE

### Findings
None.

### Missed risks
A nested `with installation():` only reuses the active `PatchSet` and returns. It does not roll that set back, so a failure inside `plugin.register` still undoes every nested patch and flag once on the way out. The post-wrap failure test covers only `ax_btree_graph`; the other tails follow the same shape (`mark_installed` last, no return inside the block). Rollback still does not cover non-patch side effects: `AutoConfig.register` in `ax_draft.install` stays outside the block, and the `hybrid_linear_attn_backend` import in `ax_gdn_recurrent.install` runs after the first patch, so a failed import can leave import-time state behind while the method wrap is restored.
