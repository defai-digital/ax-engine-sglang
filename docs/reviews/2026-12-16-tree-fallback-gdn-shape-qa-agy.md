FAIL

### 審查發現（依嚴重度排序）

1. **中嚴重度 — `fc1_fused.py:174-184`、`fc1_fused.py:204-212`：`fused` 與 `fused_batched` 在 `_spec_state` 之前即存取 GDN 狀態與 `aux` 緩衝區**
   - **觸發順序**：在一個樹狀驗證回合中，target forward 的 `TritonGDNKernel.target_verify`（`fused` 或 `fused_batched`）必定先於 `commit_mamba_states_after_verify`（`fused_commit`）執行；而 `_spec_state(pool)` 目前僅在 `fused_commit`（`fc1_fused.py:262, 297, 325`）呼叫。若在 `AX_AUTO_DEFAULTS=0` 或未經 `server_args_error` 攔截的路徑下，以錯誤的 `AX_GDN_HEADS`（例如目標為 48 heads 卻維持預設 `32`）或 `AX_GDN_LAYERS`（目標為 48 層卻設 `24`）啟動，首輪進入 `fused` / `fused_batched` 時就會先讀寫 `kw['ssm_states']` 並以 `Hv = v.shape[2]` 索引大小為 `GH` 的 `aux`（`keys`、`values`、`gains`）。
   - **預期 vs 實際行為**：預期應在寫入任何緩衝區前拋出 `_spec_state` 的 `RuntimeError`；實際上當 `Hv > GH` 時，`TK.tree_gdn_split` / `TKB.tree_gdn` 會先對 `aux` 越界寫入；當層數大於 `GL` 時則在 `assert li < GL` 觸發 `AssertionError`，根本不會執行到 `fused_commit` 的檢查。
   - **最小修正**：在 `fused`（`fc1_fused.py:174`）與 `fused_batched`（`fc1_fused.py:204`）呼叫 `tree_gdn_split` / `tree_gdn` 前，對 `v.shape[2] == GH`、`q.shape[3] == 128`、`v.shape[3] == 128` 以及 `kw['ssm_states'].shape[1:] == (GH, 128, 128)`（或 `li < GL`）加上一次性的明確 `RuntimeError` 檢查（可用模組層級旗標避免重覆開銷）。

---

### 重點問題確認

- **`choose` 是否會對同一回合重複計算 `tree_eligible`**：不會。`ax_chain.choose` 在整個程式庫中僅於 `worker_gen.py:45` 呼叫一次；回傳 `'tree'` / `'btree'` 後立即 `return verify_branch(...)`，回傳 `'chain'` 則直接進入線性驗證。
- **`_draft_sampler is None` 是否能正確區分兩種 fallback 原因**：是。`worker_gen.py:44` 將 `draft_features_ready` 定義為 `self._draft_sampler is not None and draft_out.can_run_graph`，因此 `not draft_features_ready` 時，`_draft_sampler is None` 即對應 `no_sampler`，否則必為 `draft_out.can_run_graph` 為假（`eager_draft`）。
- **`config.py:510-513` 新啟動規則是否誤擋現有有效配置與位置是否正確**：未見誤擋。`AX_NVFP4_VERIFY_PARITY`（設定 `FC1_FUSED=0`）、Qwen4-Exp（禁用樹狀路徑）與 MiniMax（EAGLE/PP）皆不啟用 `FC1_FUSED=1`；`dp_size > 1` 亦未列入檢查（`test_fused_state_guard.py:81` 已覆蓋）。規則置於 `AX_SSM_POSITIONS` + radix cache 檢查之後、`AX_BTREE_NODES_BY_BATCH=adaptive` 之前，順序合理。
- **`_spec_state` 形狀檢查與單次檢查安全性**：對照 `memory_pool.py:716-777`，無論標準配置或 `envelope_layout`（僅改變 stride，`temporal_state.shape` 同為 `(num_mamba_layers, max_slots, HV, V, K)`）皆與 `(len == 5, shape[0] == GL, shape[2] == GH, shape[3:] == (128, 128))` 相符，且不受 `ax_state_cap`（僅縮減 `intermediate_ssm`）影響；`mamba_pool` 於啟動後形狀固定，單次檢查安全。

---

### 驗證缺口

- 本次審查為唯讀靜態檢查，未實際執行 `unittest` 或任何 GPU / SGLang 1.0.0 實機驗證（僅依賴題幹提供的 CPU 測試結果：742 passed, 11 skipped）。
