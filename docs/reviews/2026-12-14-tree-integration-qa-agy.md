### 審查發現（依嚴重程度）

1. **[高｜預設路徑] `AX_FAST=1` 缺少 `bound >= prefix` 與重疊鏡像校驗**
   - **函式**：`_tree_bound`、`_tree_plan`（[fc1_branch64.py](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L13-L84)）
   - **前提**：預設 `TREE_ENV`（`AX_FAST=1`、`FC1_BRANCH_PILOT=1`），使用無鏡像 `TritonAttnBackend`（`needs_cpu_seq_lens=False`、`FULL_MASK`）或 `enable_overlap=True` 且 `future_indices is req_pool_indices`。
   - **觸發**：排程重疊、過濾合併或槽位取消重配後，若 `nxt_kv_lens_cpu`（`bound`）小於裝置 `prefix`，或 `seq_lens_cpu` 未隨槽位更新；因 `ax_fast.CHECK` 預設關閉，直接進入 `plan_uniform_extend` 與 `tree_mask`。
   - **錯誤結果**：`verify_mask` 容量檢查以偏小的 `bound` 誤過，造成遮罩截斷或記憶體越界，輸出靜默錯亂。
   - **最低成本驗證**：在 [test_branch_state.py](../../ax-engine-sglang/tests/test_branch_state.py) 設 `ax_fast.CHECK=False` 測 `bound < prefix` 與過期鏡像；GPU 以 `AX_FAST_CHECK=1` 壓測重疊＋取消重配。

2. **[中｜預設路徑] 樹驗證分流繞過 `grammar_tree`**
   - **函式**：`EDITS["tree verify branch"]`（[worker_gen.py](../../ax-engine-sglang/ax_engine_sglang/worker_gen.py#L39-L51)）、`verify_branch`（[fc1_branch64.py](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L181-L235)）
   - **前提**：預設 `FC1_BRANCH_PILOT=1` 且 `batch.has_grammar=True`。
   - **觸發**：建立 `grammar_tree` 後若 `ax_chain.choose` 回傳 `'tree'`/`'btree'`，直接 `return verify_branch(...)` 而未傳遞文法樹（另 `_run_tree_verify` 先於 `_append_draft_kv` 呼叫 `on_publish`）。
   - **錯誤結果**：若 `ax_chain.choose` 未阻斷文法請求（待查不變量），將靜默產出違規 token。
   - **最低成本驗證**：查證 `ax_chain.choose` 對 `has_grammar` 的阻斷條件並補單測。

3. **[中｜實驗功能 `AX_GDN_PREFILL_GRAPH=1`] 預填圖依賴外部清零 `ssm_states`**
   - **函式**：`GDNPrefillGraphMetadata.fill`、`launch_exact`、`launch_padded`、`extend_in_graph`（[ax_gdn_prefill_graph.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L92-L181)）
   - **前提**：手動啟用 `AX_GDN_PREFILL_GRAPH=1`（`_plan_gdn_prefill_sm100` 預設關閉），同 bucket 混用 `prefix==0` 與 `>0` 請求或槽位重配。
   - **觸發**：`conv` 接收 `has_initial_state`，但 FlashInfer `_prefill_fn` 無此參數，固定讀取 `ssm_states[state_indices]`（`graph` 模式空序列讀保留槽 `0`）。
   - **錯誤結果**：若重配槽位未先清零（待查不變量：`MambaSlotAllocator` 與 `_fill_prefill_graph_metadata` 之清零保證），`prefix==0` 請求會靜默混入舊狀態。
   - **最低成本驗證**：查證 SGLang 1.0.0 槽位清零不變量，並於 [gpu_gdn_prefill_graph.py](../../ax-engine-sglang/tests/gpu_gdn_prefill_graph.py) 測實機槽位重配。

### 現有測試風險排除與缺口
- [test_branch_state.py](../../ax-engine-sglang/tests/test_branch_state.py) 排除異常未還原、`CHECK=True` 攔截及 `publish` 順序問題，**欠缺** `CHECK=False` 與真實重疊排程/槽位重配測試。
- [test_gdn_prefill_graph.py](../../ax-engine-sglang/tests/test_gdn_prefill_graph.py) 與 [gpu_gdn_prefill_graph.py](../../ax-engine-sglang/tests/gpu_gdn_prefill_graph.py) 排除 table 建置、尾端 0 長度剝除與混合前後綴重播（非 SM100 僅測 plumbing），**欠缺**真實槽位回收清零驗證。

### 預設設定建議
**無需調整**：[defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L757-L778) 的 `_plan_gdn_prefill_sm100` 已維持 `AX_GDN_PREFILL_GRAPH` 為手動啟用（僅預設 `AX_GDN_PREFILL_POOL=1`），應保持關閉直到補齊上述壓測。
