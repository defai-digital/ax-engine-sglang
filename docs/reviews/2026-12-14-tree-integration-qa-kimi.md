• 我先沿樹狀計畫、驗證到 worker 交接追蹤狀態，再檢查預填圖的支援條件與測試覆蓋。

• 預填圖本身僅在 `AX_GDN_PREFILL_GRAPH=1` 時安裝；接著核對測試是否涵蓋 slot 重用、混合前綴與交接不變量。

• 1. **高風險，尚未證實可達：slot 重用可能沿用舊長度。**
     函式：`_tree_plan`、`_tree_bound`（`fc1_branch64.py:29,59`）。前提為 tree 路線、overlap、`AX_FAST=1`、未開啟完整檢查；請求取消後立即重用 slot，且 `seq_lens_cpu` 或 `nxt_kv_lens_cpu` 尚未刷新。此時 `future_indices is req_pool_indices` 仍可能成立，舊長度便用於 KV 規畫及 mask；過短會截斷，過長會造成錯誤偏移，可能靜默讀寫錯誤 KV。`CHECK` 也擋不住「舊 reservation 大於新 prefix」。現有測試只排除重排、不同 tensor、匹配重用及開啟 `CHECK` 的錯位，**未測同 tensor、不同請求世代**。最低成本驗證：連續取消並重用同 slot，比較 overlap 與序列執行；並查明 Scheduler 是否保證 verify 前逐列刷新兩份長度。

  2. **中風險，交接不變量未驗證：發布早於 draft KV 寫入。**
     `_run_tree_verify` 在 `fc1_branch64.py:98` 呼叫 `on_publish`，之後才於 `:153,234` 執行 `_append_draft_kv`；`worker_gen.py:47` 直接交接此流程。若發布可讓排程器完成、取消並重新分配請求，舊 `plan` 可能把 hidden state 寫進新請求 slot。現有測試只驗證順序與例外還原，沒有並發取消。需查證：`on_publish` 是否僅解析長度，以及請求槽位與 plan 配置是否保留到 append 完成；可用阻塞 append 後嘗試重分配的最小測試驗證。

  預填圖未發現具體錯誤：GPU 測試以同 bucket 混合有無前綴、變換 slot 並逐位比較輸出及全部狀態，已排除受測案例的 metadata、padding 與 slot 刷新錯誤，但未涵蓋真實排程取消。

  **預設設定：**GDN 預填圖維持明確 opt-in，無需調整；tree＋overlap 在上述不變量查明前不應視為已驗證，若上游不能保證，應預設停用受影響的重用捷徑。
