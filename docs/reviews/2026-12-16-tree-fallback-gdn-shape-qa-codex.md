FAIL

1. **高風險｜`fc1_fused.py:176–184,206–212`、`tree_kernels.py:161–163,205`、`ax_btree_kernels.py:108–110,162`**

   TP1 啟動時設定 `AX_AUTO_DEFAULTS=0`，實際模型有 48 個 value heads，卻手動設定 `AX_GDN_HEADS=32`。預期在首次核心執行前拒絕。實際上，單請求及批次驗證都按 32 頭配置輔助緩衝區，卻按 `v.shape[2]` 的 48 頭執行 Triton 核心，可能在 CUDA graph 捕捉期間就越界寫入。`_spec_state()` 到 commit 才執行，為時已晚。

   最小修正是在兩條驗證路徑啟動核心前，共用一個檢查，核對 `ssm_states.shape[1:]`、實際 value heads 及 Q/V 頭寬是否符合 `(GH, 128, 128)`，保留 commit 的全層檢查。

2. **中風險｜`fc1_fused.py:26–42`、`test_fused_state_guard.py:47–53`**

   同一程序中，worker A 的 48 層狀態通過檢查後，worker B 換成 24 層狀態。預期重新驗證，實際因模組全域 `_STATE_CHECKED=True` 而放行，snapshot 仍按 48 層索引。新增測試甚至明確要求放行第二個錯誤狀態池。

   最小修正是每次檢查 shape，或按實際狀態池物件快取驗證結果。測試應驗證更換狀態池時會重新檢查。

3. **中風險｜`config.py:510–513`、`defaults.py:1064–1069`**

   `FC1_DFLASH_TREE` 搭配 `AX_TREE=0`、`FC1_TREE_N=16`、TP2，啟動預設仍會設定 `FC1_FUSED=1`。純鏈模式不執行融合樹核心，卻遭新規則拒絕。離線 doctor 已重現。

   最小修正是將條件改為 `config.fused and config.tree and ...`。未找到已實測的 TP2 純鏈配置，因此尚未證實既有測量路線受到影響。

4. **低風險｜`config.py:502–513`**

   TP2、`AX_SSM_POSITIONS=8`、radix cache 開啟時，先收到建議加入 `--disable-radix-cache` 的錯誤。照做後仍被融合規則拒絕。應將融合 TP/PP 檢查移到 radix 規則之前，保留原有 DP 限制。

5. **低風險｜`ax_chain.py:846,893,998,1026`**

   首輪回退記錄為 round 0，同輪 dump 和 lattice trace 卻記為 round 1。應在回退訊息使用 `round_index + 1`，並補上輪號斷言。

**其餘核對結果**

- 上游產生的 worker 每輪只有一次 `choose()`，未發現重複計數。兩種回退原因符合現有 readiness 判斷。
- `temporal` 五維檢查符合一般配置及 envelope view。`ax_state_cap` 只縮減 intermediate SSM。
- Qwen4、Flash Next、MiniMax 原生路線及 parity 未受新規則影響。獨立 DP 副本可通過，TP2 搭配 DP attention 仍會被拒絕。

**驗證缺口**

唯讀執行 122 項 CPU 測試通過，4 項 CUDA 測試跳過。另以替身重現提前啟動核心、跨 worker 檢查失效及回退後恢復。尚未執行 GPU serving、實際越界偵測或多卡驗證。
