我會依指定順序唯讀檢查量測資料與核心程式，先確認可達錯誤，再提出兩個可實測的加速方向。

量測已讀完：四 warp 在 16 節點只快約 1–5%，32 節點約 16–25%；BV=128 在 16 節點較慢。接著核對核心適用條件與上游發布順序。

檔案在閱讀途中有變動，我改以最新內容核對 finish 發射條件與準確度開關。

沒有必須在合併前先修的可達正確性錯誤。四 warp 與條件式 `BV=128` 都不在失敗集；唯一被 `torch.equal` 剔除的是倒數 warp＝1。

`gdn-tuning.json` 的 config 順序是 value tile、prepare、inverse、finish。`(64, 8, 1, 4)` 在 16 個形狀都讓 value 對不齊（max abs 約 `1e-8` 到 `2.7e-6`）。`tree_kernels.py` 第 207 行與 `ax_btree_kernels.py` 第 142 行仍固定 `num_warps=4`。不要改成 1。

`ax_gdn_verify_tiles.py` 第 37–46 行的 `tree_finish_launch` 只在 SM110、節點 16 或 32、batch 1–8、q 為 `(1, rows, 16, 128)` bf16、v 為 `(1, rows, 48, 128)` bf16、state 為 fp32 且 `shape[1:]==(48,128,128)` 時覆寫。prepare 仍是 8 warp。N=32 且 batch≥4 才用 `BV=128`，與表上快過 `BV=64` 的區間一致；這些組態有時間、不在 failures，圖重放後仍 bitwise。N=16 的 `BV=128` 較慢（B=8：207 對 198 µs），程式沒有打開。N=64 直接回傳 `{}`。

長度先發布、再寫草稿 KV：`fc1_branch64.py` 第 87–98 與 149–153 行，對齊上游 `dflash_worker_v2.py` 第 4509–4557 行。`overlap_utils.py` 第 749–772 行只寫長度並 record event。`test_branch_state.py` 第 104–141 行鎖定 verify→publish→append，並還原 host mirror。不要為這次加速打開 `AX_GDN_VERIFY_TILES`：同檔第 17–20 行，ring tile 在 B200 改過 5/24 條 greedy。

首 token 中位數 370→395 ms、p95 約 1090 ms 不能由這個核心解釋。N=16、B=8 每層只少約 11 µs。第一輪端到端也不含此核心。

**實驗 1（現有 Thor，約半小時）。** `FC1_TREE_N=32`，`AX_GDN_TREE_FINISH=1` 對 `0`，並行 8、greedy。單核心是實測：B=8 由 459→347 µs/層（−24%）；batch≥4 的 `BV=128` 再由 347→322 µs。端到端是推測：預設 48 層約 5–6 ms/輪。停止條件：任一 greedy token 不同就還原；tok/s 增益小於 2% 則這段沒進關鍵路徑。同輪可加 N=16：單核心只 −1～5%，端到端預期在雜訊內（推測）。

**實驗 2。** 若服務含 64 節點，用同一 harness 只掃 finish warp 8 對 4，`BV=64`、倒數維持 4。今日第 39 行拒絕 64，這段加速為 0。停止條件：`torch.equal` 失敗，或服務 batch 的中位數增益小於 5%。不要掃倒數 warp，也不要全局改 `BV=128`。

`test_gdn_verify_tiles.py` 只測選擇。`gpu_btree_kernels.py` 第 83–105 行在 SM110 比對位元，但不重放 CUDA graph（json 有做）。
