• 我會依指定順序核對 dispatch、核心索引與提交路徑，並區分核心契約及服務可達輸入。

• 目前已確認批次核心會保留負 slot 的輸出計算、僅遮罩歷史寫入；接著核對索引張量配置與 in-place 提交順序。

• 僅靜態審查，未執行 GPU。`ax_btree.py:101-130` 的四欄由舊到新；兩核心均按 `j=0..3` 以 FP32 累積，寫回 `j=1..3`，正常輸入的歷史索引一致。

  1. **高：單筆負 slot 會越界。** `fc1_conv.py:17-29` 未夾住來源、未遮罩目的。最小測例：以 `N=C=1` 直接 launch，`conv_state=base[1:]`、`slot=-1`，會讀前方 sentinel；`window=base_w[1:]`、`dst=-1`，會覆寫前方 sentinel。建議與批次一致保存 raw slot、讀取時 `max(slot,0)`，且僅在來源與目的皆非負時寫歷史。

  2. **高：批次補齊列的保護不完整。** `ax_btree_kernels.py:9` 宣稱 `slot=-1` 不寫入，但 `_conv` 在 `:38` 只檢查 `dst_raw`。最小測例：`B=N=C=1`、`slot=-1,dst=0`、window 預填 sentinel；目前仍用 slot 0 計算並寫三欄。修正為 `(slot_raw>=0)&(dst_raw>=0)`；Y 可維持 slot 0 的虛設輸出。服務端確有 CUDA-graph 補齊設計，且 `fc1_conv.py:48-49` 原樣轉交索引，但這些檔案不能證明負來源必搭配負目的；單筆路徑則未見會產生負 slot 的證據。

  3. **中：非連續契約不一致且測試不足。** CS/X/IW 有完整 stride；W/B/CI 卻在 `fc1_conv.py:21-26`、`ax_btree_kernels.py:30-35` 假設連續。最小測例：`weight=base[:,::2]` 會讀錯；padded-stride 的 CS/X/IW 則應通過。CI 在服務路徑由 `cat/stack` 產生、是連續的；W/B 布局沒有入口保證。建議入口 assert W/B/CI contiguous，或補 stride。`gpu_btree_kernels.py:50-65` 只測正值、連續卷積；負值測試僅覆蓋 snapshots。

  4. **中：in-place 要求 track 與 working slot 不同。** `_snapshots` 對任一負 slot 會返回，且先讀舊態再寫；`fc1_fused.py:251-263` 先 checkpoint 再 accepted-state in-place，順序正確。但若兩 slot 相同，第一次寫入會改變第二次來源。以不同 track/accepted endpoint、`track_slots=slots` 可重現；建議列為呼叫契約並在診斷模式檢查。正常服務應使用不同 slot，現有測試亦如此。

  **最值得測量：** 共用核心後，每個 channel tile 一次處理同一請求的 4 個節點，四組 weight 只載入一次，節點內仍維持原 `j` 順序。16/32 節點皆可整除，可減少 weight load/L2 流量且不改 BF16 輸出、window 位元或索引。若任一輸出位元不同、Thor 上 B1–8/N16/32 的增益低於重複測量噪聲，或 B1 明顯退步，就放棄。
