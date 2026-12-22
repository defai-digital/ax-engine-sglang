**建議：** unit-page 啟動器只有在實測出現退回（retraction）時，才為每個 slot 加 64 個 KV token。依推算，目前預算剛好卡在邊界，很可能會退回，但還沒有 unit-page 的實測。

**已觀察到的證據**
- `run_tendem_thor.sh:54` 設定 `--max-total-tokens 4096×slots`，`test_tendem.py:56` 也寫死這個值。
- 八個 slot 時，`defaults.py:443-459` 會設 `min_free_slots_delay=1`，也就是立即准入。四個 slot 沿用 SGLang 預設，等兩個 slot 空出才准入。
- REPORT 只測過**單一**4,032+64 請求能被接受（第 1680 和 1722 行），沒有 unit-page 下多個請求同時接近容量的測試。
- `ax_chain.py:95-99` 顯示每個請求會預先配置比已提交長度多 16–32 個 token。
- 64/128/256 頁的退回次數，以及 256 頁有 2/160 回覆改變，是你提供的數據。

**假設（我沒讀 SGLang 原始碼）**
- 照你給的公式，unit page 時保留量 = 2×max(32, 15×2) = 64。
- 8×4,032 = 32,256，剩 512，正好是 8×64。radix 關閉後沒有可回收的 token。第一輪就預先配置 +32，所以 `check_decode_mem` 應該第一次 decode 就失敗。
- 四個 slot 也一樣：16,384 − 4×4,032 = 256，正好是 4×64。

**什麼能否定需要額外容量**
- 不加容量的一組在多次冷啟動中完全沒有退回。
- 前提是確認真的到了峰值：日誌顯示 #running = N、token usage ≥ N×4,032/pool，而且最小可用量曾低於 N×64。
- 輸出與序列 C1 參考完全一致。
- 如果請求沒有同時駐留，零退回不能當證據。

**什麼能證明需要**
- 不加容量時有 ≥1 次退回、中止或 KV OOM，而加 64 後在 4 和 8 slot 下都是零退回。
- 短控制組吞吐差異在約 1% 的伺服器間差異內。
- 閒置 KV 回到滿量，沒有洩漏。

**可能的混淆**
- 池子變大會改變 PrefillAdder 的 `rem_total_tokens`，短提示的准入和批次組成可能跟著變，貪婪輸出也可能變。
- 4 和 8 slot 的准入策略不同，不能合併比較。
- 吞吐量 profile 的 512 chunk 和確定性 profile 的不切塊 1,024 budget 會改變請求駐留的時間錯開方式。
- 冷啟動順序和不同伺服器之間的差異。

**最重要的缺失控制：峰值同時駐留的量測。** 開 `AX_CHAIN_CHECK=1`（記錄 `alloc_min_gap`），加上 `ignore_eos`，逐步記錄可用量和 #running。要證明沒加容量的那組真的有 N 個請求同時接近 4,096。順序用 ABBA 冷啟動，4 和 8 slot 分開跑。

**決策規則：** 任何一次冷啟動，在確認峰值時出現退回，就採用 `(4096+64)×slots`。如果確認峰值後兩次冷啟動都零退回，就拒絕。如果沒達到峰值，結果判為無效。

**程式與穩定性風險**
- 改預算時要同步更新 `test_tendem.py:56`。
- `--context-length` 不可跟著改成 4,160，否則邊界問題會重現。
- 要在 `/server_info` 確認 `max_total_num_tokens`、`max_running_requests` 和 GDN/mamba state pool 沒變，因為 hybrid 模型可能用 total/context 推導請求池大小（假設）。
- Thor 是統一記憶體，多出的 512 token 很少，但仍要記錄最小 `MemAvailable`。
- 退回後重新 prefill 會改變批次組成，所以確定性比對也必須記錄退回次數。
