**決策：值得新增小型 `compare_thor_answers.py`**，只讀取兩份現有 JSON；不重跑、不重新評分，也不試圖還原首個差異 token，因為 receipt 只有雜湊。

- **對齊與驗證**：依 `mode` 配對 fixed/refill，不能依反轉後的陣列位置；再依有序問題 ID／task 配對。要求相同的 `prompt_sha256`、seed、cap、slots、scored、AR 狀態及完整的固定集合，並核對除受測項外的 server 設定。驗證 SHA-256 格式、唯一 ID、`0≤tokens≤cap`、finish、`strict⇒correct`、非負整數 verify，以及 `omitted_stop` 僅屬於 stop。
- **分層報告**：逐 `(mode,id)` 分別列出輸出雜湊差異、長度／finish／`omitted_stop` 差異、verify 增減，以及 strict/permissive 的遺失與新增答案。總分同為 84/88 仍須顯示一失一得；雜湊相同而 verify 改變屬計數差異，雜湊改變而分數不變仍是 ID 差異。
- **target-only 與立即停止**：AR 的 verify=0 合法；跨 AR／推測式只比輸出與分數，不要求 verify 相等。推測式立即停止可verify=0：舊 receipt 中應由 `tokens + omitted_stop == 1` 且 finish=stop 辨識，包含 EOS 未回傳而 `tokens=0` 的情況（`bench_thor_answers.py:76-95`）。
- **失敗策略**：格式或對齊錯誤一律失敗；回歸預設只報告。以 `--require-exact` 將雜湊／finish／長度差異設為失敗，`--require-counts` 涵蓋同類推測式的逐題 verify 改變，`--require-scores` 涵蓋任一逐題分數退步。
- **舊資料限制**：`prompt_sha256` 不含答案鍵；舊 receipt 無法證明 expected key 相同或從雜湊重評分，應明示此限制，新版再加 `answer_key_sha256`。

兩個回歸測試：`test_reverse_protocol_pairs_by_mode_and_reports_score_churn`、`test_target_only_and_one_token_stop_allow_zero_verify`。
