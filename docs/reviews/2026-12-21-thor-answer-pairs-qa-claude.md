## 結論：值得做一個小型離線比較器

新增 `benchmarks/sglang/compare_thor_answers.py`，只讀兩份 `bench_thor_answers` receipt。現有的 `compare_qwen4_runs.py` 和 `compare_ids` 用的是 `requests`、`output_ids`、`index` 結構，不能直接套用。

**對齊（不符就直接報錯）**
- 兩份的 `prompt_sha256`、`cap`、`seed`、`scored`、`slots` 必須相同。
- 依 `mode` 配對，不依位置。每份必須剛好有一個 `fixed` 和一個 `refill`。這樣 `--reverse` 反轉順序後仍能正確配對。
- 各 pass 的 `id`、`task` 依序完全一致。
- 逐列驗證：`sha256` 為 64 位十六進位；`tokens ≤ cap`；`finish` 只能是 stop 或 length；`length` 表示 `tokens == cap`；`omitted_stop` 只能出現在 stop。

**區分三類變化**
- **ID**：`sha256`、`tokens` 或 `finish` 不同。
- **計數**：hash 相同但 `verify` 不同，只影響效能。逐題列出差異，不要只給淨值，因為正負變化會互相抵銷。
- **分數**：分別列出 `lost` 和 `gained`。84→84 但一題失分、一題得分的情況必須看得出來。
- 另外比較同一份 receipt 內 fixed 與 refill 的 hash，用來分開「提交模式造成的差異」和「重啟造成的差異」。

**選用的失敗條件**（預設只報告）：`--require-same-ids`、`--require-same-counts`、`--no-score-loss`。

**特殊情況**
- **純 target 對照**：`ar=True`，`verify` 一律為 0。只要任一邊是 AR，就略過計數比較並輸出 `null`。ID 和分數照常比較。
- **單 token 停止**：投機解碼這一側允許 `count==1` 時 `verify==0`，排除在計數差異之外，另外列出。`omitted_stop` 不同時，標為 metadata 差異。
- **沒有答案鍵 digest**：`prompt_sha256` 不涵蓋 `expected`。所以若 hash 相同但 `correct` 或 `strict` 不同，就直接報錯，提示答案鍵可能不同。之後另做一個小改動：在 bench 記錄 `answers_sha256`。兩份都有時必須相等；舊資料沒有則只發警告。

**最小範圍**：比較器加兩個測試，不修改 bench。

**回歸測試**
1. `test_reversed_order_pairs_by_mode_and_reports_lost_and_gained`
2. `test_target_only_and_one_token_stop_skip_count_regressions`
