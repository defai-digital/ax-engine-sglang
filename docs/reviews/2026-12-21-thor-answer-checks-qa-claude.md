**結論：有條件核准。** 比對與配對邏輯大致正確。順序錯位、`--reverse`、AR 對照、`verify` 筆數互相抵銷，以及同一題得分一失一得的情形，都有偵測和測試。以下問題建議在合併前修正：

1. **舊收據的分數閘門可能誤報通過**：`compare_thor_answers.py:151`。缺少 `answer_key_sha256` 的舊收據（例如 84/88 那兩次）會回報 `answer_key_verified: false`。但 `--no-score-loss` 仍會以狀態 0 結束。建議在答案鍵未驗證時直接失敗，或要求另加明確旗標。README 第 439–441 行也應寫明這一點：舊收據的分數無法證明用的是同一份答案鍵。
2. **答案鍵摘要受數字寫法影響**：`bench_thor_answers.py:132`。`str(Decimal)` 會保留寫法，`5`／`5.0`／`"5.00"` 會產生不同摘要。答案相同時也會被誤判為「答案鍵不同」，應先正規化再雜湊。
3. **一般 EOS 的邊界情況**：`stress_multiuser.py:67`。伺服器若把停止符號從回傳 ID 中省略，模型第一個 token 就輸出 EOS 時，回傳的 `output_ids` 會是空的。這時 `generation_result` 會拋例外，整個執行中止，連收據都不會留下，無法記為 `omitted_stop`。至少要在 README 說明這個限制，或在 `request` 中記錄為失敗列。
4. **未報告執行順序**：`compare_thor_answers.py:121`。收據沒有 `reverse` 欄位，比對結果也沒有標示每一輪是第幾個執行。一份用 `--reverse`、一份沒用時，`request_rate_gain_pct` 會把模式差異和先後順序（暖機、溫度）混在一起。建議在 `pairs` 中輸出兩邊的執行順序。
5. **缺少的測試**（`test_thor_answers.py`）：
   - 舊收據加上 `--no-score-loss`：目前會通過，沒有測試覆蓋。
   - 只有得分、沒有失分時，`--no-score-loss` 應結束於狀態 0。
   - 兩份 AR 收據加上 `--require-counts` 應以狀態 2 結束。
