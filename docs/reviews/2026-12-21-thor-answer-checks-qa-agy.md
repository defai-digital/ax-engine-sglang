**決定：有條件通過**（離線配對與計數檢查可用，但早期收據存在驗證限制，且有邊界檢查與測試缺口）。

### 具體問題與測試缺口

1. **早期計分收據的驗證限制（假綠燈風險）** — `benchmarks/sglang/compare_thor_answers.py`
   - **觸發情境**：兩份 `scored: true` 收據中任一（或皆）缺少 `answer_key_sha256` 且搭配 `--no-score-loss`。
   - **現象**：`compare_runs` 僅標記 `answer_key_verified: false` 而不會阻擋比對，`--no-score-loss` 仍信任收據內建的 `correct`/`strict` 並可能回傳 0，無法防止不同題庫答案或舊版評分規則造成的假綠燈。

2. **剛好達 `cap` 時的 `omitted_stop` 拒絕** — `benchmarks/sglang/bench_thor_answers.py`、`benchmarks/sglang/compare_thor_answers.py`
   - **觸發情境**：模型在第 `cap` 個可見 token 觸發 `finish == "stop"`，且伺服器將未回傳的 stop token 計入 `completion_tokens`（即 `len(ids) == cap` 且 `completion_tokens == cap + 1`）。
   - **現象**：`bench_thor_answers.py` 因 `count > limit` 拋錯，且 `compare_thor_answers.py` 的 `length >= cap` 條件亦會拒絕此類合法 `omitted_stop`。

3. **未保留提交順序紀錄** — `benchmarks/sglang/compare_thor_answers.py`
   - **觸發情境**：其中一次執行使用 `--reverse`（先 `refill` 後 `fixed`）。
   - **現象**：`compare_runs` 正確依模式配對，但輸出未記錄雙方原始執行順序，事後無法從比對報告追查熱機或順序偏差。

4. **重要缺失測試** — `ax-engine-sglang/tests/test_thor_answers.py`
   - **觸發情境**：
     - 缺少無 `answer_key_sha256` 的舊版收據搭配 `--no-score-loss` 的 CLI 測試。
     - 缺少 `omitted_stop=True` 且 `tokens=1`、`verify=0` 在非 AR 模式下被拒的測試。
     - 缺少同檔比對（`samefile`）與損壞 `server` 欄位（如 `disable_radix_cache=False`）的失敗測試。
