**結論：** 我沒找到實測錯誤。這次修改保留原本的 token ID 判定：`--require-exact` 仍只看 `differences`。驗證次數只多記成 `verification_differences` 和 `median_paired_verification_delta` 兩個欄位。

**已核對、未發現問題：**
- **反向送出：** `measure_ids` 送出後會把 `rows` 反轉回來，`spec_verify_ct` 跟 ID 在同一列，所以仍按原始提示對齊。`compare_ids` 會先比對 `index`，才呼叫 `paired_verifications`。
- **快取：** 參考檔必須 `cached_tokens == 0`；候選結果由 `checked_row` 以 0 檢查。
- **暖機分開：** 暖機用 fixed 模式、64 token，不寫入任何一輪結果。
- **缺值或無效值：** 參考檔若有 `tokens_per_verify`，每列都要是正整數，比率也要一致。只要任一邊沒有計數（只跑目標模型的結果或舊收據），兩個欄位都省略，ID 比對照常進行。
- **互相抵消：** 測試已涵蓋 −1/+1 抵消、中位數為 0 但列出兩筆差異的情況。

**可另加的防護（不是錯誤）：**

1. **反向順序的測試缺口**
   - 位置：`test_prefill_boundaries_compare_reverse_fixed_to_forward_stream`
   - 觸發資料：所有提示的驗證次數都一樣（`length // 4`）。
   - 後果：要是以後把 `rows.reverse()` 拿掉，或移到別處，計數錯位也不會被抓到。
   - 建議：讓模擬伺服器按提示長度回傳不同計數，再斷言反向那輪的 `verification_differences == []`。

2. **`paired_verifications` 本身不檢查 `index`**
   - 現有兩個呼叫端都先檢查過了（`compare_tokens` 和 `compare_ids`）。
   - 觸發資料：新的呼叫端直接傳入兩個順序不同的列表。
   - 後果：差異會掛到錯的提示上。
   - 建議：在函式內遇到 `old["index"] != new["index"]` 時直接 `raise ValueError`，並補一個順序調換的單元測試。

這次全程唯讀，我沒有執行測試。
