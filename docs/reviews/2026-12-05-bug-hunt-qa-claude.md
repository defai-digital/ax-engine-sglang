我只找到一個有程式碼依據的問題，而且它出錯時會直接報錯中止，不會產出錯誤數據。除此之外，三個工具沒有找到能證實的正確性 bug。限制：沒有執行任何程式碼，因為在三個測試檔上跑 unittest 的指令被權限擋下；本機也沒有安裝 SGLang 原始碼。所以下面的結論都是讀程式碼推出來的，牽涉 GPU 執行路徑的部分無法在本機證實。

## 發現

**1. 成對 logits 診斷用了未轉換的 GDN 槽位，和 commit 階段用的槽位不一致（低嚴重度，出錯時直接報錯）**

- 位置：
  - `benchmarks/sglang/qwen4_state_reference.py:312` 直接用 `get_mamba_indices(...)`，沒有經過 `translate_mamba_indices`。
  - 另一邊 `benchmarks/sglang/qwen4_commit_probe.py:153` 用的是轉換後的槽位。`:233` 會檢查 `scatter` 收到的 `live` 和這組轉換後槽位相同，然後在 `qwen4_state_reference.py:245` 把它存進 `saved`。
- 觸發條件：只要 `translate_mamba_indices` 不是恆等映射就會觸發。這不是假想情況：`ax_gdn_chain_replay.py:63`、`fc1_fused.py:218/251/273` 都會做轉換，`test_gdn_chain_replay.py:134` 的測試也模擬成「+100」。流程如下：
  1. 設定 `AX_QWEN4_STATE_REFERENCE=1,4`。
  2. 第 r 輪的 commit 把轉換後的槽位存進 `saved`。
  3. 第 r+1 輪進入 `compare_next_logits`，拿未轉換的槽位去比。
- 結果：`:314-316` 一定不相等，丟出 `RuntimeError("paired verify did not start from the preceding GDN commit")`，整個診斷啟動中止。如果跳過這個檢查，`:319-351` 還會讀寫錯誤的 `caches.temporal` 槽位。
- 預期行為：兩邊用同一套槽位解析。
- 為何結論不受影響：RTX 5090 報告裡的成對比較有跑完，代表那次設定下轉換剛好是恆等映射，報告結論沒有被這個問題污染。
- 最小修正：
  ```python
  pool = runner.req_to_token_pool
  slots = pool.translate_mamba_indices(pool.get_mamba_indices(fb.req_pool_indices)).long()
  ```
  最好再抽出一個 `live_gdn_slots(pool, req_pool_indices)` 函式，讓 commit probe 和這裡共用。
- 回歸測試：用 `Mock` 做一個 pool，`get_mamba_indices` 回傳 `(18, 7)`、`translate_mamba_indices` 回傳 `(4, 1)`，斷言共用函式回傳 `(4, 1)`，並且和 `scatter` 期待的槽位相等。
- 信心：由程式碼追蹤證實。

## 最值得補的未測邊界

1. **`replay_prefix` 的維度測試太退化**（`test_qwen4_state_reference.py:82-104`）：測試用 `key_dim = value_dim = 1`、`k_heads = 1`。
   - 這樣測不出 state 的 K/V 是否轉置。`qwen4_state_reference.py:20` 的形狀檢查在 Qwen4 上也擋不住，因為 Qwen4 的 K 和 V 都是 128 維，轉置前後形狀一樣。
   - 也測不出 GQA head 對應用的是 `repeat_interleave` 還是 `repeat`（tile）。
   - 實測平均誤差只有 3.9e-6，暗示目前是對的，但 CPU 測試抓不到之後的回歸。
   - 建議：用 `k_heads=2, v_heads=4, key_dim=2, value_dim=3`，搭配一個逐元素迴圈寫成的參考實作做比對。
2. **`replay_prefix` 有兩條路徑完全沒測**：`bias is not None`，以及 `round_beta=True`（`:34-35`、`:44-45`）。
3. **commit probe 的離線讀取器直接信任記錄值**：`qwen4_commit_probe.py:summarize` 不會用每列的 `draft`/`predicted` 重算 `expected_tokens` 和 `expected_commit_len`，直接採用 GPU 執行時記下的值。相比之下，`audit_linear_verify.py:62-63` 會重算。結果是，一列被改壞的 receipt，只要和自己一致就能通過。建議離線端也呼叫 `plan_greedy_commit` 重算，並補一個「`predicted` 被改但 `expected_*` 沒改」應該被拒絕的測試。
4. **`summarize_reference` 沒檢查兩個欄位是否一致**（`:134-141`）：一是 `native_first_divergence` 和 `native_repeat.unequal` 的對應關係，二是分歧本身的 `metrics.unequal > 0`。偽造或損壞的分歧記錄可以通過。
5. **`first_trace_difference` 把 40 層寫死**（`:184`）。換成層數不同的模型時，在 GPU 上會直接報錯，CPU 測試只覆蓋了 40 層。
6. **receipt 必須剛好對應一組 pair**：`summarize_reference` 收到 `pair_sizes` 以外批次的 pair，報出的錯誤訊息是「missing planned」，會誤導排查。行為本身是拒絕，所以算正確，只是缺一個測試把它固定下來。
