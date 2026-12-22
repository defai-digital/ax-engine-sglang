**結論：先不放行，三個面向都不必改設計。** Triton 窄守衛方向正確，但最終版守衛還沒在 Thor 上實際跑過；FlashInfer 與舊版 replay 路徑可以接受；啟動器有一個已確認的環境變數繼承漏洞。

**Triton 窄守衛**
- 判斷條件很嚴：只接受確切的 `TritonAttnBackend` 類別，而且只在 day-0 SGLang 版本上啟用；各 indptr 長度須為 bs+1；共用緩衝區要同一物件。subset 擷取後還會再比對一次。其他版本一律退回原生 graph，屬於失敗即關閉。
- 這些條件和診斷擷取的結果一致，但那次擷取跑的是原型，不是 `_triton_buffers`。這仍是待驗的硬體條件。

**FlashInfer 與舊版 replay**
- 行為比 `ccc5db3` 更保守：只有已擷取的 size 才換成 subset 鍵，`projected` 為真才發布，並新增 wrapper 物件一致性檢查。`stream_idx` 的簽名差異由 `bind` 處理，單元測試也覆蓋舊版與新版簽名。

**啟動器**
- `--thor-draft-attention` 只在 Thor 啟用，`check_server` 會核對實際後端，兩者都正確。

**問題**

1. **已確認的 bug**：`thor-deterministic` 不會清除 `QWEN4_TUNE_DRAFT_ATTENTION`。
   - 觸發：shell 先 export `QWEN4_TUNE_DRAFT_ATTENTION=triton` 跑速度測試，接著執行 `thor-deterministic`。
   - 後果：確定性啟動默默改用 Triton draft attention，偏離已驗證的 408 筆一致結果。這和先前修掉的 HC/QSA 繼承漏洞屬於同一類。
   - 檔案：`benchmarks/sglang/run_qwen4_5090.sh:22`，應拒絕非 `auto` 的值或直接 unset。
   - 測試：`test_qwen4_optuna.py:73-75`，在 `dirty` 字典加入此變數。現有比對測試讓控制組與確定性組吃同一個環境，所以抓不到這個漏洞。
2. **已確認但影響輕微**：守衛的結果取決於擷取順序（`ax_dflash_draft_vocab.py:200`）。
   - 若某個不支援的 size 先擷取，會安靜退回原生 graph；若它排在已擷取的 size 之後，則丟出 "buffers changed" 錯誤並中止啟動，訊息也有誤導性。
   - 建議統一行為並補上測試：先用 `metadata(4)` 擷取，再讓 size 2 回傳 None。
3. **待驗的硬體條件**：守衛只檢查列舉過的欄位。
   - 未知的張量欄位（例如另一組 prefix 長度緩衝區）不會被拒絕。
   - 若 `_verify_mask` 這個屬性不存在、`window_write_sub_pools` 是 `[]` 或 `{}`，守衛也會默默停用 subset。
   - 建議在擷取時用 `vars()` 白名單檢查所有張量欄位，並把「保留原生 graph」的 log 從 info 提升為 warning。測試要補 `_verify_mask`、`window_lengths`、`window_write_sub_pools` 和 `is_draft_runner` 各自的拒絕案例。

**發布門檻**（預設仍為 FlashInfer，Triton 維持選用）
- 只在 Triton 後端內比較 full head 與 subset，兩種執行順序都跑；寬度 4/6/8、C1/C4，每格約 200 筆 prompt。
- 每個計時的 C 都必須出現 subset replay，fallback 與取樣檢查都要通過。
- C1 輸出必須 100% 一致。C4 不一致率不得高於 Triton 自身重跑的不一致率（寬度 8 時 Triton 自己只有 17/24 一致）。
- 速度要在兩種順序下都是正增益，才寫進報告。跨後端的差異另外列出。
