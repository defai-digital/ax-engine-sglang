**建議：有條件 Go，只作為 opt-in 原型。** 預設維持不變。四客戶端的輸出差異還沒查清楚之前，不要出貨。

**證據（來自本 checkout）**
- `ax_dflash_draft_vocab.py:133` 用 `isinstance(..., FlashInferAttnBackend)` 判斷，遇到其他 attention 後端就直接跳過，不會報錯也沒有提示。所以搭配 Triton 時，這個選項目前沒有作用。
- `defaults.py:823` 的說明只提到 FlashInfer。
- 保留 graph buffer 的 hook（`prefill_wrappers`）只有 FlashInfer 版本，Triton 沒有對應的 hook。

**假設（我沒有檢查外部 runtime）**
- 你描述的 Triton metadata 佈局，包括共用的 buffer 切片和 `max_extend_len`。
- 7–8% 的提升和四客戶端的差異，是你初步量測的結果，我沒有看到原始數據。
- 我推測輸出不同是因為 target 驗證時的 batch 形狀改變了，而不是 bug。

**最小實作**
1. `_graph_hooks` 改成接收一個檢查函式。FlashInfer 繼續用原本的 identity 檢查；Triton 只在 Qwen4 上，而且後端類別必須完全是 `TritonAttnBackend`（不接受子類別）才啟用。
2. capture 子集 graph 之前：逐一列出 native graph metadata 的欄位。只要出現不認得的欄位，或 window 相關欄位不是 None，就跳過，只保留 native graph。
3. capture 子集 graph 之後：逐一比對每個 tensor 的位址、shape、stride、dtype，以及 `max_extend_len`。任何一項不同就拒絕啟動。
4. 所有 size 都 capture 完之後，再整體比對一次（只做一次）。
5. decode 路徑完全不新增檢查。

**測試**
用模擬的 Triton 後端做 CPU 單元測試：
- 欄位都相同時，才發佈子集 graph 的 key。
- 位址、寬度不同時拒絕啟動；出現新欄位或 window 時跳過。
- 子類別一律跳過。
- 原有的 FlashInfer 測試保持不變。

**額外閘門**
- 先用兩台都跑 FlashInfer 的 server 量四客戶端的輸出差異，當作基準。只換成 Triton draft attention（不開子集）時，差異不得超過這個基準。
- 交錯送出可用子集和不可用子集的請求，至少 200 個 prompt，確認切換 graph 和退回完整詞表都正確。
- 速度提升要跟 Triton 不開子集的結果比，不是跟 FlashInfer 比。
- 記錄在 0.60 mem fraction 下，兩份 graph 用了多少記憶體，以及剩下的 KV token 數。

**風險**
- **後面 capture 的較大 size 重新配置了 `_verify_mask.buffer`**
  - 影響：較早的 graph 讀到已釋放的記憶體，draft 結果靜默出錯。
  - 補救：第 4 步的最終比對，不一致就拒絕啟動。
- **SGLang 升級改了 metadata 欄位**
  - 影響：replay 時有 tensor 沒被就地更新，讀到過期資料。
  - 補救：遇到不認得的欄位就跳過；加一個綁定 SGLang 版本的測試。
- **Triton 本身造成數值差異**
  - 影響：greedy 輸出改變。
  - 補救：維持 opt-in，verified profile 不納入。
- **兩份 graph 佔用記憶體**
  - 影響：Thor 上 OOM 或 KV 容量變少。
  - 補救：發佈前先量測。
