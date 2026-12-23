# 審查結論：`AX_VERIFY_COMBINE` 與草稿 KV ring

審查範圍見 [brief](2026-12-23-verify-combine-qa-brief.md)。

| 意見 | 來源 | 查核 | 處理 |
|---|---|---|---|
| 只改模組屬性，可能漏掉其他呼叫路徑 | agy | `_verify_combine_stage2` 在 SGLang 1.0.1 只有 `verify_splitkv.py:534` 一個呼叫點，從模組全域取用。B200 伺服器內的追蹤顯示新核心已生效（每次 13.3 µs） | 不改 |
| override 之外可能再讀 ring 的環境變數 | agy、codex | 唯一讀取處是 `speculative_hook.py:1328`，在 `handle_server_args` 內執行。之後只讀解析後的欄位，而該欄位為真時仍會拒絕啟動。B200 以 `trtllm_mha` 草稿後端跑完整檢查，通過 | 不改 |
| 安裝時看目前的裝置，規劃時看 `base_gpu_id` | codex | 只有混插不同架構 GPU 的主機會不一致。其他 SM100 功能（`ax_gdn_verify_conv`、`ax_gdn_prefill_pool`）用同一種檢查 | 維持一致，不改 |
| FlashInfer 注意力時仍會啟用 | codex | 該路徑不呼叫這個核心，所以沒有作用，也沒有影響 | 不改 |
| 手動設 `AX_VERIFY_COMBINE=1` 可與 parity 並用 | codex、grok | parity 模式改用 FlashInfer 分頁注意力，不經過這個核心，但設定互相矛盾 | 改為啟動時拒絕，並加測試 |
| 在其他 GPU 手動設 `AX_VERIFY_COMBINE=1` 會讓伺服器無法啟動 | grok | 這是刻意的：未量測的 GPU 會收到「measured on SM100 only」 | 不改 |
| 缺 B200 的數值與實機測試 | agy、codex | 單元測試只驗證啟動條件與參數轉送。實機以伺服器速度、每輪 token 數與完整檢查驗證，記錄在[報告](../../results/sglang_1_0_1_port/REPORT.md#b200) | 已由實測補上 |

三份審查都沒有找到 KV ring 作法的錯誤。agy 認為可以合併；codex 與 grok 要求先加強設定檢查。查核後沒有找到會在支援的設定中出錯的情況，並採納了 parity 的檢查。
