**建議：有條件 Go。** 僅支援 Qwen4／SM110 的明確 opt-in 組合，預設、FlashInfer 與舊 GDN replay 路徑保持不變。同 backend 正確性或並發測試未通過即 no-go。

**本機證據**
- 現行 guard 明確要求 FlashInfer，並以 wrapper identity 防止不同 plan buffers 重播：`ax_dflash_draft_vocab.py:131-136,144-165`。
- 原生／子集圖使用不同 allocation pools，成功投影後才發布 graph key；失敗會還原 pool：`ax_dflash_draft_vocab.py:147-165`。
- 現有測試涵蓋投影、歷史邊界、FlashInfer graph switch／fallback，但未涵蓋 Triton metadata 或並發輸出。
- 功能預設關閉；啟動器只是傳遞明確的 draft attention override：`run_qwen4_5090.sh:98-108`。

**假設**
Triton 每次 capture 新建 metadata、replay 原地更新共用 buffers，以及 7–8% 加速，均依你提供的資料；外部 runtime 未檢視。

**最小安全實作**
- 新增 Qwen4 專用 Triton capture adapter；要求精確 backend class、指定 runtime revision、target-verify、無 windows。FlashInfer wrapper hook 不復用。
- 子集 capture 前驗證原生 metadata；不認得的 layout 直接保留原生單圖。
- capture 後比較兩圖的 `kv/qo/mask_indptr` slices、KV indices、optional mask buffer：base tensor、位址／offset、shape、stride、dtype、device，以及 `max_extend_len == verify width`。
- 驗證成功才發布 size/stream-specific key；replay 僅做現有 ContextVar／dict 選圖，無 GPU sync 或 metadata introspection。

**額外門檻與風險**
- **metadata 被替换、window 出現或寬度改變 → 錯誤 KV/mask 讀取 → capture 前略過；capture 後拒絕啟動。**
- **capture 異常或 key 誤配 → 錯圖／pool 污染 → 還原 pool、不發布 key；測試例外及反覆 native↔subset 切換。**
- **四 client 數值差異 → 候選與輸出漂移 → 以 Triton full-head 為對照，width 4/8、concurrency 1/2/4 比較 top-k IDs/values、token 與 acceptance；FlashInfer↔Triton 差異另案記錄。**
- **額外圖造成 OOM 或收益消失 → 記錄峰值記憶體並保留 headroom；多輪 paired 1/4-client 效能無回歸才保留。**
- fallback 須覆蓋越界最近 64 tokens、mixed batch、non-greedy／grammar／extend、未 capture size，並確認 target verify 始終使用完整詞表。
