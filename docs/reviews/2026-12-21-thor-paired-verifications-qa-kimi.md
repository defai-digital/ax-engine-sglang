**結論：通過（靜態審查）；未發現實際比對錯誤。**

- `bench_tendem.py:160` 的 `paired_verifications` 逐 prompt 記錄差異；例如 `2→1、2→3` 雖使總量與中位數維持不變，仍會列出兩筆 `verification_differences`。`compare_ids` 與 `main` 仍只以 token-ID 差異觸發 `--require-exact` 失敗。
- 反向提交會還原原始 prompt 順序；快取非零、缺失或無效计数均會拒絕；warmup 與計量請求分離。完整收據由 `compare_qwen4_runs.py:56` 對雙方重新驗證；舊收據及無驗證次數的 target-only 收據仍可用作 ID 參照。現有測試已涵蓋這些情境。

**可選的新防護：** `paired_verifications` 本身信任呼叫者已完成對齊與型別驗證。若日後直接傳入反向列序，或 `spec_verify_ct=True/0/None`，可能產生錯誤配對或例外；目前兩個正式呼叫路徑均已先行驗證，因此不是現行收據錯誤。可新增直接呼叫該函式的反向索引及無效计数測試，並在函式入口檢查索引一致、计数為正整數且排除 `bool`。
