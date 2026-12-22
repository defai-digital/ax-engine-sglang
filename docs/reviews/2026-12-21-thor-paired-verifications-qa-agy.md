**結論：通過（未發現已測得的錯誤，現有實作與測試符合所有要求）。**

**檢核摘要：**
- **反序送出**：[bench_tendem.py](../../benchmarks/sglang/bench_tendem.py#L82-L115) `measure_ids` 先反轉 `inputs`，執行後再反轉 `rows` 並寫回原始 `index`，確保 `compare_ids` 與 `paired_verifications` 按原順序對齊。
- **快取提示**：`load_reference` 驗證每筆 `cached_tokens == 0`。
- **分離暖身**：`bench_tendem.py` 與 [bench_qwen4_dflash2.py](../../benchmarks/sglang/bench_qwen4_dflash2.py#L261-L270) 皆將暖身與計時輪次分開，不混入驗證次數。
- **缺失或無效值**：`measure_ids`、`load_reference` 與 [compare_qwen4_runs.py](../../benchmarks/sglang/compare_qwen4_runs.py#L14-L42) `timing` 皆拒絕 `bool`、非正整數及不一致的 `tokens_per_verify`／`request_verifications`；缺欄位的舊收據或 `--autoregressive` 仍可作為 ID 參考，且維持僅因 ID 差異觸發 `--require-exact` 失敗（見 [README.md](../../benchmarks/sglang/README.md#tendem-repeatability-on-jetson-thor)）。
- **正負抵銷的次數變化**：`paired_verifications`（經 [test_bench_tendem.py](../../ax-engine-sglang/tests/test_bench_tendem.py#L254-L286) 與 [test_benchmark_tools.py](../../ax-engine-sglang/tests/test_benchmark_tools.py#L243-L280) 驗證）在 `median_paired_verification_delta == 0` 時仍於 `verification_differences` 完整記錄各筆變動。

**已測得錯誤 vs. 建議新增防護：**
- **已測得錯誤**：無。
- **建議新增防護**：
  - **位置**：[bench_tendem.py](../../benchmarks/sglang/bench_tendem.py#L144-L151) `load_reference`
  - **觸發資料**：收據缺少 `tokens_per_verify`，但 `requests` 含部分或無效 `spec_verify_ct`（如 `0`、`True`）。
  - **後果**：`load_reference` 僅在 `"tokens_per_verify" in first` 時檢查 `spec_verify_ct`，使受損收據被靜默略過驗證比對（不同於 `compare_qwen4_runs.py` `timing` 的嚴格拒絕）。
  - **建議修正／測試**：比照 `timing`，改以 `"tokens_per_verify" in first or any("spec_verify_ct" in r for r in rows)` 進行檢查，並於 `test_bench_tendem.py` 新增該案例測試。
