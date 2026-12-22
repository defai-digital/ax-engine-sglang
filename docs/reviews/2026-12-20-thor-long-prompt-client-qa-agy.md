**結論：通過（無阻斷性缺陷）。**

經唯讀審查，擴充後的 [check_thor_capacity.py](../../benchmarks/sglang/check_thor_capacity.py) 符合四項預期要求：

1. **保留既有短上下文測試**：`cases()` 保留 `1792`（Qwen4）與 `4096`（Tendem）的長度向量與 `burst = 64`，僅在 `context == 8192` 時切換為 `burst = 128` 與長上下文配置，並由 [test_thor_capacity.py](../../ax-engine-sglang/tests/test_thor_capacity.py) 的 `test_inputs` 驗證。
2. **反轉順序時的 per-request TTFT 對應正確**：`probe()` 透過 `pool.map(request, order)` 取得對應 `order` 的結果後，以 `dict(zip(order, times, strict=True))` 依輸入索引 `0..slots-1` 重排 `stream_times`，且 `time.sleep` 延遲位於 [bench_tree_core.py](../../benchmarks/sglang/bench_tree_core.py) 的 `stream()` 計時之前；`test_live_comparison` 已涵蓋此路徑。
3. **區分容量與可重複性**：`main()` 僅在 `--require-exact` 或 `enable_deterministic_inference` 為真時將 `changes` 納入 `passed` 失敗條件，其餘情況僅記錄 `differences`。
4. **偵測強制停止與縮回（retraction）後的變化**：`force_stop()` 後以 `replay` 比對初始 `control` 序列並檢查空閒 KV 歸零；`retractions()` 驗證同 inode 日誌增長與 prefill 記錄，任何 `#retracted_reqs > 0` 皆使 `passed` 為 `False`。

**無阻斷問題；[REPORT.md](../../results/thor_nvfp4_hotpath/REPORT.md) 應明確說明的採樣限制：**
`monitor()` 每 120 ms（加 RPC 時間）輪詢一次 `/v1/loads`，且 `main()` 中的 `full` 僅檢查 `num_running_reqs == slots` 時 `max_at_full >= sum(case["lengths"])`（例如 8,192 上下文 256-token burst 僅檢查 ≥ 63,488 tokens），並未要求採樣器必須剛好在最後一個 decode 步捕獲 `context * slots`（65,536 tokens）的峰值；短於 120 ms 的峰值可能漏測而誤判失敗，而滿載 65,536 tokens 的容量結論是結合「全員並行運作、無縮回且皆完成全部預算輸出」共同推論，而非直接由 `/v1/loads` 瞬時峰值讀數單獨證明。
