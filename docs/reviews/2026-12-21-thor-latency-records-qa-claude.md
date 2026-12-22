**結論：可以進行重跑。** 我沒有發現正確性缺陷，以下是逐項檢查結果。

- **時鐘與事件：** `started`、`group_start` 和每個資料事件都用同一行程的 `time.perf_counter()`，所以跨執行緒可以直接比較。計時起點在 `urlopen` 之前；TTFT 取第一個有 `output_ids` 的資料行到達的時間；`wall_s` 包含等待 `[DONE]` 和關閉連線，與 README 寫的「until the stream finishes」一致。
- **補位後的對齊：** `pool.map` 會依輸入順序回傳結果，與完成順序無關；reverse 模式也會在加上 `index` 前把順序反轉回來。測試的 stub 從 prompt 推算數值，所以真的有驗證對齊。
- **統計量的意義：** p50、p95 和 `latency_p95_ms` 仍然是排序後取同一個名次，跟以前一樣。24 筆時 p95 是第二慢的值，與 README 相符。
- **其他路徑：** `bench_tendem.py` 的 stream 模式現在每列多了 `start_s`、`first_s`、`last_s`，但 `load_reference`、`compare_ids` 和 `paired_verifications` 都只讀特定欄位，不受影響。fixed 模式沒有變。

非阻擋的小問題：

1. `benchmarks/sglang/README.md`：`request_start_s` 的起點是 `measure_ids` 裡的 `start`，比每趟的 `start_s` 晚一點點，差距可以忽略。
2. `bench_thor_sustained.py:150`：`last_s`（最後一個資料事件）已經算出來，但沒有存。如果想把伺服器送完和客戶端收尾分開，就要把它也寫進輸出。
