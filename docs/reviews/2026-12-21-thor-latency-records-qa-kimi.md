**決策：通過。** 未發現具體正確性缺陷或重要缺失檢查。

- `bench_tree_core.py:92-123`：所有時間戳使用同一個 `perf_counter` 時鐘；TTFT 對應首個非空 `output_ids` 事件，`wall_s` 維持 HTTP 串流結束的既有口徑。
- `bench_tendem.py:95-114`：`pool.map` 保持輸入順序，補位不會錯配；reverse 模式也在賦予 prompt index 前還原順序。
- `bench_thor_sustained.py:141-155`：請求陣列維持 prompt 順序，百分位使用排序副本，p50、p95 與 latency 口徑不變。
- `test_thor_sustained.py:102-134`：測試實際迫使補位請求早於首個請求完成，能有效檢查乱序完成後的對齊。
- fixed、completion 及未傳入 `group_start` 的其他 `stream` 呼叫端不受影響。
