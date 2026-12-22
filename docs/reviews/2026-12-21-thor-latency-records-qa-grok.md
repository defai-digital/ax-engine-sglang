決定：這次量測可以拿來重跑。未發現具體正確性缺陷。

`stream` 全程用 `time.perf_counter`。HTTP 起點在 `urlopen` 之前，TTFT 是第一個非空累積 `output_ids` 行，`wall_s` 計到串流讀完；`[DONE]` 不寫入 `last_s`。`measure_ids` 把同一次 pass 的起點當作 `group_start`，`ThreadPoolExecutor.map` 在 worker 補位後仍按提交順序回傳。`request_start_s`、`request_ttft_s`、`request_wall_s`、`first_chunk_tokens` 與 `verification_counts` 都沿這份 `rows`。p50 仍是排序後的 `(n-1)//2`，p95 仍是 `ceil(0.95*n)-1`（24 筆為次慢）。`fixed`、completions，以及 `bench_tree_core.measure` 不傳 `group_start`，原有 TTFT 與 `wall_s` 的演算法沒有改。
