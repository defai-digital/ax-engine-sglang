**決定：核准（無具體正確性缺陷）。**

1. **時鐘與事件**：[bench_tendem.py](../../benchmarks/sglang/bench_tendem.py#L82-L100) 的 `measure_ids` 與 [bench_tree_core.py](../../benchmarks/sglang/bench_tree_core.py#L87-L124) 的 `stream` 皆使用 `time.perf_counter()`。`request_start_s`（`started - group_start`）量測 worker 實際發起 HTTP 呼叫相對於 pass 開始的時間；`ttft_s` 與 `first_chunk_tokens` 對應首個非空 `output_ids` 區塊；`wall_s` 對應串流至 `[DONE]` 結束，皆與 [README.md](../../benchmarks/sglang/README.md#sustained-streaming-on-thor) 一致。
2. **補位後對齊**：`measure_ids` 以 `ThreadPoolExecutor.map` 依輸入順序收集結果，[bench_thor_sustained.py](../../benchmarks/sglang/bench_thor_sustained.py#L139-L155) 的 `measure` 再依同順序寫入各欄位，與 prompt 及 `verification_counts` 對齊。
3. **數值摘要與無關路徑**：`ttft_p50_ms`、`ttft_p95_ms` 與 `latency_p95_ms` 仍對排序後數列取相同分位索引，語意未變。`stream` 的 `group_start` 預設為 `None`，未影響其他呼叫端與 `fixed` 模式。

**缺漏檢查**：[test_thor_sustained.py](../../ax-engine-sglang/tests/test_thor_sustained.py#L101-L119) 的 `test_per_request_times_remain_in_prompt_order` 同步 mock 了 `core.stream`，未實際觸發不同耗時的亂序完成與執行緒補位情境。
