**建議：暫緩放行（Hold）**（待進行中的實機驗證完成，並修正下方必要項目）。

### 具體發現

1. **[中 / 必要修正] [benchmarks/sglang/bench_thor_answers.py](../../benchmarks/sglang/bench_thor_answers.py#L81-L83)**：`ignore_eos=False` 時嚴格要求 `meta["completion_tokens"] == len(ids)`。
   - **觸發**：在 SGLang 1.0.0（Tendem）或任何「將 stop token 計入 `completion_tokens` 但自 `output_ids` 略去」的後端執行完整問答基準。
   - **後果**：拋出 `ValueError` 中斷量測（對比 [benchmarks/sglang/check_thor_capacity.py](../../benchmarks/sglang/check_thor_capacity.py#L81-L83) 已明確容許 `count - len(tokens)` 為 `0` 或 `1`）。
   - **最小修正與測試**：改為檢查 `type(count) is int and count <= limit and count - len(ids) in (0, 1)`，並在 [ax-engine-sglang/tests/test_thor_answers.py](../../ax-engine-sglang/tests/test_thor_answers.py) 補上 `output_ids=[i]`、`completion_tokens=2`、`finish_reason={"type": "stop"}` 案例。

2. **[低 / 後續追蹤] [results/thor_nvfp4_hotpath/REPORT.md](../../results/thor_nvfp4_hotpath/REPORT.md#prefill-graphs-for-short-final-chunks)**：Tendem 17-graph `deterministic` 目前僅有單次冷啟動實測（24/24 片段命中、capture 9.08 s），尚缺多次重啟、完整問答與長時壓力驗證。

### 契約與有效性檢查（未發現其他阻斷缺陷）

- **選項優先序與設定延續**：[benchmarks/sglang/run_qwen4_5090.sh](../../benchmarks/sglang/run_qwen4_5090.sh#L30-L77) 中，`thor-throughput`（預設 4-slot width 6、8-slot width 4，`--width 2..8` 僅覆寫寬度）與 `thor-deterministic`（預設 width 8、可由 `QWEN4_TUNE_WIDTH` 覆寫，並強制重設 `AX_QWEN4_STABLE_HC`、`AX_QSA_SHORT_CONTEXT`、`AX_QSA_STABLE_TOPK` 與拒收 `AX_DFLASH_DRAFT_VOCAB=1` / DeepGEMM）均正確隔離既有環境變數。[benchmarks/sglang/run_tendem_thor.sh](../../benchmarks/sglang/run_tendem_thor.sh#L40-L66) 以 `check_setting` 拒絕衝突設定，17-graph 與 `reserve=512` 僅套用於 `deterministic`，`throughput` 與 `deterministic-unchunked` 契約未變。
- **相等性與預設安全性**：報告明確區分「同機可重複」與「等於 target-only」；`thor-throughput` 的 `--width` 僅影響該顯式呼叫，未改變短串流或 deterministic 預設；17-graph 僅多約 0.11–0.21 s capture，無隱藏成本或不安全預設。
- **EOS 與計時**：兩支客戶端皆在 `idle()` 之間量測並排除 warmup；`check_thor_capacity.py` 的 120 ms 輪詢仍可能漏掉極短滿載峰值。

### 實測證據與推論區分

- **已實測**：兩支啟動器對照、Qwen4 `--width 8` 雙啟動 88 題結果（37.466 / 37.425 s）、Tendem 17-graph 首輪 24/24 片段命中。
- **推論**：`bench_thor_answers.py` 於 SGLang 1.0.0 會因 stop token 計數差異失敗（依 `check_thor_capacity.py` 註解推論）；17-graph 跨重啟與長時穩定性待進行中實測確認。
