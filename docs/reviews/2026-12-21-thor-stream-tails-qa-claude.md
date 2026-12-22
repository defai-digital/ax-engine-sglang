**決定**：採用 off、on、on、off 四次啟動，以每次啟動為判斷單位。目前證據還不足以對旗標加註警告。每個 pass 的 p95 只由 2 筆請求決定，而且先前 4 次啟動的 on 範圍本來就有 449–465 ms。

**最小改動**（兩組用同一個 commit）
- 在 `measure_ids` 的 stream 模式中，把 `group_start=start` 傳給 `stream`（`benchmarks/sglang/bench_tree_core.py:87` 已支援）。
- 在 `bench_thor_sustained.py:142`，每個 pass 另外保存各請求的 `index`、`start_s`、`first_s`、`ttft_s`、`wall_s`、`first_chunk_tokens` 和 `spec_verify_ct`。`pool.map` 已依提交順序回傳結果，所以 prompt 順序靠 `index` 保留，實際進場順序則看 `start_s`。
- 統一使用 `--passes 48`，四次啟動的 `--telemetry` 設定要相同。

**避免量測假象**：TTFT 是第一個非空事件的時間。如果兩組的 `first_chunk_tokens` 分布不同，TTFT 就不能直接比較。另外，telemetry 執行緒會在同一台主機上呼叫 `nvidia-smi`，需要比對慢請求的 `first_s` 是否落在取樣時間附近。

**尾端摘要**（每次啟動 1,152 筆）：列出 p50、p90、p99 和最大值，以及超過預先固定門檻（例如 470 ms）的筆數。再依 prompt index 配對，計算每題的中位數差。

**區分兩種情況**：
- 每題中位數差和 p90 一起上升：每筆請求的延遲整體偏移。
- 只有 p99 和最大值上升，而且慢請求集中在少數 pass、`first_s` 相近：只是偶發事件。

**加註警告的條件**：兩次 on 啟動的 p99 或超標筆數都高於兩次 off 的最大值，或者每題中位數差在兩次 on 啟動都超過 +5 ms。如果只出現在其中一次啟動，就記錄為雜訊，不刪除任何資料。
