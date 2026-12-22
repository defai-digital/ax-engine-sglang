**建議：Hold 整體發布；Qwen4 的 `--width` 參數可獨立放行。**

**發布前必須處理**

- **中—17-graph 預設的驗證不足**：`benchmarks/sglang/run_tendem_thor.sh:48-56`、`results/thor_nvfp4_hotpath/REPORT.md:2611-2627`。新預設同時影響四、八槽，但 fragment 實測只有八槽、一次 17-graph 冷啟動。雖然 24/24 fragment 命中、輸出與 13-graph 相同，尚不足以支持 deterministic 預設的重啟與負載契約。最小補驗：兩種槽數各至少再次冷啟動，完成 normal-EOS 問題、混合流量、滿載 occupancy／無 retraction 及 sustained 測試，並比對完整 token IDs。

- **低—合法 EOS 回覆可能被客戶端拒絕**：`benchmarks/sglang/bench_thor_answers.py:73-83`。當 runtime 將停止 token 計入 `completion_tokens`、卻自 `output_ids` 省略時，嚴格相等檢查會拋出 `ValueError`，使整次 EOS 測量失敗。容量客戶端已明確允許此情況：`benchmarks/sglang/check_thor_capacity.py:81-84`。這是程式路徑推論，現有收據未顯示曾觸發。最小修法：對 `finish=="stop"` 允許計數差 0 或 1；在 `ax-engine-sglang/tests/test_thor_answers.py:156-168` 增加省略停止 token 的案例。

**已量測證據**

- 2-token graph 補上長度一的 fragment；17 graphs 的 capture 為 9.08 秒，16 graphs 為 8.87–8.97 秒，新增成本有限。
- Qwen4 八槽 width 8 的 refill 為 37.45 秒、width 4 為 46.14 秒，但少生成 5.1% tokens，且僅 11/88 完整回覆符合 target-only；應以 questions/min 解讀，不能宣稱純解碼加速或輸出等價。

**程式檢查與後續**

`run_qwen4_5090.sh:30-45,64-69` 的明確 width 優先於繼承值，短串流預設仍為 6/4，deterministic 預設仍為 8；Tendem chunked 為 17 graphs、unchunked 維持 13 graphs。未發現選項優先序或容量 gate 的其他缺陷。後續仍需更廣提示集的品質與持續負載證據。
