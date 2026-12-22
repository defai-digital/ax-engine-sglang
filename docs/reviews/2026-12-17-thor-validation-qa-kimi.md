**總結：未發現已證實的 release blocker。**

- **Deterministic startup：通過，已有實機證據。** `install()` 的 `graph_hook` 在 graph configuration 階段呼叫 `resolve()`；`_plan_qwen4_thor` 因而於 runtime 第 272 行 deterministic handler 前宣告 FlashInfer，並設定 DeepGEMM 環境變數（`ax-engine-sglang/ax_engine_sglang/defaults.py:163`, `defaults.py:1380`）。handler 使用的 `resolving_view(server_args)` 會看到這些宣告。先後順序疑慮已排除。六次無三項顯式 override 的啟動均成功；記錄支持 408 個後續回應跨重啟、並發數與寬度全部一致。

- **Launcher：靜態檢查通過；獨立 smoke 仍是驗證缺口。** `thor-deterministic` 正確轉成 Thor `ax-tune`，預設 width 8、bounded prefill，僅增加 `--enable-deterministic-inference`（`benchmarks/sglang/run_qwen4_5090.sh:12`）。`test_thor_deterministic_launch_keeps_matched_tuning_flags` 覆蓋 width 4/6/8 的旗標等價及錯誤輸入。未見觸發失敗的程式路徑；六次實機啟動證明其配置，但尚未證明此捷徑本身。最小收尾驗證是以該 route 冷啟動一次，檢查 `/ready`、`/server_info` 的 backend／寬度與解析記錄中的 DeepGEMM=0，再完成一個生成請求。

- **Cancellation：通過，已有雙目標實機證據。** `cancel_live_stream` 等到首個非空 chunk 後取消同一 RID一次，並驗證累積 token IDs、最終 `abort` 及 `[DONE]`；每個被選中的 live request 未滿足條件都會記錄錯誤（`benchmarks/sglang/stress_multiuser.py:72`）。178/178 與 167/167、零錯誤及狀態回收記錄相符。既有 delayed gate 的 37 sent／36 abort 仍只代表競態未解釋，報告已正確保留此限制，不構成新故障證據。

指定報告段落未發現錯誤陳述：projection 的 2,079 replays、2,163,365,120 retained values、232,720 selected scores 與 89 cases 均可由 JSON 加總重現；tree-temperature 的模擬限制與輸出差異陳述也與記錄一致。
