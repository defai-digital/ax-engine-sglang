以下為針對 `ccc5db3` 後本地變更的唯讀審查結論：

### 1. 確定性啟動（Deterministic startup）：**通過，無阻塞問題**
- **時序與邏輯**：根據提供的 SGLang `0.5.24.dev1+gcd1dc28` 管線順序（`pipeline.py` 第 219 行圖配置 → 272 行確定性推論讀取 `resolving_view(server_args)` → 274 行注意力相容性），[defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py) 的 `install()` 將 `graph_hook` 掛載於 `handle_cuda_graph_config`，在 272 行之前透過 `resolve()` 與 `_plan_qwen4_thor()` 宣告 `attention_backend="flashinfer"`、`moe_runner_backend="flashinfer_cutlass"` 並設定 `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0`。
- **證據**：[test_quality_profile.py](../../ax-engine-sglang/tests/test_quality_profile.py) 與 [test_defaults.py](../../ax-engine-sglang/tests/test_defaults.py) 覆蓋了早期宣告與顯式覆寫保留；實機 6 次冷啟動（寬度 4, 8, 6, 6, 8, 4）皆在省略覆寫下成功啟動並完全重現（[determinism.json](../../docs/reports/data/2026-12-17-thor-nvfp4/determinism.json)）。
- **假設性邊界（非阻塞）**：若在 SM110 Qwen4 上不使用 `DFLASH`（例如純 AR）並開啟 `--enable-deterministic-inference`，`plan()` 不會進入 `_plan_qwen4_thor()`；此為現行僅針對 `DFLASH` 的設計邊界。

### 2. 啟動腳本（Launcher）：**靜態邏輯通過，待補實機 smoke**
- [run_qwen4_5090.sh](../../benchmarks/sglang/run_qwen4_5090.sh) 的 `thor-deterministic` 路由將 `QWEN4_BENCH_PROFILE` 鎖定為 `thor`（預設寬度 8、`bounded` prefill、關閉 `AX_QSA_SHORT_CONTEXT`），轉入 `ax-tune` 並附加 `--enable-deterministic-inference`，且不傳遞 `--attention-backend` 與 `--moe-runner-backend`，與實測的確定性配置一致。
- [test_qwen4_optuna.py](../../ax-engine-sglang/tests/test_qwen4_optuna.py) 的 `test_thor_deterministic_launch_keeps_matched_tuning_flags` 已驗證寬度 4/6/8 的參數輸出與錯誤輸入（非 `thor` profile、寬度 0）拒絕。僅該捷徑路由的獨立實機 smoke 尚未完成，程式碼層無阻塞問題。

### 3. 取消機制（Cancellation）：**通過，無阻塞問題**
- [stress_multiuser.py](../../benchmarks/sglang/stress_multiuser.py) 的 `--abort-after-first-chunk` 透過 `cancel_live_stream()` 等待首個非空 token chunk 後送出 `/abort_request`，強制驗證累積 token IDs、`finish_reason == "abort"` 與 `[DONE]` 結尾，補齊了原先隨機延遲模式（如 `tck8` 37 送出 / 36 中止）無法區分請求自然結束的缺口。
- [test_qa_tools.py](../../ax-engine-sglang/tests/test_qa_tools.py) 覆蓋了正常排空與異常（提早結束、未中止、未完整結束）情境；[checks.json](../../docs/reports/data/2026-12-17-thor-nvfp4/checks.json) 顯示兩台主機實測皆通過（Qwen4 `qstrict` 178/178、Tendem `tstrict2` 167/167，0 錯誤，資源歸零且參考輸出一致）。

### 4. 報告指定章節核對
核對 [REPORT.md](../../results/thor_nvfp4_hotpath/REPORT.md) 的 Deterministic inference（408 後續回應與各寬度吞吐量）、Projection and fallback checks（2,163,365,120 個保留值與計數）、Tree temperature（1,446 回合模擬與 1.55 預設保留）及 Cancellation and state reuse（`tck8`、`qstrict`、`tstrict2` 數據）與對應 JSON 紀錄（[determinism.json](../../docs/reports/data/2026-12-17-thor-nvfp4/determinism.json)、[draft-graphs.json](../../docs/reports/data/2026-12-17-thor-nvfp4/draft-graphs.json)、[checks.json](../../docs/reports/data/2026-12-17-thor-nvfp4/checks.json)），未發現不實陳述；亦無未解決的發布阻塞項。
