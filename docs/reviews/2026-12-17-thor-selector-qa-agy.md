### 總體結論（Verdict）

**未發現阻斷性的實作缺陷（No blocking implementation defect demonstrated）。**
[`ax_dflash_mixed.py`](../../ax-engine-sglang/ax_engine_sglang/ax_dflash_mixed.py#L12-L64) 與 [`config.py`](../../ax-engine-sglang/ax_engine_sglang/config.py#L257-L262)、[`plugin.py`](../../ax-engine-sglang/ax_engine_sglang/plugin.py#L69-L70)、[`compat.py`](../../ax-engine-sglang/ax_engine_sglang/compat.py#L98-L99)、[`defaults.py`](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L834-L846)、[`doctor.py`](../../ax-engine-sglang/ax_engine_sglang/doctor.py#L231-L233) 的啟動閘門一致；同質批次（全 greedy 或全 sampling）直接返回原生結果；`cutoff_verify_lens` 完整傳遞給 `AcceptGreedy.execute`；`torch.argmax` 與原生全 greedy 路徑採用相同的最小索引 tie order；無 host-device 同步且保留 Philox RNG 狀態與 `_draft_probs_buf` 清理。現有缺口皆屬**測試覆蓋與量測檢查的強化項目（可選工作）**。

---

### 發現清單（依嚴重度排序）

1. **[Low / Missing Test] 缺乏透過已安裝套件進入點（`plugin.register()`）與冷啟動 HTTP 的整合驗證**
   - **位置**：[`ax_dflash_mixed.py`](../../ax-engine-sglang/ax_engine_sglang/ax_dflash_mixed.py#L56-L64)、[`plugin.py`](../../ax-engine-sglang/ax_engine_sglang/plugin.py#L59-L87)、[`test_dflash_mixed.py`](../../ax-engine-sglang/tests/test_dflash_mixed.py#L122-L166)
   - **觸發條件**：單元測試僅直接呼叫 `mixed.install()`，裝置測試 [`gpu_dflash_mixed.py`](../../ax-engine-sglang/tests/gpu_dflash_mixed.py#L165) 僅呼叫 `wrap_selector(...)`；[`check_qwen4_mixed.py`](../../benchmarks/sglang/check_qwen4_mixed.py#L69-L70) 在量測前先執行暖機。
   - **後果**：無法在離線或無權重測試中直接排除 `plugin.register()` 掛載順序或冷啟動首批次時的潛在問題。
   - **最小修補／測試**：在 `test_dflash_mixed.py` 新增以 mock SGLang 呼叫 `plugin.register()`（含 `hooks_installed=False` 失敗案例）的測試，並依計畫完成 Thor 上的冷 HTTP 與已安裝套件實機驗證。

2. **[Low / Missing Test] `gpu_dflash_mixed.py` 未覆蓋 `top_k=-1`（untruncated）與 `NaN` logits 情境**
   - **位置**：[`gpu_dflash_mixed.py`](../../ax-engine-sglang/tests/gpu_dflash_mixed.py#L169-L175)、[`ax_dflash_mixed.py`](../../ax-engine-sglang/ax_engine_sglang/ax_dflash_mixed.py#L43)
   - **觸發條件**：裝置測試僅涵蓋 `top_k=20` 與 `top_k=2`，且合成 logits 不含 `NaN`。
   - **後果**：若上層出現 `NaN` logits 或 `top_k=-1, top_p=1` 組合，裝置無權重測試無法捕捉與 `torch.argmax` 的行為差異。
   - **最小修補／測試**：於 `gpu_dflash_mixed.py` 的測試矩陣補上 `top_k=-1` 控制組與含 `NaN` 的列（optional）。

3. **[Low / Measurement Validity] `check_stream_reuse.py` 在 `--require-exact` 下未檢查 `/server_info` 的確定性旗標與 barrier 當下 slot 佔用**
   - **位置**：[`check_stream_reuse.py`](../../benchmarks/sglang/check_stream_reuse.py#L124-L125)、[`check_stream_reuse.py`](../../benchmarks/sglang/check_stream_reuse.py#L153-L156)、[`check_stream_reuse.py`](../../benchmarks/sglang/check_stream_reuse.py#L177-L179)
   - **觸發條件**：`--require-exact` 執行於未開啟 `enable_deterministic_inference` 的伺服器，或 barrier 當下實際併發未滿 `slots`。
   - **後果**：前者會等到比較差異才失敗，後者僅依賴 `active_before_submission` 與 `before_survivor_ended` 間接推斷。
   - **最小修補／測試**：在 `args.require_exact` 時檢查 `info.get("enable_deterministic_inference")` 為 `True`，並可選驗證 `at_barrier["num_running_reqs"] == slots`（optional）。

---

### 檢核項目摘要與剩餘不確定性

- **Cutoff 與 tie order**：`AcceptGreedy.execute` 接收原始 `cutoff_verify_lens` 與 `torch.argmax(next_token_logits, dim=-1)`，[`gpu_dflash_mixed.py`](../../ax-engine-sglang/tests/gpu_dflash_mixed.py#L37-L62) 已以獨立 oracle 驗證超過 `k` 個相同最大值、1-ULP 差異與 `cutoff` 裁切。
- **RNG 與同步**：`ax_dflash_mixed.py` 先執行一次 `original(...)` 後僅執行 GPU kernel，無 `.item()` / `.cpu()` 同步，CUDA Graph 計時（[`graph_times`](../../ax-engine-sglang/tests/gpu_dflash_mixed.py#L65-L84)）交替順序且採專用 stream，量測有效。
- **剩餘不確定性**：實際 Thor 伺服器上的**冷 HTTP 首批次行為**與**已安裝套件端對端掛載**仍在驗證中，本唯讀審查僅能確認本地程式碼與離線／無權重測試邏輯無誤，無法取代實機驗證。
