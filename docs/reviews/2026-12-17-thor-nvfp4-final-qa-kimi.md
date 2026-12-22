1. **高嚴重度、已確認：Qwen4 deterministic 的 FlashInfer 預設介入太晚。**
   `ax-engine-sglang/ax_engine_sglang/defaults.py:173` 的 `_plan_qwen4_thor()` 雖會選 FlashInfer，但 `resolve_attention()` 在 `defaults.py:1259` 只處理 Tendem tree，並於 `defaults.py:1276` 過濾其他選項。 reachable trigger 是 SM110、Qwen4 DFLASH、`--enable-deterministic-inference` 且未明指定 attention backend：SGLang 先解析成 FA3，後續 planner 因 backend 已非 `None` 而保留 FA3，重現已知啟動失敗，DeepGEMM 修正來不及生效。
   **最小修正／測試：**讓早期 hook 接受 Qwen4 deterministic 的計畫並宣告 FlashInfer；新增 early→late resolution 測試，同時確認顯式 FA3／Triton 及其他 profile 不變。現有 `test_defaults.py:189` 只測純 `plan()`，覆蓋不到此順序。

**Ship 建議**

- **Qwen4 自動 deterministic：Hold**，修正後再跑真實 server 的 C1/C4 與較大 prompt 集。
- **Qwen4 顯式 deterministic：實驗性 ship**，限 `--attention-backend flashinfer` 且 `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0`；目前證據僅八題、各兩次。
- **Qwen4 一般 native DFLASH：Ship**。CUTLASS 預設保留顯式覆寫；draft-vocab 與 QSA 維持 opt-in。1,024-row view 的 ID 映射、full-head fallback、storage 檢查及 graph-key 選擇未見確認缺陷。
- **Tendem：Ship 預設 live-buffer 路線；fused search 維持 opt-in、預設關閉。** 未見 steady-state replay 新增裝置同步或 reachable silent wrong result；fused search 也尚無端對端提速證據。

本次僅靜態檢查，未執行測試。
