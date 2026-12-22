- **Verdict：conditional。** 最強理由是 Qwen4 deterministic shortcut 可被繼承環境靜默切換到另一種 greedy tie 規則；此外最終 launcher 實跑尚未完成，現有結果僅支持已測條件下的可重現性。

**觀察到的程式問題**

1. **中：deterministic 模式未隔離 mixed-greedy selector。**
   `benchmarks/sglang/run_qwen4_5090.sh:42` 的 `thor-deterministic` 分支會重設 HC、QSA 並拒絕 draft subset，卻未拒絕或清除 `AX_DFLASH_MIXED_GREEDY=1`。在預設 width 8 下，該繼承值可通過驗證，由 `ax-engine-sglang/ax_engine_sglang/plugin.py:117` 安裝 selector；`ax_dflash_mixed.py:25` 的 `accept()` 接著對混合 batch 改用 `torch.argmax`。觸發條件是帶著此診斷環境變數啟動，並出現含 greedy/sampled rows 及 equal-maxima 的 batch；accepted prefix、bonus 與後續 token IDs 可能不同於已記錄的 deterministic 路線。
   **最小修法：** 像 throughput 分支一樣拒絕非零值。於 `test_qwen4_optuna.py:90` 的 `test_thor_deterministic_launch_keeps_matched_tuning_flags` 加入 inherited-flag rejection；再以一個 equal-maxima mixed batch 比較乾淨啟動與修復後啟動的完整輸出。

**執行期與驗證假設**

最終 launcher 結果仍在進行，因此不能把目前報告視為最終冷啟動驗收。現有 sustained/turnover 檢查預設只保證 serial sentinel、佔用與回收條件；完整並發輸出一致須使用 `--require-exact`，報告有正確區分。

**目前檢查可能漏掉的回歸與預設範圍**

上述 dirty-environment 案例正是目前 launcher 測試漏掉的回歸，應列為新增 gate。

一般預設確實超出已測範圍：`defaults.py:185` 的 `_plan_qwen4_thor()` 套用於所有單卡 SM110、Qwen4 NVFP4 MoE 的 `DFLASH` 啟動，包括非 deterministic 的 CUTLASS 選擇，以及 deterministic 的 FlashInfer／DeepGEMM-off；並未限定已測 checkpoint revision。其他同模型族組態仍需各自冷啟動與輸出回歸，不能由本次 Thor 結果推定。
