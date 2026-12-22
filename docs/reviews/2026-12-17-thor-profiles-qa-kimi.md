**建議提供捷徑，但等進行中的品質與取消測試通過後再列為推薦。** 文件 recipe 仍容易受殘留環境影響，無法提供可重現的一鍵操作。

- 在 `benchmarks/sglang/run_qwen4_5090.sh` 增加 `thor-throughput [4|8]`，內部沿用 `ax-tune`：bounded prefill、Triton draft attention、stable HC、short-context QSA、draft vocabulary subset；四槽固定 width 6，八槽固定 width 4，並沿用八槽的 16,384 KV、immediate admission 與 decode graphs。
- 捷徑應覆寫所有 recipe 變數，包括 inherited width，並清成 `AX_QSA_STABLE_TOPK=0`。C1 調寬留給 `QWEN4_TUNE_WIDTH=8 ... ax-tune`；報告已顯示最佳 width 隨並發數改變，不宜讓捷徑暗中繼承。文件須明載 fast path 會改變輸出，subset 僅用於 eligible prompts，其他情況回退 full head。自動 plugin 與 `thor-deterministic` 不需連動。

**GEMM 審查**

靜態證據顯示 `defaults.py:_plan_thor_invariant_mm` 透過 `Plan.default_env` 只在變數未設或為空時設 `0`；使用者明確設定 `1` 仍優先。27B 路徑由 `plan` 以單卡 SM110、deterministic／on-policy、lattice tree 及 `_thor_tree_pair` 限定為 dense NVFP4＋DFlash2；Qwen4 則由 `_plan_qwen4_thor` 限定。非確定性 throughput 不會被改變，也不影響 FP4 GEMM 選擇。

驗證盲點是 `run_tendem_thor.sh` 的 deterministic profile 自行匯出 `0`，因此不能證明自動 plugin guard 有效。另一個待證實風險是 tree 的環境值到後段 `resolve()` 才寫入；現有測試未涵蓋 SGLang 實際讀取時機。

**具體回歸檢查**：在乾淨環境直接用一般 CLI、明確 Triton attention、unset GEMM 變數啟動，要求 M=256／N=96／K=5120 warmup 成功，再跑 holdout 重複輸出及取消測試。另以 `test_qwen4_optuna.py` 比較捷徑與完整 recipe 的 argv/env，並確認 dirty environment 及 deterministic golden 不變。

若乾淨啟動仍失敗，就不能接受此 guard；若 holdout 無增益、accuracy/cancellation 退步，應撤下捷徑或 subset、重選 width。27B AR／chain 目前未涵蓋；只有取得同樣失敗證據後才應擴大範圍。
