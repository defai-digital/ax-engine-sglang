**結論：建議先修正（fix first）**

### 問題列表（依嚴重度排序）

1. **中（Medium）— 空白分隔的無效 `--ax-auto` 參數未被拒絕且遭誤解析**
   - 位置：[auto.py:53-54](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/auto.py#L53-L54)（`take_option`）
   - 具體輸入：`ax-engine-sglang doctor MODEL --ax-auto eagle` 或 `ax-engine-sglang serve --ax-auto eagle MODEL`
   - 錯誤結果：`take_option` 僅在 `tokens[0] in DRAFTERS` 時才消耗下一個 token，因此 `eagle` 會留在 `argv` 中並靜默退回 `dflash2`。前者會讓 `doctor` 將 `eagle` 放進 `unchecked_flags` 後以 exit code 0 通過（應拒絕）；後者會讓 `eagle` 被當成 `model_path` 並報錯找不到 `eagle/config.json`，而非提示 `dflash2 or tendem`。

2. **低（Low）— `--ax-auto` 接受非正數的 `--max-running-requests`**
   - 位置：[auto.py:103-106](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/auto.py#L103-L106)（`expand`）
   - 具體輸入：`ax-engine-sglang doctor MODEL --ax-auto --max-running-requests 0`
   - 錯誤結果：`expand` 未拒絕 `slots <= 0`，並將 `--cuda-graph-max-bs-decode 0` 加入建議啟動參數。

3. **低（Low）— `check_sglang_anchors.py` 遇到非常數 `edits` 會未捕獲例外（推論）**
   - 位置：[check_sglang_anchors.py:258](file:///Volumes/Ext16TR0/code/ax-engine-sglang/scripts/check_sglang_anchors.py#L258)（`Checker.rebuild`）
   - 具體輸入：外掛中若出現 `rebuild_function(..., edits_var)` 且 `edits_var` 非模組層級常數（目前現有外掛檔案未觸發，屬程式碼推論）。
   - 錯誤結果：`literal()` 會直接拋出未捕獲的 `KeyError` 導致腳本崩潰，而非透過 `self.fail` 回報檢查失敗。

### 無法驗證的項目

- 本機無網路連線、無 Linux/NVIDIA GPU 環境，也未安裝 `sglang==1.0.0` 或 PyTorch：
  - 無法對 `sglang==1.0.0` wheel 執行 [check_sglang_anchors.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/scripts/check_sglang_anchors.py)，因此無法確認 [ax_chain.py:610-615](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_chain.py#L610-L615) 的 `ResolvedAttentionBackendStr` / `_build_resolved_backend`、[ax_eagle_sampling.py:34](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_eagle_sampling.py#L34) 的 `_apply_joint_top_k_top_p`，以及 [ci.yml:29](file:///Volumes/Ext16TR0/code/ax-engine-sglang/.github/workflows/ci.yml#L29) / [pypi.yml:35](file:///Volumes/Ext16TR0/code/ax-engine-sglang/.github/workflows/pypi.yml#L35) 的 `torch==2.14.1` 是否與上游相符。
  - 無法實際執行 [install.sh](file:///Volumes/Ext16TR0/code/ax-engine-sglang/scripts/install.sh) 與 [gpu_wheel_smoke.sh](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/gpu_wheel_smoke.sh) / [gpu_wheel_smoke.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/gpu_wheel_smoke.py)。
- 本機測試結果：[test_sglang_anchors.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_sglang_anchors.py)、[test_auto.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_auto.py)、[test_eagle_sampling.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_eagle_sampling.py) 共 14 項測試全數通過；完整套件中 118 項因缺少 PyTorch/CUDA/SGLang 略過，另有 4 項 `sampling_dist_check` 因沙盒禁止本機 socket 連線而失敗。
