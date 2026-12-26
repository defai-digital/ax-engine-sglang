PASS

已依序檢視本輪修正後的檔案與對應測試，未發現未解決或新引入的正確性問題：

1. **`--ax-auto` 參數正規化**（[auto.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/auto.py#L48-L83)、[test_auto.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_auto.py#L81-L92)）：
   `take_option` 在處理完 `--ax-auto`（不論分離式 `--ax-auto tendem` 或等號式 `--ax-auto=tendem`）後，會統一執行後續 token 的後處理：若尚未提供目標模型，將緊隨的 bare token 移至 `argv` 最前面；若已透過位置參數或 `--model-path` 提供相同模型，則移除重複的目標名稱。無效 family（如 `MODEL --ax-auto eagle`）仍會拋出 `AutoLaunchError`。

2. **Oracle 比對與截斷處理**（[accept_oracle.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/accept_oracle.py#L63-L81)、[test_benchmark_tools.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_benchmark_tools.py#L547-L554)）：
   `match_responses` 已恢復支援 EOS/token budget 截斷與缺少最後一個 bonus token 兩種方向的前綴比對，並補上說明註解；`test_oracle_accepts_output_clipping_but_rejects_a_divergent_dump` 已涵蓋合法截斷通過、分歧 dump 失敗的案例。

3. **無交集 lane 的處理**（[paired_ci.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/paired_ci.py#L166-L168)、[test_paired_ci.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/test_paired_ci.py#L71-L76)）：
   `main` 在計算出 `common` 後立即檢查 `if not common: raise SystemExit("lanes have no prompts in common")`，即使帶入 `--allow-subset --allow-unequal-repeats` 也不會輸出空的成功報告。

4. **Stable HC 與 MTP3 相容性及 `AX_AUTO_DEFAULTS=0` 驗證**（[config.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/config.py#L253-L255)、[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L959-L962)、[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1362-L1371)、[test_defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_defaults.py)、[test_maintenance.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_maintenance.py#L67-L69)）：
   `resolve` 在 `AX_AUTO_DEFAULTS=0` 且 `AX_QWEN4_STABLE_HC=1` 時不會提早返回，仍會進入 `plan` 驗證硬體／參數條件；`PluginConfig.validate` 與 `defaults.plan` 皆會在 `AX_QWEN4_MTP3=1` 搭配 `AX_QWEN4_STABLE_HC=1` 時拒絕啟動。

5. **CUDA Graph 擷取邊界條件**（[ax_chain.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_chain.py#L415-L447)、[ax_chain.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_chain.py#L515-L535)、[test_maintenance.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_maintenance.py#L659-L677)）：
   `_check_single_graph` 在 `runner.capture_bs` 過濾後為空時會明確回報缺少 batch size 1 的 `RuntimeError`；在 `_install_main_only` 與 `_install_graphs` 的 `finally` 區塊均檢查 `self.capture_bs` 非空才呼叫 `max(self.capture_bs)`，避免關閉 tree 時未使用到的 main runner 因 `capture_bs` 為空而觸發 `max([])`，同時仍會呼叫 `original_capture(self)`。
