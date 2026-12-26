PASS

針對 HEAD `d266f7b` 的目前工作區差異與後續修正已驗證完成，未發現新的具體正確性錯誤。

### 修正驗證摘要

1. **後續修正：`gdn_shape` 與畸形 `layer_types` 處理**
   - [defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L158-L169) 的 `gdn_shape` 在 `layer_types` 非 `list`/`tuple` 時回傳 `None`，有效 `list`/`tuple` 輸入維持原有 `(layers, heads)` 回傳值。
   - [doctor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py#L278-L280) 透過 `target_config_error` 記錄錯誤後，對 `layer_types` 為 `5`、`True`、字串、含非字串元素的 list 或 dict 皆回傳 `status == "unsupported"` 且 `target.qualified_as is None`，不再於 `target_key` / `gdn_shape` 拋出未捕獲例外。
   - `defaults.plan`、`defaults.resolve` 與 [auto.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/auto.py#L132-L134) 的 `expand` 仍分別以 `LaunchConfigError` 與 `AutoLaunchError` 拒絕上述畸形設定。

2. **後續修正：`doctor.parse` CUDA graph batch size 驗證**
   - [doctor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py#L194-L195) 對 `--cuda-graph-bs-decode` 與 `--cuda-graph-bs-prefill` 在等號連接形式（`=0`、`=-1`、`=`）與空白分隔形式（無數值、`0`、`-1`）皆以 argparse 狀態碼 `2` 拒絕。
   - 正整數列表（如 `1 8` 與 `=8`）仍可正確解析且保留 `model_path`。

3. **原有四組修正維持成立**
   - **paired_ci**（[paired_ci.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/paired_ci.py#L90-L98)、[paired_ci.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/paired_ci.py#L138-L139)）：`load_lane` 拒絕布林值、非數值、非有限數、`0` 與負數 `wall_s`；`--resamples < 1` 於載入前以 argparse 錯誤退出。
   - **accept_oracle**（[accept_oracle.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/accept_oracle.py#L73-L76)）：`match_responses` 優先比對完全一致的 `tuple(item[1]) == prefix`，僅在無精確匹配時才退回截斷與缺少最後 bonus 的規則，互為前綴的輸出在兩種順序下皆配對正確。
   - **巢狀設定與量化設定驗證**（[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L119-L155)、[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L365-L389)、[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L998-L1000)）：`text_config`、GDN 頭數／維度、嵌入式與 `hf_quant_config.json` 量化設定的非法值皆被擋下，且合法的 Qwen3.8 / Qwen4 控制組維持原有行為。

---

### 實際執行的測試與重現指令

- `.venv/bin/python -m unittest ax-engine-sglang/tests/test_defaults.py ax-engine-sglang/tests/test_auto.py ax-engine-sglang/tests/test_quality_profile.py ax-engine-sglang/tests/test_benchmark_tools.py`：通過（`Ran 192 tests in 0.757s`，`OK`）。
- `.venv/bin/python benchmarks/sglang/test_paired_ci.py`：通過（`paired_ci tests passed`）。
- `git diff --check d266f7b`：通過（exit code `0`，無格式／空白錯誤）。
- Python 重現驗證（`.venv/bin/python -c ...`）：
  - 驗證 `layer_types` 為 `5`、`True`、`"linear_attention"`、`["linear_attention", 5]`、`{"a": 1}` 時，`gdn_shape`（非 list/tuple 回傳 `None`）、`doctor.diagnose`（回傳 `unsupported` 且 `qualified_as` 為 `None`）、`defaults.plan` / `defaults.resolve`（拋出 `LaunchConfigError`）與 `auto.expand`（拋出 `AutoLaunchError`）；並驗證 tuple `("linear_attention", "full_attention", "linear_attention")` 回傳 `(2, 48)`。
  - 驗證 `doctor.parse` 對 `--cuda-graph-bs-decode` 與 `--cuda-graph-bs-prefill` 的空值、`0`、`-1`、`=0`、`=-1`、`=` 皆拋出 `SystemExit(2)`，而 `["target", flag, "1", "8"]` 與 `["target", flag + "=8"]` 皆正確解析並保留 `model_path == "target"`。
  - 驗證 `accept_oracle.match_responses` 對 `[10, 20]` 與 `[10, 20, 30]` 在兩種字典順序下皆匹配各自精確項目。
