FAIL

### 已確認的錯誤

1. **畸形非可迭代的 `text_config.layer_types` 會導致 `doctor.diagnose` 拋出未捕獲的 `TypeError` 崩潰**
   - 位置：[defaults.py:161](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L161)（由 [doctor.py:375](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py#L375)、[doctor.py:440](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py#L440) 經 [qualification.py:76](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/qualification.py#L76)、以及 [doctor.py:441](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py#L441) 呼叫）
   - 最小重現：
     ```python
     from ax_engine_sglang import doctor
     target = {"architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": {"layer_types": 123, "linear_num_value_heads": 48}}
     files = {("target", "config.json"): target}
     doctor.diagnose(doctor.parse(["target"]), {}, load=lambda p, n, revision=None: files.get((p, n)), capability=(12, 0), sglang="0.5.23")
     ```
   - 觀察行為 vs. 預期行為：
     - 觀察到：`doctor.diagnose` 在 [doctor.py:276-278](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py#L276-L278) 雖然透過 `target_config_error` 記錄了錯誤，但沒有提前中止或保護後續呼叫，仍於第 375、440、441 行呼叫 `gdn_shape`；而 `gdn_shape` 直接對 `text.get("layer_types") or ()` 進行疊代，對 `123` 或 `True` 等非可迭代值拋出 `TypeError: 'int' object is not iterable`（[test_quality_profile.py:892](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/tests/test_quality_profile.py#L892) 僅測試了可疊代的字串 `"linear_attention"`，因此未觸發此崩潰）。
     - 預期：`doctor.diagnose` 應回傳 `status == "unsupported"` 的報告，且不應拋出未捕獲的 `TypeError`。
   - 最小修復方向：在 [defaults.py:161](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L161) 的 `gdn_shape` 中檢查 `layer_types` 是否為 `(list, tuple)`（若否則回傳 `None`，與 `architecture_names` 的寫法一致），或在 `doctor.diagnose` 已有 `config_error` 時避免呼叫 `gdn_shape` / `target_key`。

---

### 各項修正驗證摘要

1. **`paired_ci.load_lane` 與 `--resamples`（[paired_ci.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/paired_ci.py)、[test_paired_ci.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/test_paired_ci.py)）**
   - 拒絕ケース：`load_lane` 正確拒絕 `bool`、非數值字串、`nan`/`inf`/`-inf`、`0`、負數以及會引發 `OverflowError` 的超大整數 `wall_s`；`--resamples 0` 與負數會在資料載入前觸發 `ap.error("--resamples must be at least 1")`。
   - 接受ケース：正整數與正浮點數 `wall_s` 及正數 `--resamples` 維持原有行為。
2. **`accept_oracle.match_responses`（[accept_oracle.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/accept_oracle.py)、[test_benchmark_tools.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_benchmark_tools.py)）**
   - 優先進行完全精確的 `tuple(item[1]) == prefix` 比對，僅在 `not hits` 時才退回裁切（clipping）與缺少最後 bonus token 的比對；互為前綴的兩個輸出在任一順序下皆可正確配對，重複輸出、合法裁切、分歧輸出與缺失輸出皆維持預期行為。
3. **巢狀 target 設定驗證（[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py)、[auto.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/auto.py)、[doctor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py)、[qualification.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/qualification.py)）**
   - `plan` / `resolve` 正確拋出 `LaunchConfigError`，`--ax-auto` 正確拋出 `AutoLaunchError`，合法的 Qwen3.8 / Qwen4 設定維持原有規劃與資格判定行為；唯 `doctor.diagnose` 存在上述非可迭代 `layer_types` 的 `TypeError` 漏洞。

---

### 實際執行的檢查與重現指令

- `git diff d266f7b --stat` 與 `git diff d266f7b`：通過（exit code 0）。
- `git diff --check d266f7b`：通過（exit code 0，無空白錯誤）。
- `.venv/bin/python benchmarks/sglang/test_paired_ci.py`：通過（輸出 `paired_ci tests passed`，exit code 0）。
- `.venv/bin/python -m unittest ax-engine-sglang/tests/test_defaults.py ax-engine-sglang/tests/test_auto.py ax-engine-sglang/tests/test_quality_profile.py ax-engine-sglang/tests/test_benchmark_tools.py`：通過（`Ran 191 tests in 0.700s`，`OK`）。
- `.venv/bin/python -m unittest discover -s ax-engine-sglang/tests && .venv/bin/python -m unittest benchmarks/sglang/test_paired_ci.py`：於背景執行超過 50 秒未完成，確認聚焦測試與重現結果後已取消該背景任務，未等待完整 `discover` 結束。
- 錯誤重現指令（exit code 1，拋出 `TypeError: 'int' object is not iterable`）：
  ```bash
  .venv/bin/python -c '
  import sys; sys.path.insert(0, "ax-engine-sglang")
  from ax_engine_sglang import doctor
  target = {"architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": {"layer_types": 123, "linear_num_value_heads": 48}}
  files = {("target", "config.json"): target}
  print(doctor.diagnose(doctor.parse(["target"]), {}, load=lambda p, n, revision=None: files.get((p, n)), capability=(12, 0), sglang="0.5.23"))
  '
  ```
