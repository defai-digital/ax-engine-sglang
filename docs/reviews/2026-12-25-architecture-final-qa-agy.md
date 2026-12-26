PASS

本次只讀覆核確認 [defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py)、[doctor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py)、[auto.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/auto.py)、[qualification.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/qualification.py) 與整體工作區 diff 皆無剩餘正確性回歸，Grok 先前回報的 `architectures` 非字串成員崩潰問題已完全解決。

## Follow-up 修正核對結果

- **`architecture_names` 與呼叫點防護**：[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L138-L142) 新增的 `architecture_names(config)` 僅在 `architectures` 為 `list` 或 `tuple` 且所有元素皆為 `str` 時回傳原序列，否則回傳 `()`；`is_qwen4_exp`、`is_qwen4`、`drafter_kind`、`_plan_gdn_chain_replay`、`_thor_tree_pair`、[auto.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/auto.py#L91) 的 `drafter_for` 以及 [qualification.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/qualification.py#L75) 的 `target_key` 均已改用 `architecture_names`。
- **Target 與 Drafter 驗證**：[doctor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py#L270-L275) 會在規劃前同時檢查 target 與 drafter 的 `architectures`，非 `list` 或含非 `str` 成員時記錄 `invalid architectures: expected a list of strings`。
- **實測非字串成員與合法設定**：
  - Target `architectures` 為 `"Qwen3_5ForConditionalGeneration"`、`[1]`、`[None]`、`["Qwen3_5ForConditionalGeneration", 1]`、`123`、`{"a": "b"}` 時，`doctor.diagnose` 均回傳 `status="unsupported"`、`target.qualified_as=None` 且 `errors` 含 `invalid architectures`（無例外拋出）；`architecture_names` 回傳 `()`、`is_qwen4_exp` 與 `is_qwen4` 為 `False`、`target_key` 為 `None`，`auto.drafter_for` 拋出 `AutoLaunchError`。
  - Drafter `architectures` 為 `"DFlash2ForCausalLM"`、`[1]`、`[None]`、`["DFlash2ForCausalLM", 1]` 時，`doctor.diagnose` 均回傳 `status="unsupported"`、`drafter.kind=None` 且 `errors` 含 `invalid architectures`；`drafter_kind` 回傳 `None`。
  - 合法設定（target `["Qwen3_5ForConditionalGeneration"]` 搭配 drafter `["DFlash2ForCausalLM"]`）仍回傳 `status="supported"`、`target.qualified_as="qwen3.8-27b-nvfp4"`、`drafter.kind="dflash2"`；`["Qwen4ExpForCausalLM"]`、`["Qwen4MoeForConditionalGeneration"]`、`["DFlashForCausalLM"]` 與 `auto.drafter_for` 亦維持原有行為。

## 同 diff 其餘修正核對結果

- [paired_speed.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/paired_speed.py#L58-L67)：先套用 `--sets` / `--conc` 篩選，空集合或雙邊覆蓋不一致時以 `SystemExit` 拒絕，覆蓋一致時照常比較。
- [ax_verify_attention.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_verify_attention.py#L20-L23)：無 mask 時改用 `steps = visible.sum(dim=1)`，避免 `size < width` 產生負數長度與遞減 `indptr`。
- [doctor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/doctor.py#L245-L252)、[L276-L282](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/doctor.py#L276-L282)、[L352-L357](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/doctor.py#L352-L357) 與 [defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/defaults.py#L1314-L1318)：`read_json` 與 `load_object` 僅接受 `dict`；明確啟用 `AX_NVFP4_HUMMING=1` 且找不到 `humming` 時回報 `humming-kernels==0.1.20` 錯誤；`AX_ALLOW_UNTESTED_SGLANG=1` 且版本非 `1.0.1` 時拒絕四個綁定版本的 feature。

## 本次已執行驗證

- `.venv/bin/python -m unittest ax-engine-sglang/tests/test_quality_profile.py ax-engine-sglang/tests/test_auto.py ax-engine-sglang/tests/test_benchmark_tools.py ax-engine-sglang/tests/test_verify_attention.py`：118 項測試全數通過（OK）。
- `.venv/bin/python benchmarks/sglang/test_paired_ci.py`：通過。
- `.venv/bin/python scripts/check_engine_contracts.py --validate-schema`：通過。
- `.venv/bin/python -m compileall -q ax-engine-sglang/ax_engine_sglang benchmarks/sglang benchmarks/baselines` 與 `git diff --check`：通過。
- 針對 target/drafter 非字串 `architectures` 與合法設定的 Python 直接驗證腳本：通過（`ALL_ARCH_CHECKS_PASSED`）。（完整 961 項測試套件未等待至結束，已於取得上述目標測試結果後取消。）
