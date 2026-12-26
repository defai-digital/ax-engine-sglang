正在等待完整測試套件與契約檢查完成，完成後將彙整最終驗證結果。
PASS

已完成目前 worktree diff 的唯讀最終驗證，6 項修正與其對應的回歸測試及呼叫端皆正確無誤，未發現新的正確性回歸。

### 修正項目與呼叫端檢查

1. **[paired_speed.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/paired_speed.py#L58-L68)**：透過 `selected(results)` 套用 `--sets` 與 `--conc` 篩選後，以 `if not keys or keys != selected(b): raise SystemExit(...)` 拒絕空選取、互斥或部分重疊的 `(prompt_set, concurrency)` 覆蓋。回歸測試位於 [test_benchmark_tools.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_benchmark_tools.py#L432-L450)。
2. **[ax_verify_attention.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_verify_attention.py#L20-L23)**：`branch_pages` 在 `mask is None` 時改為 `steps = visible.sum(dim=1)`，修正 `size < width`（例如 `size=1, width=8`）產生負長度與遞減 `indptr` 的問題，同時保留 `size >= width` 的輸出；唯一呼叫端位於 [ax_verify_attention.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_verify_attention.py#L86)（CUDA graph capture 傳入 `mask=None`）。回歸測試位於 [test_verify_attention.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_verify_attention.py#L25-L29)。
3. **顯式 `AX_NVFP4_HUMMING=1`（[doctor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py#L275-L281)）**：`diagnose` 在 `AX_NVFP4_HUMMING == "1"` 時以 `util.find_spec("humming")` 檢查可匯入性（並捕捉 `ImportError, ValueError`），缺漏時回報與 [ax_nvfp4_humming.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_nvfp4_humming.py#L136-L138) 一致的 `humming-kernels==0.1.20` 相依錯誤；自動預設路徑 `_humming_by_default` 亦已透過 `humming_available()` 把關。回歸測試為 [test_quality_profile.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_quality_profile.py#L847-L854)。
4. **Release-pinned 功能（[doctor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py#L350-L356)）**：當 `AX_ALLOW_UNTESTED_SGLANG == "1"` 且 `sglang.split("+")[0] != SGLANG_RELEASE` 時，檢查合併後的 `resolved`（含使用者環境變數與 `plan()` 推導出的設定），拒絕 `AX_GDN_CHAIN_REPLAY`、`AX_NVFP4_B12X_DOWN128`、`AX_NVFP4_HUMMING`、`AX_MINIMAX_ATTN_W8A16` 任一為 `"1"` 的啟動。回歸測試為 [test_quality_profile.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_quality_profile.py#L891-L905)。
5. **非物件 JSON（[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1300-L1314)、[doctor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py#L245-L252)）**：`read_json` 與 `diagnose` 內的 `load_object` 邊界均僅接受 `dict`，非字典 JSON（list、str、int 等）會回傳 `None` 並走既有不可讀設定路徑，涵蓋 target、quant、drafter 與 pairing 四種設定檔。回歸測試為 [test_quality_profile.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_quality_profile.py#L856-L867)。
6. **字串 `architectures`（[qualification.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/qualification.py#L75-L80)、[doctor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py#L270-L274)）**：`target_key` 明確排除 `str` 與非 `list`/`tuple` 型別，避免對字串做子字串比對；`doctor.diagnose` 拒絕非 `list` 或含非字串成員的 `architectures`。回歸測試位於 [test_quality_profile.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_quality_profile.py#L52-L53) 與 [test_quality_profile.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_quality_profile.py#L869-L874)。

### 實測驗證結果

- `.venv/bin/python -m unittest ax-engine-sglang/tests/test_quality_profile.py ax-engine-sglang/tests/test_verify_attention.py ax-engine-sglang/tests/test_benchmark_tools.py`：106 項測試全數通過（OK）。
- `.venv/bin/python -m unittest ax-engine-sglang/tests/test_verify_attention.py ax-engine-sglang/tests/test_verify_combine.py ax-engine-sglang/tests/test_nvfp4_parity_rows.py`：24 項測試通過（4 項環境相關略過）。
- `.venv/bin/python benchmarks/sglang/test_paired_ci.py`：通過。
- `.venv/bin/python scripts/check_engine_contracts.py --validate-schema`：通過。
- `.venv/bin/python -m compileall -q ax-engine-sglang/ax_engine_sglang benchmarks/sglang benchmarks/baselines`：通過。
- `git diff --check`：通過。
- 註：完整 `discover -s ax-engine-sglang/tests` 在本機沙盒執行逾時未完成，已取消該背景任務，改以針對性測試套件確認上述所有修改與回歸測試皆通過。
