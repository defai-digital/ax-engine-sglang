這份未提交的 diff 整體正確且可安全提交，**沒有發現會阻擋 commit 的問題**。

測試驗證說明：在本機 CPU 沙盒環境執行 `python3 -m unittest ax-engine-sglang/tests/test_defaults.py ax-engine-sglang/tests/test_quality_profile.py` 共 **100 項全部通過**；執行完整 `discover` 時，其餘 503 項通過、64 項略過，另有 4 項因沙盒禁止綁定本機 HTTP port（`PermissionError: [Errno 1] Operation not permitted`）而失敗，與本次 diff 無關。

以下依序回覆問題 A–F：

---

### A. `_plan_qwen4_width` 控制流與回傳語意
- **控制流正確，無錯誤預設或遺失原有預設**：在 [`_plan_qwen4_width`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L159-L207) 中，非單卡 SM120 / NVFP4 MoE / DFlash2 仍提前回傳 `None`。進入函式主體後：
  - 若使用者未指定寬度旗標，且 drafter 寬度為 8、`max_running_requests` 為 4 或 8 時，會寫入 `speculative_dflash_block_size = 4` 並將 `resolved` 設為 `4`；其餘未指定寬度的情況（例如 `max_running_requests` 為 `16`/`None` 或 drafter 寬度非 8）`resolved` 保持為 `None`。
  - 若使用者已明確指定寬度旗標，`resolved` 依 `width in (4, 8)` 決定為 `4`、`8` 或 `None`。
  - 這與 [`plan()`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L807-L808) 中 `if _plan_qwen4_width(...) in (4, 8): _plan_dflash_admission(...)` 的條件完全相容（且 `_plan_dflash_admission` 本身也只在 `max_running_requests == 8` 時生效），與既有及新增測試一致。
- **Prefill graph buckets 解耦**：`cuda_graph_backend_prefill = "breakable"` 與 `cuda_graph_bs_prefill = [32, 64, 128, 256]` 現在對所有通過前置條件的單卡 SM120 Qwen4 DFlash2 啟動生效（除非使用者明確設定 prefill graph 相關旗標或 `disable_cuda_graph` / `disable_prefill_cuda_graph`），不再因指定寬度或 slot 數非 4/8 而遺失。

---

### B. `_verify_qwen4_prefill` 探針設計與誤報風險
- **對 SGLang 0.5.23 物件的相容性**：[`_verify_qwen4_prefill`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1175-L1195) 同時支援 `Mapping` 與屬性存取（`getattr(config, "prefill", None)` / `getattr(prefill, "bs", None)`），與 [`install()`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1225-L1233) 及 [`_decode_graph_part`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/config.py#L418-L430) 中對 SGLang `CudaGraphConfig` 結構的假設一致；且以 `list(sizes) != list(expected)` 比較，可相容 `list` 或 `tuple`。
- **嚴重度與掛載點**：在 `handle_moe_kernel_config`（緊接在 `handle_cuda_graph_config` 之後的第一個 late hook）執行一次並立即清除 `_ax_qwen4_prefill_check = None`，且外層有 `except Exception: return` 保護與僅輸出 `WARNING` 至 `stderr`，不會阻斷任何正常啟動。
- **合法啟動是否可能誤報**：
  - `parity` 與 `AX_GDN_CHAIN_REPLAY=1` 分支及已有明確 prefill graph 設定的啟動，在 [`graph_hook`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1262-L1269) 就不會寫入 `_ax_qwen4_prefill_check`，因此不會觸發。
  - 宣告的 `[32, 64, 128, 256]` 本身已遞增排序且無重複；唯一可能發出 `WARNING` 的情況是 SGLang 因其他參數（例如較小的 `chunked_prefill_size` 或 max context）裁切或增補了 `prefill.bs`，而由於僅為 warning，不會影響啟動，反而能提示實際捕獲的 bucket 與預設不同。

---

### C. `resolve()` 標記移動與 `graph_hook` 的 `on_env_change`
- 在 [`resolve()`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1134-L1137) 中將 `server_args._ax_defaults_resolved = True` 移到 `plan()`、`environ` 寫入、`declare()`、`on_env_change()` 與 `describe()` 之後：
  - 若 `load()` 或 `plan()` 拋出例外（例如 `LaunchConfigError`），尚未執行任何副作用，呼叫端捕捉錯誤後重用同一個 `server_args` 時能正確重新規劃。
  - 在正常無例外的流程中，標記仍會在第一次完成後設為 `True`，不會重複執行 `plan()`、環境變數寫入、`describe()` 輸出或 `declare()`。
- [`graph_hook`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1265-L1266) 傳入 `on_env_change=get_config.cache_clear` 與 `hook()` 一致，可確保即使未來 Qwen4 DFlash 計畫寫入環境變數，快取也不會過期。

---

### D. `_plan_btree_nodes` 的結構化 decode guard 與 `doctor` / `config` 一致性
- [`_plan_btree_nodes`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L629-L640) 正確處理 `cuda_graph_config` 為 `Mapping` 時的 `decode.bs` 與 `decode.max_bs`，並以扁平旗標（`cuda_graph_bs_decode`、`cuda_graph_max_bs_decode`）優先，符合新增測試 [`test_defaults.py`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_defaults.py#L822-L834) 的 `flat_wins` 斷言。
- **非阻擋性差異備註**：相較之下，[`config.py::_decode_graph_part` / `_decode_graph_bounds`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/config.py#L418-L458)（以及 `doctor` 的規則測試）有三點不同：
  1. `config.py` 同時支援 JSON `str` 及具 `.decode` 屬性的物件（例如 `SimpleNamespace` 或 SGLang 建構後的 `CudaGraphConfig`），而 `_plan_btree_nodes` 僅檢查 `isinstance(graph, Mapping)`。
  2. 當扁平旗標與 `cuda_graph_config` 同時存在時，`config.py` 讓 `cuda_graph_config` 覆寫扁平旗標，而 `_plan_btree_nodes` 則是扁平旗標優先。
  - 在實際 CLI 啟動時通常只會擇一傳入（且 `graph_hook` / `hook` 階段 `server_args.cuda_graph_config` 多為 `dict` 或 `None`），因此不構成提交阻礙，但值得留意兩處解析規則未完全對齊。

---

### E. `qsa_short_context.py` 拆分的 guard 與熱路徑成本
- 在 [`qsa_short_context.py`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/qsa_short_context.py#L23-L45) 中：
  - **`row_width=0`**：`unsupported` 為 `False` 且 `0 < row_width <= self.token_topk` 為 `False`，會正確輸出 `stays on the native path: physical request table row_width=0, token_topk=...` 並走原生路徑。
  - **`unsupported` 但 `row_width` 符合（含 batch-invariant mode）**：`if unsupported or ...` 為 `True`，但 `if not unsupported and not announced["native"]` 為 `False`，因此不會誤報「因 `row_width` 超出而走原生路徑」，也不會誤報 `active`，直接靜默退回原生路徑。
  - **熱路徑成本**：在符合條件的路徑上僅增加一個區域布林變數 `unsupported` 與一次 `if not announced["active"]` 的 dict 查詢（第一次 forward 後即為 `True`，無 I/O、無額外 tensor 或 CUDA 操作），成本可忽略。

---

### F. 是否應阻擋 commit
- **無阻擋項目**。所有程式碼修改（[`defaults.py`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py)、[`qsa_short_context.py`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/qsa_short_context.py)、[`run_qwen4_5090.sh`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/run_qwen4_5090.sh#L73)）、測試（[`test_defaults.py`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_defaults.py)、[`test_quality_profile.py`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_quality_profile.py)）及文件勘誤（[`README.md`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/README.md#L71-L73)、[`REPORT.md`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/sm120_qwen4_launch_defaults/REPORT.md#L79-L90)）均與設計意圖一致且通過相關單元測試。
