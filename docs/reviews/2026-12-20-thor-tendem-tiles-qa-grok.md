**裁決：暫緩出貨。** Qwen4 day-0 與 Tendem 1.0.0 旗標、形狀與 SGLang 版本已分開；8／16／32 寬度在 `plan()` 於 TreeSpec 改寫之前檢查。5964 次動態比對與 16 個孤立 kernel 不能當 HTTP 證據。決策要求重複冷啟動的完整 greedy 回覆。

### 1. 啟動生命週期：`FALLBACK_VARIANT` 未在 Python 前釘死
**位置：** `run_tendem_thor.sh`；`defaults._plan_thor_bf16_tiles`；`ax_thor_bf16._check_backend`

Launcher 只在行程啟動前匯出 `…_MM_DEEPGEMM=0`。`gpu_thor_bf16.py` 在 import ops 前把 DEEPGEMM 與 `FALLBACK_VARIANT` 都設為 0。`_check_backend` 在 `getattr(..., True)` 為真時於 `load_model` 失敗，此時 `plan()` 已通過。

**重現：** 對照三處；對 `ops` 去掉該屬性或設 True 跑 `test_source_pin_and_install_rollback`。最小修正：與 DEEPGEMM 一樣在 shell 匯出並 `default_env` 為 0。

### 2. Graph 未覆蓋非對齊／非 dense
**位置：** `gpu_thor_bf16.check_shape`；`ax_thor_bf16._choose_config`

Graph 只在 16-byte 連續緩衝上選 tile 並凍結 kernel。`(pad, off)` 只走 eager，預期退回 STOCK。

**重現：** 把 layout fallback 放進 capture／replay；字不一致或 replay 仍用私有 tile 就撤該形狀。

### 3. 一般啟動寬於文件中的 chunked `deterministic`
**位置：** `defaults._plan_thor_bf16_tiles`；`config.PluginConfig.validate`；`plugin._install_fixes`

Shell 只允許 `1:deterministic`。`plan()`／`validate` 不查 page／chunk；flag 在 `plan()` 前就 `install(tendem=True)`。pairing=16 未讀，只要求 checkpoint `block_size==8` 與 CLI 16。

**重現：** 一般 serve 或 `deterministic-unchunked` 加 flag；`plan(..., pairing=PAIRING)` 且 CLI tokens 為 None。最小修正：把 page=64、chunk=1024、pairing 16 納入守衛，或文件寫明僅 dedicated launcher。

**出貨證據（負載再變也一樣）：** 同一指令 flag `0/1/1/0`，slot 4／8，C1／C4／C8，完整 token hash、TTFT、tok/s 對重啟雜訊；已安裝 1.0.0 wheel；Triton cache 冷／熱；log 有 `selected tendem_tiles`。禁止用孤立 kernel 時間外推。

**殘餘：** HTTP／wheel／cache 仍在跑；5964 次比對不在 checkout。假設：serving graph 工作區皆對齊則 (2) 不發作。
