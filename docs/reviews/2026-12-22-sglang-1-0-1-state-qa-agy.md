以下為針對 SGLang 1.0.1 移植分支的唯讀評審（依嚴重程度排序）：

### 1. 高嚴重度：樹狀直接 commit 的 conv 視窗讀取錯誤列索引（對應問題 4）
- **位置**：[fc1_fused.py](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L260-L262)、[fc1_fused.py](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L297-L300)、[fc1_fused.py](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L328-L331)（**已在原始碼證實**）
- **觸發條件**：啟用 `AX_GDN_CHAIN_REPLAY=1`（此時 `state.intermediate_ssm is None`）或 `AX_SSM_POSITIONS>0`，且走樹狀直接 commit（尤其開啟 radix cache 時）。
- **可觀察錯誤**：在 [memory_pool.py](../../results/sglang_1_0_1_port/raw/upstream/v101/mem_cache/memory_pool.py#L1188-L1235) 中，`state.conv` 以持久槽位（`size + 1`）索引，而 `state.intermediate_conv_window` 以請求列（`spec_state_size + 1`，即 `inter_indices`）索引。上述三處呼叫 `fused_conv_window_scatter_with_mask` 時第 5 參數 `src_slots` 傳 `None`，導致用 `track_slots`（#L262，verify 從未寫入的新 checkpoint 槽位）或 `slots`（#L300、#L331）去讀 `window`。若 radix cache 開啟使 `slots != inter_indices`，將靜默讀錯請求的 conv 視窗並污染狀態（若槽位號大於 `spec_state_size` 則越界）。
- **最小修正**：傳入 verify 時記錄的請求列索引（`ctx.inter_indices[:bs]` 或 `context().inter_indices`）作為 `fused_conv_window_scatter_with_mask` 第 5 參數。
- **驗證方式**：在開啟 radix cache 與 `AX_GDN_CHAIN_REPLAY=1`（或 `AX_SSM_POSITIONS=8`）下跑樹狀驗證並比對多輪後的 `conv` 狀態與 AR 輸出。

### 2. 中嚴重度：`ax_gdn_recurrent.py` commit 包裝在 `src_indices_raw` 非 `None` 時跳過 `one_row`（對應閱讀順序 4）
- **位置**：[ax_gdn_recurrent.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_recurrent.py#L161-L165)（**推測**，因離線副本無 `hybrid_linear_attn_backend.py`）
- **觸發條件**：`AX_SSM_POSITIONS>0` 搭配 `AX_GDN_RECURRENT_VERIFY=1` 進行單請求驗證，且 SGLang 1.0.1 傳入 `src_indices_raw`。
- **可觀察錯誤**：`scatter_accepted` 僅在 `kwargs.get("src_indices_raw") is None` 時將 `intermediate_ssm` 攤平為 `one_row`；若上游傳入 `src_indices_raw`，將直接在未攤平的 `[layers, rows, POS, ...]` 上索引 `>= POS` 的節點，造成越界或錯讀。
- **最小修正**：當 `last_correct_step_indices.shape[0] == 1` 且 `snapshots is not None` 且 `snapshots.shape[2] < max_step` 時即轉為 `one_row`，並將 `src_indices_raw` 設為全 0。
- **驗證方式**：以 `AX_SSM_POSITIONS=8 AX_GDN_RECURRENT_VERIFY=1` 執行超過 8 節點的樹狀單請求驗證。

### 3. 中嚴重度：預填省略 `output_state_indices` 對保留槽位 0 的影響（對應問題 3）
- **位置**：[ax_gdn_prefill_pool.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_pool.py#L49-L55)、[ax_gdn_prefill_graph.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py#L106-L137)（**已在原始碼證實**）
- **理由是否成立**：成立。在 [gdn_prefill.py](../../results/sglang_1_0_1_port/raw/upstream/v101/flashinfer/gdn_prefill.py#L2223-L2240) 中，傳入 `output_state_indices` 會使 `slot_args=True`，進而強制 `use_cp = False` 關閉 CP 核心。
- **寫入槽位 0 是否影響後續請求**：已配置真實槽位（`>= 1`）的請求不受影響（槽位 0 為 padding 專用，見 [memory_pool.py](../../results/sglang_1_0_1_port/raw/upstream/v101/mem_cache/memory_pool.py#L3495)）。但無 `output_state_indices` 時，`cache_indices.clamp(min=0)` 會把未配置列（`-1`）寫入 `ssm_states[:, 0]`；若後續（或同批內多個）未配置列帶有非空 token，將從非零的髒 `ssm_states[:, 0]` 起算，且同批多列同時 clamp 到 `0` 違反 [gdn_prefill.py](../../results/sglang_1_0_1_port/raw/upstream/v101/flashinfer/gdn_prefill.py#L1723) 的唯一性要求。
- **最小修正**：確保進入 `launch_exact` / `ax_gdn_prefill_pool` 的非空序列皆已配置真實槽位（`>= 1`），或在無效列存在時回退傳入 `output_state_indices`。
- **驗證方式**：構造含未配置列（`-1`）且 `extend_seq_lens > 0` 的批次測試 `ssm_states[:, 0]` 是否污染下一批。

### 4. 低嚴重度：`defaults.py` 移至 `handle_linear_attn_backend` 後 Decode Graph 列表已先生成（對應問題 5）
- **位置**：[defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L1265-L1267)、[defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L1547) 對照 [pipeline.py](../../results/sglang_1_0_1_port/raw/upstream/v101/arg_groups/pipeline.py#L248-L277) 與 [memory_hook.py](../../results/sglang_1_0_1_port/raw/upstream/v101/arg_groups/memory_hook.py#L159-L188)（**已在原始碼證實**）
- **觸發條件**：`FC1_DFLASH_TREE` 未明確指定 `--max-running-requests` 與 decode graph 參數。
- **可觀察錯誤**：`handle_gpu_memory_settings` 在 `handle_linear_attn_backend` 之前執行，此時 `max_running_requests` 仍為 `None`，故已依顯存生成完整的 `cuda_graph_config.decode.bs` 列表；之後 `defaults.py` 僅以 `with_phase(..., max_bs=1)` 更新 `max_bs`，未清除已生成的 `bs` 列表，可能多擷取不必要的 decode graph（顯存與啟動時間浪費）。另確認 `defaults.py` 皆先檢查 `None`/`"auto"`，不會覆蓋使用者明確設定；`linear_attn_prefill_backend` 與 `enable_linear_replayssm_spec` 亦在 `handle_linear_attn_backend` 前寫入，未被後續覆蓋。
- **最小修正**：`declare()` 設 `cuda_graph_max_bs_decode=1` 且使用者未給 `cuda_graph_bs_decode` 時，同步將 `Phase.DECODE` 的 `bs` 設為 `[1]`（或交由 `graph_hook` 處理）。
- **驗證方式**：不帶 `--max-running-requests` 啟動 `FC1_DFLASH_TREE`，檢查 resolved `cuda_graph_config.decode.bs`。

### 已檢查且無問題項目
- **問題 1（[ax_gdn_chain_replay.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_chain_replay.py)）**：`MambaPool.__init__`、`KVCacheConfigurator._handle_max_mamba_cache` 與 `_replay_commit` 皆統一使用持久槽位（`size + 1`，`replayssm_request_ring=False`）及相同的 `fold_record_len` / `raw_gdn_ring_bytes`（**已在原始碼證實**；離線副本無 `gdn_backend.py`，未直接核對 `_replayssm_fold_target_verify` 寫入端）。
- **問題 2（[ax_state_cap.py](../../ax-engine-sglang/ax_engine_sglang/ax_state_cap.py)）**：`_spec_intermediate_bytes` 與 `_handle_max_mamba_cache` 三個分支（指定快取大小、radix cache 關、radix cache 開）的預算皆與 `MambaPool` 實際配置（SSM `positions(width)` + 完整 conv 視窗）一致（**已在原始碼證實**）。
- **閱讀順序 4（[ax_gdn_verify_views.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_views.py)）**：與 [qwen3_5.py](../../results/sglang_1_0_1_port/raw/upstream/v101/models/qwen3_5.py#L1043-L1045) 對接一致（**已在原始碼證實**）。
