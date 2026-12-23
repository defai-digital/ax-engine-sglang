- **高（已在原始碼證實）— `TreeSpec.create_future_map` 錯委派給 `DFLASH`**
  - **位置**：[plugin.py](../../ax-engine-sglang/ax_engine_sglang/plugin.py#L55-L61)（對照 [spec_info.py](../../results/sglang_1_0_1_port/raw/upstream/v101/speculative/spec_info.py#L236-L252)、[spec_registry.py](../../results/sglang_1_0_1_port/raw/upstream/v101/speculative/spec_registry.py#L165-L177)）
  - **觸發**：啟用 overlap 排程，[scheduler.py](../../results/sglang_1_0_1_port/raw/upstream/v101/managers/scheduler.py#L2025) 呼叫 `create_future_map`。
  - **錯誤**：委派迴圈覆寫了 `CustomSpecAlgo.create_future_map`，傳給 `FutureMap` 的 `self` 變成 `SpeculativeAlgorithm.DFLASH` 而非 `TreeSpec`，不會報錯但失去演算法身分。
  - **修正**：在 `plugin.py:57` 排除名單加入 `'create_future_map'`。
  - **驗證**：啟動 overlap 後檢查 `scheduler.future_map.spec_algorithm` 為 `TreeSpec`。

- **中（已在原始碼證實）— `scheduler.py` 漏擋 `TreeSpec` 的 `min_p > 0` 請求**
  - **位置**：[scheduler.py](../../results/sglang_1_0_1_port/raw/upstream/v101/managers/scheduler.py#L4074-L4084)（對照 [plugin.py](../../ax-engine-sglang/ax_engine_sglang/plugin.py#L21)）
  - **觸發**：對 `FC1_DFLASH_TREE` 送入 `min_p > 0` 且未設 `return_sampling_mask` 的請求。
  - **錯誤**：`TreeSpec` 屬 `CustomSpecAlgo`，`isinstance(..., SpeculativeAlgorithm)` 為 `False`，請求會悄悄通過檢查並退回 chain 驗證。
  - **修正**：`scheduler.py:4075` 改用 `is_some()`，或於請求驗證補擋 `min_p > 0`。
  - **驗證**：送入 `min_p=0.1` 請求確認被拒絕。

- **中（已在原始碼證實）— `ax_chain.begin_round` 未排除 `IDLE` 批次**
  - **位置**：[ax_chain.py](../../ax-engine-sglang/ax_engine_sglang/ax_chain.py#L335-L351)（對照 [tree_worker_generated.py](../../results/sglang_1_0_1_port/raw/upstream/tree_worker_generated.py#L1633-L1645)）
  - **觸發**：開啟 `AX_POLICY_MODE=adaptive` 或 `AX_CHAIN_DRAFT_WIDTHS` 時遇到 `is_idle()` 批次。
  - **錯誤**：`begin_round` 誤選寬度、設 `state.pending` 並切換草稿寬度，但 `forward_batch_generation` 在 1645 行提早返回、略過 `record_accept`，下輪會把空批次耗時誤計入該寬度。
  - **修正**：`ax_chain.py:335` 補上 `and not batch.forward_mode.is_idle()`。
  - **驗證**：DP idle 批次後確認 `state.pending` 為 `None`。

- **已查無問題與無法確認項目**
  - **題 1（無問題，已在原始碼證實）**：`narrow` 切齊張量與 `block_size` 後，`bind_verify`、`adjust`、`_accept_block`、`commit`、logprob 與 sampling mask 皆用同一寬度 `wid`；`record_accept` 在 `verify.commit` 後執行，`accept.accept_lens - 1` 已含 `first_row_only` 裁切。
  - **題 2（主路徑無問題，已在原始碼證實）**：`verify_branch` 經 `run_eagle_verify` 完整執行 `bind_verify`、`adjust`、`commit`、`on_publish` 與 `_append_draft_kv`；僅 `hisparse_coordinator`、`_acceptance_estimator`、`_info_dumper` 等選用功能被略過。
  - **題 3（無問題，已在原始碼證實）**：`ax_lattice.call` 經 `_resolve_rows` 依 `req_pool_indices[:bs]` 讀 `sampling_params_table`；`bs > max_bs` 時 draft graph 不重播、不進此取樣器（另註：`call` 未同步呼叫 `_walked_confidence`，若並用 `acceptance_estimator` 會漏寫特徵）。
  - **題 4（無問題，已在原始碼證實）**：`ACCEPT_BUFFERS`、`DRAFT_BUFFERS`、`_draft_sampler`、`_draft_block_spec_info`、`_block_pos_offsets` 與 `draft_model.block_size` 皆隨寬度切換；`FusedSelect` 依動態形狀執行無虞。
  - **題 6（部分無把握）**：`v101/` 離線副本缺 `decode_cuda_graph_runner.py` 與 `overlap_utils.py`，無法確認 `captured_req_width` 與 `capture_one_shape`（`ax_chain.py:299,452` 已有防呆）；`get_num_tokens_per_req_for_target_verify`、`has_grammar`、`future_indices` 均證實仍在使用。
