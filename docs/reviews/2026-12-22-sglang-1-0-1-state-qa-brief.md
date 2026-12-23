# SGLang 1.0.1 移植：GDN 狀態、記憶體預算與預填

請獨立做唯讀評審。不修改檔案、不執行測試、不連線、不啟動伺服器或代理，也不讀 `docs/reviews/` 內的
其他評審。這個分支（未提交，看 `git diff`）把 AX 外掛從 SGLang 1.0.0 移到 1.0.1，尚未在 GPU 上執行過。
請找出實際能觸發的錯誤，特別是**不會報錯、只會悄悄失效或變慢**的修補。

已定案，不必討論：只支援 SGLang 1.0.1（FlashInfer 0.7.7、PyTorch 2.15.0+cu134）；另有獨立的 Qwen4 build
（`0.5.24.dev1+gcd1dc28`），程式中的 `day0` 分支保留它原本的行為；MiniMax PP EAGLE3 在 1.0.1 上直接拒絕。

上游離線副本在 `results/sglang_1_0_1_port/raw/upstream/`（Git 忽略）：`v100/` 是舊版，`v101/` 是新版。
`sglang/srt` 的目錄直接放在下面，`kernels_ops/` 是 `sglang/kernels/ops`，`flashinfer/` 是 FlashInfer。

## 閱讀順序

外掛檔案都在 `ax-engine-sglang/ax_engine_sglang/`。

1. `ax_gdn_chain_replay.py`，對照 `v101/mem_cache/memory_pool.py` 的 `MambaPool`、
   `v101/mem_cache/kv_cache_configurator.py`（`_replayssm_spec_model`、`_handle_max_mamba_cache`）和
   `v101/layers/attention/linear/gdn_backend.py` 的 `_replayssm_fold_target_verify`。
2. `ax_state_cap.py` 與 `fc1_fused.py` 的 commit 包裝，對照同一個 configurator 的
   `_spec_intermediate_bytes` 與 `spec_intermediate_bytes_per_req`。
3. `ax_gdn_prefill_pool.py`、`ax_gdn_prefill_graph.py`，對照 `v101/flashinfer/gdn_prefill.py`
   （`_validate_slot_args`、`use_cp`）與 `v101/layers/attention/linear/kernels/`。
4. `ax_gdn_recurrent.py`、`ax_gdn_verify_views.py`，對照 `v101/models/qwen3_5.py`。
5. `defaults.py`（掛鉤移到 `handle_linear_attn_backend`）與 `config.py` 的 `server_args_error`，對照
   `v101/arg_groups/` 中處理記憶體比例、attention backend 與 decode graph 的順序。

## 要回答的問題

1. 重播緩衝環的配置大小、預算、verify 寫入與 commit 讀取，是否使用同一種索引與同樣的列數？
2. 狀態快照上限改寫後的預算，在 radix cache 開與關、以及指定快取大小時，是否等於實際配置量？
3. 預填只在擷取整張表時傳 `output_state_indices`，正式請求不傳（為了保留 CP 核心）。這個理由成立嗎？
   未配置的列寫入保留槽位 0，會不會影響之後的請求？
4. 樹狀 commit 在 `intermediate_ssm is None` 時也走直接寫入。radix checkpoint 與 conv 視窗是否仍正確？
5. 預設值移到較早的掛鉤後，有沒有設定之後又被 SGLang 覆蓋，或使用者明確給的值被我們覆蓋？

## 回覆格式

用繁體中文，最多 900 字。依嚴重程度列出問題，每項要有相對路徑與行號、觸發條件、可觀察的錯誤、最小修正
和驗證方式，並標明「已在原始碼證實」或「推測」。查過而沒有問題的題號也請列出。沒有把握就說沒有把握。
