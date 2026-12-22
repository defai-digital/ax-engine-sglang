**Verdict:** 這次 opt-in 還不能發佈。決策「Small deterministic matrix multiplications」要求完整回覆在重複冷啟動下逐 token 一致，才建議改 serving。640 個列數的逐 bit 一致、106,158 次 BF16 字比對，以及反序微基準變快，只涵蓋原型 kernel。

**Observed**

1. **整答與冷啟動仍缺。** `defaults._plan_thor_bf16_tiles` 與 `run_qwen4_5090.sh` 的 `thor-deterministic` 已接上 `AX_THOR_BF16_TILES`，checkout 內沒有整答、延遲或吞吐紀錄。試驗：flag 順序 off/on/on/off，width 4 與 8，slot 4 與 8，各三次冷啟動；normal EOS；88 題加 192 題的 token id 對同一指令且 flag 關閉的伺服器。任一 token 不同，或 HTTP 差距落在重啟雜訊內，就停。同時記 TTFT 與吞吐。

2. **kernel 身分在載入權重之後才查。** `ax_thor_bf16._install_backend` 由包過的 `ModelRunner.maybe_enable_batch_invariant_mode` 呼叫；已釘的 runner 在 `load_model` 之後才進入該方法。`test_thor_bf16.py` 以 mock 取代 `rebuild_function`。雜湊或 `_ENABLE_MM_*` 不合時，會在權重載入後才失敗。修正：shell 已匯出 `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0` 之後，在引數解析結束、`load_model` 之前呼叫 `_check_backend`。裝置上確認 log 有 `selected qwen4_tiles`，且一張 M≤64 的 captured launch 使用私有 BLOCK_M/N，並確認 `enable_batch_invariant_mode` 呼叫的是模組上的替換函式。

3. **同一張表套到所有符合的 BF16 呼叫。** `qwen4_tiles` 與 `enable_tiles` 對 M=1..64、表內 (N,K)、無 bias、已對齊的 BF16 都改 tile，包含 draft worker 與 prefill bucket 32、64。Tendem 1.0.0 不應共用這份政策：`compat.check_sglang` 釘 `QWEN4_DAY0_SGLANG`，`PluginConfig.validate` 拒絕 `gdn_chain_replay` 與 tree，表內也沒有 N=96、K=5120。獨立政策若沿用 `_install_backend` 的私有 dict 補丁，需要自己的 source hash、shape 表，以及同一套冷啟動整答門檻。

**Prefill（observed）：** `_check_thor_prefill_alignment` 在 `plan` 的 graph hook 執行，早於載入權重。單機 Qwen4、FlashInfer、明確正 chunk 小於 split（預設 4096）時會拒絕。`chunk <= 0`、非 FlashInfer、decode disaggregation 會略過，與 worker 對明確正 chunk 的條件相同。

**Hypothesis：** day-0 的 `get_int_env_var` 若對負數或空白的處理與 `int()` 不同，提前檢查會和 worker 事後的 mamba/DSA LCM 不一致。Qwen4 這條路徑多半不會走到 LCM。

**Residual uncertainty：** day-0 是否在 wrapper 補上 `_matmul_persistent_triton` 之前，就把該函式註冊進 ATen。106,158 次比對屬於原型，尚未證明這條 install 路徑。
