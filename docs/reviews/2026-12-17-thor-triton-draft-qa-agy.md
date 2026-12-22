### 審查結論
- **窄化防護**：[ax_dflash_draft_vocab.py](../../ax-engine-sglang/ax_engine_sglang/ax_dflash_draft_vocab.py) 的 `_triton_buffers`、`_graph_hooks` 與 `install` 僅在 `qwen4=True` 且版本為 `QWEN4_DAY0_SGLANG` 時比對 `TritonAttnBackend` 精確類別，驗證 `{"full": 2047}`、無 `aligned_*`/`out_cache_loc`/`_verify_mask`/`custom_mask`、`bs+1` 切片及跨尺寸共享緩衝區，與診斷證據一致。
- **FlashInfer 與舊版 replay**：`qwen4=False`（`AX_GDN_CHAIN_REPLAY=1`）時 `triton_backend` 為 `None`；[defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py)、[config.py](../../ax-engine-sglang/ax_engine_sglang/config.py)、[plugin.py](../../ax-engine-sglang/ax_engine_sglang/plugin.py) 均維持 opt-in，未改動 FlashInfer 或舊版 replay 路徑。
- **啟動器控制**：[run_qwen4_5090.sh](../../benchmarks/sglang/run_qwen4_5090.sh) 與 [ab_dflash_draft_vocab.py](../../benchmarks/sglang/ab_dflash_draft_vocab.py) 預設維持 FlashInfer 與全詞表，並由 `check_server` 及 [test_dflash_draft_vocab.py](../../ax-engine-sglang/tests/test_dflash_draft_vocab.py)、[test_bench_27b_nvfp4.py](../../ax-engine-sglang/tests/test_bench_27b_nvfp4.py) 驗證。

### 可行動臭蟲（已確認）
1. **`thor-deterministic` 未重設 `QWEN4_TUNE_DRAFT_ATTENTION`**：
   - **觸發**：Shell 環境殘留 `QWEN4_TUNE_DRAFT_ATTENTION=triton` 時啟動 `thor-deterministic`。
   - **後果**：委派至 `ax-tune` 後會傳入 `--speculative-draft-attention-backend triton`，偏離預設 FlashInfer。
   - **檔案與測試**：[run_qwen4_5090.sh](../../benchmarks/sglang/run_qwen4_5090.sh#L12-L28)、[test_qwen4_optuna.py](../../ax-engine-sglang/tests/test_qwen4_optuna.py#L47-L78)。

### 開放硬體條件（非已證實臭蟲）
- 外部 SGLang 執行期不在本檢出中；`_triton_buffers` 在 `df-thor-01` 全尺寸（1–4）是否皆通過並觸發子集重放，以及多請求執行期 `TritonAttnBackend` 是否另有緩衝區變動，仍待實機驗證。

### 發布門檻
- 維持 `AX_DFLASH_DRAFT_VOCAB=0` 與 FlashInfer 為預設。
- 須於 `df-thor-01` 通過同後端 A/B（`triton` 與 `flashinfer`）：無錯誤或退回、`sampled_fallback` 通過、具實測吞吐/TTFT 增益，並分開記錄跨後端與同後端輸出差異。
