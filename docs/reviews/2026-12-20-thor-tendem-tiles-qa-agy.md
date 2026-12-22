**結論：條件式核准（維持 opt-in，尚未達出貨條件）**

Day-0 Qwen4 路線（`AX_THOR_BF16_TILES`、`0.5.24.dev1+gcd1dc28`、`qwen4_tiles`）與 1.0.0 Tendem 樹路線（`AX_TENDEM_BF16_TILES`、`1.0.0`、`tendem_tiles`）已在 [config.py](../../ax-engine-sglang/ax_engine_sglang/config.py)（`PluginConfig.validate`）、[compat.py](../../ax-engine-sglang/ax_engine_sglang/compat.py)（`check_sglang`）與 [ax_thor_bf16.py](../../ax-engine-sglang/ax_engine_sglang/ax_thor_bf16.py) 清楚隔離。

### 發現與最小修正

1. **直接啟動遺漏樹與配對守衛** — [defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py)（`_plan_thor_bf16_tiles`、`plan`）
   [run_tendem_thor.sh](../../benchmarks/sglang/run_tendem_thor.sh) 強制 `FC1_FUSED=1`、`AX_SSM_POSITIONS=8`、`AX_CHAIN_WIDTH=8` 與 `page_size=64`／`chunked_prefill_size=1024`，但 `_plan_thor_bf16_tiles` 與 `plan` 未檢查這些旗標、`--enable-pdmux` 或傳入的 `pairing`（`tendem.json`），直接啟動可能以未驗證的樹／分塊設定掛載 tile。
   - **最小修正**：於 `_plan_thor_bf16_tiles`／`plan` 補檢查 `FC1_FUSED=1`、`AX_SSM_POSITIONS=8`、`not enable_pdmux` 及 `pairing`。
   - **測試**：在 [test_thor_bf16.py](../../ax-engine-sglang/tests/test_thor_bf16.py) 的 `LaunchTests.test_tendem_requires_mixed_nvfp4_fixed_tree_and_replay` 補上 `FC1_FUSED=0`、`AX_SSM_POSITIONS=0`、`enable_pdmux=True` 斷言。

2. **Worker 載入時未再驗證 `server_args`** — [ax_thor_bf16.py](../../ax-engine-sglang/ax_engine_sglang/ax_thor_bf16.py)（`install` 內的 `load`）
   `load(runner)` 僅檢查 CUDA、決定性推論與 20-SM SM110，未確認 `runner.server_args` 已通過 `defaults.resolve`（`_ax_defaults_resolved`）與 `disable_radix_cache`。
   - **最小修正**：在 `load(runner)`（`tendem=True`）驗證 `_ax_defaults_resolved` 與 `disable_radix_cache`。
   - **測試**：在 [test_thor_bf16.py](../../ax-engine-sglang/tests/test_thor_bf16.py) 的 `TileTests.test_worker_checks_backend_before_loading_and_rolls_back_on_failure` 測試未經 `resolve` 或 `disable_radix_cache=False` 時應拒絕載入。

3. **裝置預言機未覆蓋部分輸入型態與動態圖切換** — [gpu_thor_bf16.py](../../ax-engine-sglang/tests/gpu_thor_bf16.py)（`check_shape`、`main`）
   `check_shape` 僅於特定 `m` 測非對齊／非密集回退，未實測 `bias is not None`、`out_dtype != bf16` 與 `m > 256`（prefill）切回 `m <= 256`（tree）的混合圖流程（屬尚未實證之假設風險，而非已確認錯誤）。
   - **最小修正**：於 `gpu_thor_bf16.py` 補測 `bias`、非 `bf16` 輸出及 `m=257` 回退。

### 出貨所需證據（不以孤立 kernel 推論端到端效能）
須完成進行中的 HTTP 壓測（多併發 C1/C4/C8）、已安裝 wheel 對照與快取研究，證實：(1) 雙冷啟動與多併發下輸出與 stock 決定性基準完全一致；(2) 明確界定吞吐正成長的負載／併發區間。

### 殘餘風險
即使通過上述驗證，高負載下 prefill（`m > 256` 回退 stock）與 decode／tree 的交替調度及快取行為仍可能抵銷部分 tile 節省，導致端到端表現隨負載波動。
