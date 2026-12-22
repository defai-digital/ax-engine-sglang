**建議**

- **Thor-02（Tendem dense NVFP4）贊成，優先做小規模 throughput-only A/B**：CUTLASS FP4 佔主要 GPU 時間，且有實際獲益空間。
- **Thor-01（Qwen4 CUTLASS MoE）也可做探索性測量，但優先級較低**。既有 fresh-cache 結果在 C4 不到 1%，且比較跨不同 plugin build，不能支持預設啟用（`results/thor_nvfp4_hotpath/REPORT.md:962-968`）。Tendem 既有差異同樣很小且跨 build（`REPORT.md:1532-1536`）。

**三臂比較必須固定**

使用同一主機、模型／drafter fingerprint、SGLang／AX／FlashInfer 版本、功率條件及 backend；固定 slot、draft width、tree/node policy、KV budget、prefill graph/chunk、admission、radix-cache 關閉、seed、內建 warmup、prompts、128-token 輸出及 concurrency 順序。現有腳本均明確停用 autotune（`run_tendem_thor.sh:45-52`、`run_qwen4_5090.sh:105-119`）。

三臂都應是獨立冷啟動：**disabled** 維持現狀；**cold** 使用全新空 cache；**reused** 重啟並使用 cold 產生的同一份 cache。明確設定 `SGLANG_FLASHINFER_AUTOTUNE_CACHE`，因 refresh harness 會清除繼承的 `SGLANG_` 環境變數（`bench_thor_v1_refresh.py:269-277`）。以 `/server_info` 驗證解析結果，並用 log／cache 檔案確認確實 tuning 與重用。啟動、graph capture、warmup、profiling 不計入 HTTP steady-state throughput（`REPORT.md:23-40`）；採 ABBA 冷啟動及反向 concurrency，冷啟動耗時另列。

**三個風險與最小檢查**

1. **cache 污染或假 cold/reuse**：隔離 cache 目錄、記錄 fingerprint；無重用證據即無效。
2. **啟動 hang／timed pass 才 tuning**：沿用 bounded readiness timeout（`bench_thor_v1_refresh.py:126-141`）；timeout、程序退出、timed-pass 出現 tuning/compilation 即停止並捨棄該次。
3. **row-dependent 數值與排程差異**：autotune 依 row count 選 tactic，既有 parity 記錄顯示跨 concurrency 輸出不一致（`defaults.py:65-68`）。至少比較 C1／高並發 token IDs、tokens-per-verify、TTFT；採用前再做小型數值答案檢查。輸出差異不必然使 throughput-only 測量無效，但禁止宣稱 parity。

**新增選項的門檻**

只有在多輪 ABBA、holdout、cold 與 reused 均顯示**超越跨啟動噪聲的穩定端對端增益**，且啟動成本、TTFT、錯誤與數值檢查可接受，才增加明確的 throughput-only opt-in。parity／verified 必須繼續強制停用（`defaults.py:997-1057`），deterministic 也不可套用；SGLang 1.0.0 本身會跳過 tuning。若兩輪配對實驗仍只見既有約 1% 或更小差異，即停止，不新增選項。
