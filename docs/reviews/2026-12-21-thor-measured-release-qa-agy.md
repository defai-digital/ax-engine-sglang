**結論：通過（未發現需修正之矛盾）。**

1. **換輪子與換指令區分**：[README.md](../../README.md#jetson-thor) 與 [REPORT.md](../../results/thor_nvfp4_hotpath/REPORT.md#main-results) 皆明確區分「同指令僅換輪子」（Qwen4 +0.37%、Tendem −0.09%）與「更換完整啟動設定」（+6.27%、+74.40%），無誤導性歸因。
2. **啟動指令一致性**：[run_qwen4_5090.sh](../../benchmarks/sglang/run_qwen4_5090.sh#L11-L91) 與 [run_tendem_thor.sh](../../benchmarks/sglang/run_tendem_thor.sh#L15-L98) 的上下文長度（Qwen4 `1792`、Tendem `4096` / `4608`）、寬度、`AX_THOR_BF16_TILES=1`（僅限 `thor-deterministic` + `triton` + 寬度 4/8）及 17 組 prefill 圖均與文件相符，不會啟動錯誤設定檔。
3. **數據抽核與口徑區分**：[profile-choice.json](../../docs/reports/data/2026-12-17-thor-nvfp4/profile-choice.json)、[sustained.json](../../docs/reports/data/2026-12-17-thor-nvfp4/sustained.json)（`qTileTail`、`qPeak`、`tPeak`）、[paired-answers.json](../../docs/reports/data/2026-12-17-thor-nvfp4/paired-answers.json)（`after_stress`）與 [validation.json](../../docs/reports/data/2026-12-17-thor-nvfp4/validation.json) 數值一致（含 983,040 tokens / 95.62 分、1,064 與 381 次中止、66/207 變動回覆及 884 項測試）；[2026-12-17-thor-nvfp4.md](../../docs/decisions/2026-12-17-thor-nvfp4.md#rechecking-first-token-latency-at-eight-clients) 亦清楚區分單輪 p95（`qPeak`）與跨請求彙總百分位（`qTileTail`）。

**審查限制**：僅唯讀核對指定段落、啟動腳本與 JSON 摘要欄位，未檢視未列出的報告章節或外部日誌，亦未重跑基準測試或連線主機。
